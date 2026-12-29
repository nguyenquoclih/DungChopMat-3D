"""Computer Vision Engine for Đừng Chớp Mắt: Blink Detection (EAR) + 3-Zone Eye Tracking.

Clean, faithful implementation with ZERO solvePnP instability:
- MediaPipe FaceMesh (478 landmarks with iris refinement, 1280x720 HD default)
- Personalized 2-step calibration (Open 2s -> Closed 2s) for exact EAR threshold & gaze center
- Debounced Blink State Machine (OPEN / BLINK / CLOSED / WINK / FACE_LOST)
- Fixed eye-corner chord iris tracking + roll-invariant geometric yaw/pitch
- 3-Zone Eye Tracking (LEFT / CENTER / RIGHT / AWAY) + smooth gaze_x in [-1, 1]
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BLINK_MAX_SEC,
    BLINK_MIN_SEC,
    CAM_FPS,
    CAM_HEIGHT,
    CAM_WIDTH,
    DEBOUNCE_FRAMES,
    DEFAULT_EAR_CLOSED,
    DEFAULT_EAR_OPEN,
    EAR_THRESHOLD_RATIO,
    FACE_LOST_GRACE_SEC,
)

try:
    import mediapipe as mp  # type: ignore

    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    mp = None
    HAS_MEDIAPIPE = False

LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
LEFT_IRIS_IDX = (468, 469, 470, 471, 472)
RIGHT_IRIS_IDX = (473, 474, 475, 476, 477)
_USED_LANDMARKS = tuple(sorted(set(LEFT_EYE_IDX + RIGHT_EYE_IDX + LEFT_IRIS_IDX + RIGHT_IRIS_IDX + (1, 152))))


class OneEuroFilter:
    """Adaptive low-pass filter for smooth yet responsive gaze tracking."""

    def __init__(self, min_cutoff: float = 0.45, beta: float = 0.35, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, t: Optional[float] = None) -> float:
        if t is None:
            t = time.perf_counter()
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            self._dx_prev = 0.0
            return x
        dt = max(1e-4, t - self._t_prev)
        dx = (x - self._x_prev) / dt
        dx_hat = self._alpha(self.d_cutoff, dt) * dx + (1.0 - self._alpha(self.d_cutoff, dt)) * self._dx_prev
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


def compute_ear(pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio from 6 eye landmarks ordered (p1..p6)."""
    if pts.shape != (6, 2):
        raise ValueError(f"Expected (6, 2), got {pts.shape}")
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    h = float(np.linalg.norm(pts[0] - pts[3]))
    return 0.0 if h < 1e-6 else (v1 + v2) / (2.0 * h)


def compute_iris_ratio(corner_a: np.ndarray, corner_b: np.ndarray, iris_center: np.ndarray) -> Tuple[float, float]:
    """Roll-invariant iris offset relative to fixed eye-corner chord."""
    ca = corner_a.astype(np.float32)
    cb = corner_b.astype(np.float32)
    if float(ca[0]) > float(cb[0]):
        ca, cb = cb, ca
    ex = cb - ca
    w = max(1e-4, float(np.linalg.norm(ex)))
    ux = ex / w
    uy = np.array([-ux[1], ux[0]], dtype=np.float32)
    d = iris_center.astype(np.float32) - 0.5 * (ca + cb)
    gx = float(np.clip(float(np.dot(d, ux)) / (w * 0.24), -1.5, 1.5))
    gy = float(np.clip(float(np.dot(d, uy)) / (w * 0.14), -1.5, 1.5))
    return gx, gy


def estimate_head_yaw_pitch(pts: np.ndarray) -> Tuple[float, float]:
    """Roll-invariant geometric head yaw & pitch from nose, chin, and outer eye corners."""
    lc, rc = pts[33], pts[263]
    nose, chin = pts[1], pts[152]
    mid = 0.5 * (lc + rc)
    ex = rc - lc
    span = max(1e-4, float(np.linalg.norm(ex)))
    ux = ex / span
    uy = np.array([-ux[1], ux[0]], dtype=np.float32)
    dn = nose - mid
    dc = chin - mid
    yaw = float(np.clip(float(np.dot(dn, ux)) / (span * 0.28), -2.0, 2.0))
    chin_y = max(span * 0.45, float(np.dot(dc, uy)))
    pitch = float(np.clip((float(np.dot(dn, uy)) / chin_y - 0.328) * 5.0, -2.5, 2.5))
    return yaw, pitch


def classify_gaze_zone(gaze_x: float, head_yaw: float, head_pitch: float, face_found: bool) -> str:
    """Classify eye gaze into LEFT / CENTER / RIGHT / AWAY."""
    if not face_found or abs(head_yaw) > 0.78 or head_pitch > 0.68:
        return "AWAY"
    if gaze_x < -0.28:
        return "LEFT"
    if gaze_x > 0.28:
        return "RIGHT"
    return "CENTER"


def select_largest_face(multi_face_landmarks, img_w: int, img_h: int):
    best = None
    best_area = -1.0
    for lm_list in multi_face_landmarks:
        xs = [p.x * img_w for p in lm_list.landmark]
        ys = [p.y * img_h for p in lm_list.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best = lm_list
    return best


@dataclass
class CalibrationProfile:
    ear_open: float = DEFAULT_EAR_OPEN
    ear_closed: float = DEFAULT_EAR_CLOSED
    ear_threshold: float = DEFAULT_EAR_CLOSED + EAR_THRESHOLD_RATIO * (DEFAULT_EAR_OPEN - DEFAULT_EAR_CLOSED)
    gaze_cx: float = 0.0
    yaw_zero: float = 0.0
    pitch_zero: float = 0.0
    calibrated: bool = False

    def recompute_threshold(self) -> None:
        gap = max(0.015, self.ear_open - self.ear_closed)
        self.ear_threshold = float(np.clip(self.ear_closed + EAR_THRESHOLD_RATIO * gap, 0.038, 0.24))


@dataclass
class BlinkStateMachine:
    threshold: float = DEFAULT_EAR_CLOSED + EAR_THRESHOLD_RATIO * (DEFAULT_EAR_OPEN - DEFAULT_EAR_CLOSED)
    debounce_frames: int = DEBOUNCE_FRAMES
    blink_min_sec: float = BLINK_MIN_SEC
    blink_max_sec: float = BLINK_MAX_SEC
    face_lost_grace_sec: float = FACE_LOST_GRACE_SEC

    eye_state: str = "OPEN"
    _closed_streak: int = 0
    _open_streak: int = 0
    _wink_streak: int = 0
    _is_shut: bool = False
    _shut_start: float = 0.0
    _last_face_seen: float = field(default_factory=time.perf_counter)
    completed_blink_event: bool = False
    face_lost_event: bool = False
    _was_face_lost: bool = False

    def set_threshold(self, value: float) -> None:
        self.threshold = float(np.clip(value, 0.038, 0.24))

    def reset_open(self) -> None:
        self.eye_state = "OPEN"
        self._closed_streak = 0
        self._open_streak = 0
        self._wink_streak = 0
        self._is_shut = False
        self._last_face_seen = time.perf_counter()
        self.completed_blink_event = False
        self.face_lost_event = False
        self._was_face_lost = False

    def update(self, ear_l: float, ear_r: float, face_found: bool, now: Optional[float] = None) -> str:
        if now is None:
            now = time.perf_counter()
        self.completed_blink_event = False
        self.face_lost_event = False

        if not face_found:
            if now - self._last_face_seen >= self.face_lost_grace_sec:
                self.eye_state = "FACE_LOST"
                if not self._was_face_lost:
                    self.face_lost_event = True
                    self._was_face_lost = True
            return self.eye_state

        self._last_face_seen = now
        self._was_face_lost = False
        lc = ear_l < self.threshold
        rc = ear_r < self.threshold
        if lc and rc:
            self._closed_streak += 1
            self._open_streak = 0
            self._wink_streak = 0
        elif lc ^ rc:
            self._wink_streak += 1
            self._closed_streak = 0
            self._open_streak = 0
        else:
            self._open_streak += 1
            self._closed_streak = 0
            self._wink_streak = 0

        if not self._is_shut and self._closed_streak >= self.debounce_frames:
            self._is_shut = True
            self._shut_start = now
            self.eye_state = "BLINK"
        elif self._is_shut:
            dur = now - self._shut_start
            if self._open_streak >= self.debounce_frames:
                self._is_shut = False
                if self.blink_min_sec <= dur <= self.blink_max_sec:
                    self.completed_blink_event = True
                self.eye_state = "OPEN"
            elif dur > self.blink_max_sec:
                self.eye_state = "CLOSED"
            else:
                self.eye_state = "BLINK"
        elif self._wink_streak >= self.debounce_frames:
            self.eye_state = "WINK"
        else:
            self.eye_state = "OPEN"
        return self.eye_state


@dataclass
class CVSnapshot:
    mode: str = "sim"
    camera_available: bool = False
    face_found: bool = True
    ear_avg: float = DEFAULT_EAR_OPEN
    ear_threshold: float = 0.18
    eye_state: str = "OPEN"          # OPEN | BLINK | CLOSED | WINK | FACE_LOST
    gaze_x: float = 0.0              # [-1, 1] left..right
    gaze_zone: str = "CENTER"        # LEFT | CENTER | RIGHT | AWAY
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    completed_blink: bool = False
    fps: float = 0.0
    latency_ms: float = 0.0
    ear_history: List[float] = field(default_factory=list)
    debug_frame: Optional[np.ndarray] = None


class CVEngine:
    """Runs live HD webcam FaceMesh for Blink Detection + 3-Zone Eye Tracking."""

    def __init__(self, camera_index: int = 0, force_sim: bool = False) -> None:
        self.camera_index = camera_index
        self.force_sim = force_sim
        self.mode = "sim"
        self.camera_available = False
        self.connecting = False
        self.status_message = "Chế độ giả lập"
        self.calibration = CalibrationProfile()
        self.blink_sm = BlinkStateMachine(threshold=self.calibration.ear_threshold)

        self._fx = OneEuroFilter(min_cutoff=1.15, beta=1.05, d_cutoff=1.0)
        self._raw_x_hist: Deque[float] = deque(maxlen=3)
        self._ear_hist: Deque[float] = deque(maxlen=100)
        self._last_raw_x: float = 0.0
        self._last_raw_yaw: float = 0.0
        self._last_raw_pitch: float = 0.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._init_thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._face_mesh = None
        self._snapshot = CVSnapshot(mode="sim")

        # Calibration sample lists
        self._cal_open_ears: List[float] = []
        self._cal_closed_ears: List[float] = []
        self._cal_open_gx: List[float] = []
        self._cal_open_yaw: List[float] = []
        self._cal_open_pitch: List[float] = []

        # Live auto-zero & adaptive EAR baseline (handles seated laptop webcam pitch!)
        self._auto_zero_samples_gx: List[float] = []
        self._auto_zero_samples_yaw: List[float] = []
        self._auto_zero_samples_pitch: List[float] = []
        self._auto_zero_samples_ear: List[float] = []
        self._auto_zeroed: bool = False
        self._recent_ears: Deque[float] = deque(maxlen=150)
        self._ear_l_win: Deque[float] = deque(maxlen=3)
        self._ear_r_win: Deque[float] = deque(maxlen=3)

        # Simulation state
        self._sim_gaze_x: float = 0.0
        self._sim_away: bool = False
        self._sim_closed: bool = False
        self._sim_wink: bool = False
        self._sim_wink_until: float = 0.0
        self._sim_blink_until: float = 0.0
        self._sim_blink_pending: bool = False
        self._sim_fps_t: float = time.perf_counter()

    def start(self) -> bool:
        self.connecting = False
        if self.force_sim or not HAS_MEDIAPIPE:
            self.mode = "sim"
            self.camera_available = False
            self.status_message = "Chế độ giả lập" if self.force_sim else "Không có MediaPipe — Giả lập"
            return False

        self._stop_event.clear()
        if not self._try_open_camera(self.camera_index):
            if not self._stop_event.is_set():
                self.mode = "sim"
                self.camera_available = False
                self.status_message = "Không tìm thấy webcam — Giả lập"
            return False

        if self._stop_event.is_set():
            self._release_camera()
            return False

        try:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            self._release_camera()
            self.mode = "sim"
            self.camera_available = False
            self.status_message = f"Lỗi FaceMesh: {exc}"
            return False

        if self._stop_event.is_set():
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None
            self._release_camera()
            return False

        self.camera_available = True
        self.mode = "webcam"
        self.status_message = f"Webcam #{self.camera_index} sẵn sàng"
        self._thread = threading.Thread(target=self._capture_loop, name="EyeCVThread", daemon=True)
        self._thread.start()
        return True

    def start_async(self) -> None:
        if self.force_sim or not HAS_MEDIAPIPE:
            self.start()
            return
        if self.connecting or (self._thread and self._thread.is_alive()):
            return
        self._stop_event.clear()
        self.connecting = True
        self.status_message = "Đang kết nối webcam..."

        def _worker() -> None:
            try:
                if not self._try_open_camera(self.camera_index):
                    if not self._stop_event.is_set():
                        self.mode = "sim"
                        self.camera_available = False
                        self.status_message = "Không tìm thấy webcam — Giả lập"
                    return
                if self._stop_event.is_set():
                    self._release_camera()
                    return
                try:
                    fm = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                except Exception as exc:
                    self._release_camera()
                    if not self._stop_event.is_set():
                        self.mode = "sim"
                        self.camera_available = False
                        self.status_message = f"Lỗi FaceMesh: {exc}"
                    return
                if self._stop_event.is_set():
                    try:
                        fm.close()
                    except Exception:
                        pass
                    self._release_camera()
                    return
                self._face_mesh = fm
                self.camera_available = True
                self.mode = "webcam"
                self.status_message = f"Webcam #{self.camera_index} sẵn sàng"
                self._thread = threading.Thread(target=self._capture_loop, name="EyeCVThread", daemon=True)
                self._thread.start()
            finally:
                self.connecting = False

        self._init_thread = threading.Thread(target=_worker, name="EyeCVInitThread", daemon=True)
        self._init_thread.start()

    def _try_open_camera(self, index: int) -> bool:
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if os.name == "nt" else (cv2.CAP_ANY,)
        for backend in backends:
            if self._stop_event.is_set():
                return False
            try:
                cap = cv2.VideoCapture(index, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        if self._stop_event.is_set():
                            cap.release()
                            return False
                        self._cap = cap
                        return True
                if cap is not None:
                    cap.release()
            except Exception:
                continue
        return False

    def _release_camera(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def retry_camera(self) -> bool:
        self.stop()
        self.force_sim = False
        return self.start()

    def retry_camera_async(self) -> None:
        if self.connecting:
            return
        self.stop()
        self.force_sim = False
        self.start_async()

    def set_sim_mode(self, enabled: bool) -> None:
        if enabled:
            self.stop()
            self.force_sim = True
            self.mode = "sim"
            self.camera_available = False
            self.connecting = False
            self.status_message = "Chế độ giả lập"
        else:
            self.retry_camera_async()

    def stop(self) -> None:
        self._stop_event.set()
        self.connecting = False
        cur = threading.current_thread()
        if self._init_thread and self._init_thread.is_alive() and self._init_thread is not cur:
            self._init_thread.join(timeout=0.5)
        self._init_thread = None
        if self._thread and self._thread.is_alive() and self._thread is not cur:
            self._thread.join(timeout=0.5)
        self._thread = None
        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception:
                pass
            self._face_mesh = None
        self._release_camera()

    # ---------- Calibration (Fast 2-Step: Open 2s -> Closed 2s) ----------

    def begin_calibration(self) -> None:
        self._cal_open_ears.clear()
        self._cal_closed_ears.clear()
        self._cal_open_gx.clear()
        self._cal_open_yaw.clear()
        self._cal_open_pitch.clear()

    def record_calibration_sample(self, phase: str, snap: CVSnapshot) -> None:
        if not snap.face_found and self.mode == "webcam":
            return
        if phase == "open":
            self._cal_open_ears.append(snap.ear_avg)
            self._cal_open_gx.append(self._last_raw_x)
            self._cal_open_yaw.append(self._last_raw_yaw)
            self._cal_open_pitch.append(self._last_raw_pitch)
        elif phase == "closed":
            self._cal_closed_ears.append(snap.ear_avg)

    def finalize_calibration(self) -> CalibrationProfile:
        if self.mode == "sim":
            self.calibration = CalibrationProfile(calibrated=True)
            self.calibration.recompute_threshold()
            self.blink_sm.set_threshold(self.calibration.ear_threshold)
            self.blink_sm.reset_open()
            return self.calibration

        if len(self._cal_open_ears) >= 3:
            open_v = float(np.percentile(self._cal_open_ears, 60))
            if len(self._cal_closed_ears) >= 3:
                closed_v = float(np.percentile(self._cal_closed_ears, 30))
                if open_v > closed_v + 0.012:
                    self.calibration.ear_open = open_v
                    self.calibration.ear_closed = closed_v
                    self.calibration.recompute_threshold()
                else:
                    self.calibration.ear_open = open_v
                    self.calibration.ear_closed = max(0.03, open_v * 0.45)
                    self.calibration.ear_threshold = float(np.clip(open_v * 0.54, 0.038, 0.17))
            else:
                self.calibration.ear_open = open_v
                self.calibration.ear_closed = max(0.03, open_v * 0.45)
                self.calibration.ear_threshold = float(np.clip(open_v * 0.54, 0.038, 0.17))
            if self._cal_open_gx:
                self.calibration.gaze_cx = float(np.median(self._cal_open_gx))
            if self._cal_open_yaw:
                self.calibration.yaw_zero = float(np.median(self._cal_open_yaw))
            if self._cal_open_pitch:
                self.calibration.pitch_zero = float(np.median(self._cal_open_pitch))
            self.calibration.calibrated = True
            self._auto_zeroed = True
        else:
            # Skipped calibration: trigger live auto-zeroing from initial seated frames
            self.calibration.calibrated = False
            self._auto_zeroed = False
            self._auto_zero_samples_gx.clear()
            self._auto_zero_samples_yaw.clear()
            self._auto_zero_samples_pitch.clear()
            self._auto_zero_samples_ear.clear()

        self.blink_sm.set_threshold(self.calibration.ear_threshold)
        self.blink_sm.reset_open()
        self._fx.reset()
        self._raw_x_hist.clear()
        return self.calibration

    def recenter_gaze(self) -> None:
        self.calibration.gaze_cx = self._last_raw_x
        self.calibration.yaw_zero = self._last_raw_yaw
        self.calibration.pitch_zero = self._last_raw_pitch
        if self._recent_ears:
            ear_open = float(np.percentile(self._recent_ears, 55))
            self.calibration.ear_open = ear_open
            self.calibration.ear_closed = max(0.03, ear_open * 0.45)
            self.calibration.ear_threshold = float(np.clip(ear_open * 0.54, 0.038, 0.17))
            self.blink_sm.set_threshold(self.calibration.ear_threshold)
        self.blink_sm.reset_open()
        self._fx.reset()
        self._raw_x_hist.clear()
        self._ear_l_win.clear()
        self._ear_r_win.clear()

    def adjust_ear_threshold(self, delta: float) -> float:
        new_thr = float(np.clip(self.calibration.ear_threshold + delta, 0.038, 0.24))
        self.calibration.ear_threshold = new_thr
        self.calibration.calibrated = True
        self.blink_sm.set_threshold(new_thr)
        return new_thr

    # ---------- Simulation Input ----------

    def set_sim_input(
        self,
        gaze_x: float = 0.0,
        closed_held: bool = False,
        away: bool = False,
        wink_held: bool = False,
    ) -> None:
        self._sim_gaze_x = float(np.clip(gaze_x, -1.0, 1.0))
        self._sim_closed = closed_held
        self._sim_away = away
        self._sim_wink = wink_held

    def trigger_sim_blink(self, duration: float = 0.20) -> None:
        now = time.perf_counter()
        if now >= self._sim_blink_until:
            self._sim_blink_until = now + duration
            self._sim_blink_pending = True

    def trigger_sim_wink(self, duration: float = 0.65) -> None:
        now = time.perf_counter()
        self._sim_wink_until = max(self._sim_wink_until, now + duration)

    # ---------- Snapshot Retrieval ----------

    def get_snapshot(self) -> CVSnapshot:
        if self.mode == "sim":
            return self._build_sim_snapshot()
        with self._lock:
            snap = self._snapshot
            self._snapshot = CVSnapshot(
                mode=snap.mode,
                camera_available=snap.camera_available,
                face_found=snap.face_found,
                ear_avg=snap.ear_avg,
                ear_threshold=snap.ear_threshold,
                eye_state=snap.eye_state,
                gaze_x=snap.gaze_x,
                gaze_zone=snap.gaze_zone,
                head_yaw=snap.head_yaw,
                head_pitch=snap.head_pitch,
                completed_blink=False,
                fps=snap.fps,
                latency_ms=snap.latency_ms,
                ear_history=list(snap.ear_history),
                debug_frame=snap.debug_frame,
            )
            return snap

    def _build_sim_snapshot(self) -> CVSnapshot:
        now = time.perf_counter()
        dt = max(1e-4, now - self._sim_fps_t)
        self._sim_fps_t = now
        completed_blink = False
        if now < self._sim_blink_until:
            eye_state = "BLINK"
            ear = 0.08
        elif self._sim_blink_pending:
            self._sim_blink_pending = False
            completed_blink = True
            eye_state = "OPEN"
            ear = DEFAULT_EAR_OPEN
        elif self._sim_closed:
            eye_state = "CLOSED"
            ear = 0.07
        elif self._sim_wink or now < self._sim_wink_until:
            eye_state = "WINK"
            ear = 0.16
        else:
            eye_state = "OPEN"
            ear = DEFAULT_EAR_OPEN
        self._ear_hist.append(ear)
        zone = classify_gaze_zone(self._sim_gaze_x, 0.9 if self._sim_away else 0.0, 0.0, not self._sim_away)
        return CVSnapshot(
            mode="sim",
            camera_available=False,
            face_found=not self._sim_away,
            ear_avg=ear,
            ear_threshold=self.calibration.ear_threshold,
            eye_state=eye_state,
            gaze_x=self._sim_gaze_x,
            gaze_zone=zone,
            head_yaw=(0.9 if self._sim_away else self._sim_gaze_x * 0.3),
            head_pitch=0.0,
            completed_blink=completed_blink,
            fps=min(120.0, 1.0 / dt),
            latency_ms=0.3,
            ear_history=list(self._ear_hist),
            debug_frame=None,
        )

    # ---------- Webcam Background Thread ----------

    def _capture_loop(self) -> None:
        fps_ema = 30.0
        last_t = time.perf_counter()
        pip_w, pip_h = 220, 165
        last_gx = 0.0
        pts_buf = np.empty((478, 2), dtype=np.float32)

        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                time.sleep(0.05)
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = self._face_mesh.process(rgb) if self._face_mesh else None
            rgb.flags.writeable = True

            face_found = False
            ear_l = DEFAULT_EAR_OPEN
            ear_r = DEFAULT_EAR_OPEN
            yaw, pitch = 0.0, 0.0
            debug_img = cv2.resize(frame, (pip_w, pip_h))
            sx, sy = pip_w / max(1.0, float(w)), pip_h / max(1.0, float(h))

            has_iris = False
            if res and res.multi_face_landmarks:
                best_lm = res.multi_face_landmarks[0].landmark
                n_lm = len(best_lm)
                face_found = True
                for idx in _USED_LANDMARKS:
                    if idx < n_lm:
                        p = best_lm[idx]
                        pts_buf[idx, 0] = p.x * w
                        pts_buf[idx, 1] = p.y * h
                has_iris = n_lm >= 478
                le = pts_buf[list(LEFT_EYE_IDX)]
                re = pts_buf[list(RIGHT_EYE_IDX)]
                ear_l = compute_ear(le)
                ear_r = compute_ear(re)
                ry, rp = estimate_head_yaw_pitch(pts_buf)
                self._last_raw_yaw = ry
                self._last_raw_pitch = rp
                yaw = float(np.clip(ry - self.calibration.yaw_zero, -1.5, 1.5))
                pitch = float(np.clip(rp - self.calibration.pitch_zero, -1.5, 1.5))

                for eye_arr in (le, re):
                    poly = np.column_stack((eye_arr[:, 0] * sx, eye_arr[:, 1] * sy)).astype(np.int32)
                    cv2.polylines(debug_img, [poly], True, (110, 225, 220), 1, cv2.LINE_AA)

            ear_avg = (ear_l + ear_r) * 0.5
            raw_x_now: Optional[float] = None
            li = None
            ri = None
            if face_found and has_iris:
                li = np.mean(pts_buf[list(LEFT_IRIS_IDX)], axis=0)
                ri = np.mean(pts_buf[list(RIGHT_IRIS_IDX)], axis=0)
                lgx, _ = compute_iris_ratio(pts_buf[33], pts_buf[133], li)
                rgx, _ = compute_iris_ratio(pts_buf[362], pts_buf[263], ri)
                igx = 0.5 * (lgx + rgx)
                raw_x_now = 0.62 * igx + 0.38 * self._last_raw_yaw

            if face_found:
                self._ear_l_win.append(ear_l)
                self._ear_r_win.append(ear_r)
                ear_l_s = float(np.median(self._ear_l_win))
                ear_r_s = float(np.median(self._ear_r_win))
                self._ear_hist.append(ear_avg)
                self._recent_ears.append(ear_avg)
                if not self.calibration.calibrated and not self._auto_zeroed:
                    self._auto_zero_samples_yaw.append(self._last_raw_yaw)
                    self._auto_zero_samples_pitch.append(self._last_raw_pitch)
                    self._auto_zero_samples_ear.append(ear_avg)
                    if raw_x_now is not None:
                        self._auto_zero_samples_gx.append(raw_x_now)
                    n_az = len(self._auto_zero_samples_ear)
                    if n_az >= 3:
                        self.calibration.yaw_zero = float(np.median(self._auto_zero_samples_yaw))
                        self.calibration.pitch_zero = float(np.median(self._auto_zero_samples_pitch))
                        if self._auto_zero_samples_gx:
                            self.calibration.gaze_cx = float(np.median(self._auto_zero_samples_gx))
                        ear_open = float(np.percentile(self._auto_zero_samples_ear, 55))
                        self.calibration.ear_open = ear_open
                        self.calibration.ear_closed = max(0.03, ear_open * 0.45)
                        self.calibration.ear_threshold = float(np.clip(ear_open * 0.54, 0.038, 0.17))
                        self.blink_sm.set_threshold(self.calibration.ear_threshold)
                        yaw = float(np.clip(self._last_raw_yaw - self.calibration.yaw_zero, -1.5, 1.5))
                        pitch = float(np.clip(self._last_raw_pitch - self.calibration.pitch_zero, -1.5, 1.5))
                        if n_az <= 5:
                            self.blink_sm.reset_open()
                    if n_az >= 12:
                        self._auto_zeroed = True
                elif not self.calibration.calibrated and len(self._recent_ears) >= 30:
                    target_thr = float(np.clip(float(np.percentile(self._recent_ears, 55)) * 0.54, 0.038, 0.17))
                    blended = self.blink_sm.threshold * 0.96 + target_thr * 0.04
                    self.calibration.ear_threshold = blended
                    self.blink_sm.set_threshold(blended)
            else:
                self._ear_l_win.clear()
                self._ear_r_win.clear()
                ear_l_s, ear_r_s = ear_l, ear_r

            eye_state = self.blink_sm.update(ear_l_s, ear_r_s, face_found, now=t0)

            if face_found and raw_x_now is not None and eye_state in ("OPEN", "WINK"):
                self._last_raw_x = raw_x_now
                self._raw_x_hist.append(raw_x_now)
                med_x = float(np.median(self._raw_x_hist))
                gx_norm = float(np.clip((med_x - self.calibration.gaze_cx) / 0.34, -1.0, 1.0))
                last_gx = self._fx.filter(gx_norm, t0)
                if li is not None and ri is not None:
                    for ir in (li, ri):
                        cv2.circle(debug_img, (int(ir[0] * sx), int(ir[1] * sy)), 2, (96, 245, 168), -1)

            zone = classify_gaze_zone(last_gx, yaw, pitch, face_found)
            col = (96, 236, 162) if eye_state == "OPEN" else ((240, 192, 86) if eye_state == "BLINK" else (228, 66, 68))
            cv2.rectangle(debug_img, (0, 0), (pip_w, 20), (8, 12, 16), -1)
            cv2.putText(debug_img, f"{eye_state} | EAR:{ear_avg:.2f} | {zone}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0
            dt = max(1e-4, t1 - last_t)
            last_t = t1
            fps_ema = fps_ema * 0.85 + (1.0 / dt) * 0.15

            with self._lock:
                prev = self._snapshot
                self._snapshot = CVSnapshot(
                    mode="webcam",
                    camera_available=True,
                    face_found=face_found,
                    ear_avg=ear_avg,
                    ear_threshold=self.blink_sm.threshold,
                    eye_state=eye_state,
                    gaze_x=last_gx,
                    gaze_zone=zone,
                    head_yaw=yaw,
                    head_pitch=pitch,
                    completed_blink=prev.completed_blink or self.blink_sm.completed_blink_event,
                    fps=fps_ema,
                    latency_ms=latency_ms,
                    ear_history=list(self._ear_hist),
                    debug_frame=debug_img,
                )
            time.sleep(0.002)
