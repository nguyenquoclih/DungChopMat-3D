"""Core state machine and loop for Đừng Chớp Mắt (3D Containment Escape)."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import pygame

from audio import HorrorAudio
from autoplay import AutoPlayer
from config import (
    DEFAULT_DIFFICULTY,
    DIFFICULTIES,
    GAME_TITLE,
    SCREEN_H,
    SCREEN_W,
    TARGET_FPS,
)
from cv_engine import CVEngine, CVSnapshot
from entities import Monster173
from logger import SessionStats
from maps import LevelMap, MAPS, generate_chapter_maps, is_wall
from renderer import GameRenderer

PERK_CATALOG: Tuple[Tuple[str, str, str], ...] = (
    ("flashlight_boost", "Pin Siêu Sáng", "Đèn pin sáng & rộng hơn +35%"),
    ("flash_master", "Tụ Điện Flash", "Flash [F] hồi 8s • choáng 2.0s"),
    ("adrenaline", "Tiêm Adrenaline", "Chạy SHIFT nhanh • hồi hơi +45%"),
    ("mechanic", "Thợ Điện Lành Nghề", "Skill-Check rộng +45% • nạp +25%"),
    ("echo_sense", "Giác Quan Thứ 6", "Echo-Blink quét xuyên tường 4.2s"),
    ("iron_nerve", "Thần Kinh Thép", "Kháng giật góc nhìn Jolt chậm 35%"),
)
_PERK_MAP: Dict[str, str] = {k: name for k, name, _d in PERK_CATALOG}


class DontBlink3DGame:
    def __init__(
        self,
        camera_index: int = 0,
        force_sim: bool = False,
        difficulty: str = DEFAULT_DIFFICULTY,
        audio_enabled: bool = True,
        headless: bool = False,
        autoplay: bool = False,
    ) -> None:
        self._headless = headless
        if not headless:
            pygame.init()
            if hasattr(pygame.key, "stop_text_input"):
                pygame.key.stop_text_input()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption(GAME_TITLE)
        self.clock = pygame.time.Clock()
        self.running = True

        self.diff_key = difficulty if difficulty in DIFFICULTIES else DEFAULT_DIFFICULTY
        self.diff = DIFFICULTIES[self.diff_key]

        self.renderer = GameRenderer(self.screen)
        self.audio = HorrorAudio(enabled=audio_enabled)
        self.cv = CVEngine(camera_index=camera_index, force_sim=(force_sim or autoplay))
        if headless or force_sim or autoplay:
            self.cv.start()
        else:
            self.cv.start_async()
        self.stats = SessionStats(difficulty=self.diff_key, mode=self.cv.mode)
        self.autoplayer = AutoPlayer()
        self.autoplay = autoplay
        self._user_picked_mode = False
        self.menu_mode = "auto" if autoplay else "webcam"
        self.selected_stage = "all"

        self.state = "menu"          # menu | calibrating | playing | paused | ending
        self.modal: Optional[str] = None  # None | settings | guide
        self.debug_overlay = False
        self.show_minimap = True
        self.eye_turn = False
        self.turn_speed_mult: float = 1.0
        self._eye_steer_vis: float = 0.0
        self.total_time = 0.0

        self.chapter: int = 1
        self.chapter_maps: List[LevelMap] = list(MAPS)
        self.floors_cleared: int = 0
        self.level_idx = 0
        self.level: LevelMap = self.chapter_maps[0]
        self.px = 5.5
        self.py = 9.2
        self.p_angle = -math.pi * 0.5
        self.obj_done: List[bool] = []
        self.obj_progress: List[float] = []
        self.seq_order: List[int] = []
        self.seq_pos = 0
        self.step_timer = 0.0
        self.zone_active = False
        self.zone_inside = False
        self.zone_progress = 0.0
        self.charging_label = ""
        self.charging_progress = 0.0
        self.blackout_timer = 0.0
        self.blackout_state = "off"
        self.blackout_alpha = 0.0
        self.retina_hint = False
        self.exit_open = False
        self.exit_open_anim = 0.0
        self.monsters: List[Monster173] = [Monster173()]

        self.moisture = 1.0
        self.forced_blink_timer = 0.0
        self.eye_closure = 0.0
        self.walk_bob = 0.0
        self._step_timer = 0.0
        self._shake_amt = 0.0
        self._jolt_rem: float = 0.0
        self.banner_timer = 0.0
        self.banner_dur = 0.85
        self._elev_from_idx = 0
        self._elev_to_idx = 0
        self._elev_timer = 0.0
        self._elev_dur = 2.5
        self._elev_dinged = False
        self._elev_thud_done = False
        self._elev_thud_shake = 0.0
        self._elev_phase: str = "descending"
        self._elev_close_prog: float = 0.0
        self._elev_stalker_z: float = 0.0
        self._elev_btn_flash: str = ""
        self._elev_btn_flash_t: float = 0.0
        self._elev_notice: str = ""
        self._elev_notice_t: float = 0.0
        self._elev_ctrl_btns: Dict[str, pygame.Rect] = {}
        self._elev_entry_t: float = 0.0
        self._elev_entry_x: float = 7.5
        self._elev_entry_y: float = 1.4
        self._elev_entry_ang: float = -math.pi * 0.5
        self._elev_entry_step_played: bool = False
        self._elev_hand_key: str = ""
        self._elev_hand_t: float = 0.0
        self._elev_impact_sparks: List[List[float]] = []
        self._elev_stalker: Optional[Monster173] = None
        self._elev_next_monster: Optional[Monster173] = None
        self._escape_stalker: Optional[Monster173] = None
        self._context_prompt: str = ""
        self.spawn_grace = 0.0
        self.fear_level = 0.0
        self.ending_id = "caught"
        self.export_msg = ""
        self._subtitle: Optional[Tuple[str, str]] = None
        self._subtitle_timer = 0.0

        # Psychological Horror Director & Bodycam / Jumpscare FX state
        self.bodycam_fx: bool = True
        self._jumpscare_timer: float = 0.0
        self._jumpscare_dur: float = 0.68
        self._jumpscare_static_sfx: bool = False
        self._shock_flash: float = 0.0
        self._close_call_timer: float = 0.0
        self._was_eyes_dark: bool = False
        self._pre_dark_dists: List[float] = []
        self._flicker_timer: float = 0.0
        self._flicker_val: float = 0.0
        self._ambient_scare_cd: float = 8.5
        self._ambient_scare_idx: int = 0
        self._fl_ox: float = 0.0
        self._fl_oy: float = 0.0
        self._prev_turn_rate: float = 0.0
        self._sparks: List[List[float]] = []  # [x, y, vx, vy, life, r, g, b, rad]
        self._spark_sfx_cd: float = 0.0
        self._retina_sfx_cd: float = 0.0
        self._retina_scan_prog: float = 0.0
        self._floor_story_shown: bool = False
        self._fx_rng = random.Random(317)

        # Player agency & emotional climax state
        self.stamina: float = 1.0
        self._exhausted: bool = False
        self._sprinting: bool = False
        self.flash_cd: float = 0.0
        self._flash_max_cd: float = 12.0
        self._flash_boost: float = 0.0
        self._flash_dim_timer: float = 0.0
        self._overdrive_active: bool = False
        self._prev_in_fov: List[bool] = []
        self._turn_shock_cd: float = 0.0
        self._radio_ping_cd: float = 2.8
        self._behind_scrape_cd: float = 0.0
        self._zone_milestone: int = 0
        self._alarm_siren_cd: float = 0.0
        self._escape_timer: float = 0.0
        self._escape_dur: float = 2.2
        self._escape_slammed: bool = False
        self._escape_sighed: bool = False

        # Signature hooks: Echo-Blink, Skill-Check & Elevator Roguelite Perks
        self.perks: set[str] = set()
        self._elev_perk_choices: List[Tuple[str, str, str]] = []
        self._elev_picked_perk: str = ""
        self._elev_perk_btns: Dict[str, pygame.Rect] = {}
        self._echo_timer: float = 0.0
        self._echo_max_dur: float = 2.6
        self._echo_cd: float = 0.0
        self._sc_active: bool = False
        self._sc_pos: float = 0.0
        self._sc_dir: float = 1.0
        self._sc_z0: float = 0.40
        self._sc_z1: float = 0.62
        self._sc_target_idx: int = -1
        self._sc_feedback: Optional[Tuple[str, Tuple[int, int, int], float]] = None
        self._sc_cd: float = 0.0
        self.display_bpm: float = 70.0
        self._vel_fwd: float = 0.0
        self._vel_strafe: float = 0.0
        self._vel_turn: float = 0.0
        self._bob_phase: float = 0.0
        self._bob_amp: float = 0.0
        self._floor_fade: float = 0.0
        self._sim_wink_held: bool = False
        self._wink_energy: float = 1.0
        self._wink_alpha: float = 0.0
        self._ghost_open_active: bool = False
        self._ghost_phase_cd: float = 0.0
        self._in_ghost_cell: bool = False
        self._blast_ring_t: float = 0.0
        self._wink_parry_cd: float = 0.0
        # Complete Overhaul: Battery, Fuse-Carry, Phantom Retina, Stare-Burn, Combo, Red-Alert
        self.battery: float = 1.0
        self._adrenaline_timer: float = 0.0
        self.carrying_fuse: bool = False
        self.fuses_delivered: int = 0
        self._fuse_install_prog: float = 0.0
        self.phantom_reveal_timer: float = 0.0
        self._phantom_prox_timer: float = 0.0
        self._pickups_taken: List[bool] = []
        self.combo: int = 0
        self._combo_timer: float = 0.0
        self._red_alert: bool = False
        self._blink_whisper: Optional[Tuple[str, float]] = None
        self._stare_burn_max: float = 0.0
        self._stare_hum_cd: float = 0.0

        # Calibration (fast 2-step: 2s closed -> 2s open so gameplay starts with eyes OPEN & centered!)
        self._cal_steps = [
            ("closed", "Nhắm hai mắt (2s)", "Giữ nhẹ cho tới khi xong", 2.0),
            ("open", "Mở mắt nhìn chấm đỏ (2s)", "Giữ thẳng tự nhiên", 2.0),
        ]
        self._cal_idx = 0
        self._cal_timer = 0.0
        self._cal_resume_playing: bool = False
        self._pre_auto_webcam: bool = False

        # Simulation input flags
        self._sim_close_held = False
        self._sim_mouse_moved = False
        self._last_snap = CVSnapshot()

        self._menu_btns: Dict[str, pygame.Rect] = {}
        self._cal_btns: Dict[str, pygame.Rect] = {}
        self._pause_btns: Dict[str, pygame.Rect] = {}
        self._end_btns: Dict[str, pygame.Rect] = {}
        self._modal_btns: Dict[str, pygame.Rect] = {}

        if self.autoplay:
            self.start_new_run(skip_calibration=True)

    @property
    def monster(self) -> Monster173:
        return self.monsters[0]

    # ---------- Run & Level Management ----------

    def _set_difficulty(self, key: str) -> None:
        if key in DIFFICULTIES:
            self.diff_key = key
            self.diff = DIFFICULTIES[key]

    def _say(self, text: str, dur: float = 3.0) -> None:
        self._subtitle = ("", text)
        self._subtitle_timer = dur

    def _finish_calibration(self) -> None:
        self.cv.finalize_calibration()
        if self._cal_resume_playing:
            self._cal_resume_playing = False
            self.spawn_grace = max(self.spawn_grace, 0.0 if (self._headless or self.autoplay) else 1.2)
            self.state = "playing"
            self._say("ĐÃ HIỆU CHUẨN LẠI MẮT", 1.8)
        else:
            start_i = 0 if (self.chapter > 1 or self.selected_stage == "all") else int(self.selected_stage)
            self._load_level(start_i, show_banner=True)
            self.state = "playing"

    def _begin_in_game_recalibration(self) -> None:
        if self.cv.mode == "webcam" or self.cv.connecting:
            self._cal_resume_playing = True
            self.cv.begin_calibration()
            self._cal_idx = 0
            self._cal_timer = 0.0
            self.state = "calibrating"
            self.audio.play("key", 0.5)
        else:
            self.cv.recenter_gaze()
            self.state = "playing"
            self._say("Đang ở chế độ giả lập — không cần hiệu chuẩn webcam", 2.2)

    def start_new_run(self, skip_calibration: bool = False, keep_chapter: bool = False) -> None:
        self._cal_resume_playing = False
        self._sim_close_held = False
        self._jolt_rem = 0.0
        if not keep_chapter:
            self.chapter = 1
            self.chapter_maps = list(MAPS)
            self.floors_cleared = 0
            self.perks.clear()
        self.export_msg = ""
        self.stats.reset(self.diff_key, self.cv.mode)
        self.autoplayer.reset()
        self.moisture = 1.0
        self.forced_blink_timer = 0.0
        self.eye_closure = 0.0
        if not skip_calibration and not self.autoplay and (self.cv.mode == "webcam" or self.cv.connecting):
            self.cv.begin_calibration()
            self._cal_idx = 0
            self._cal_timer = 0.0
            self.state = "calibrating"
            self.audio.play("key", 0.5)
        else:
            self.cv.finalize_calibration()
            start_i = 0 if (self.chapter > 1 or self.selected_stage == "all") else int(self.selected_stage)
            self._load_level(start_i, show_banner=True)
            self.state = "playing"

    def continue_next_chapter(self) -> None:
        """Advance past victory into the next harder 6-floor descending chapter."""
        self._cal_resume_playing = False
        self._sim_close_held = False
        self._jolt_rem = 0.0
        self.chapter += 1
        self.chapter_maps = generate_chapter_maps(self.chapter)
        self.export_msg = ""
        self.stats.reset(self.diff_key, self.cv.mode)
        self.autoplayer.reset()
        self.moisture = 1.0
        self.forced_blink_timer = 0.0
        self.eye_closure = 0.0
        self._load_level(0, show_banner=True)
        self.state = "playing"

    def _load_level(self, idx: int, show_banner: bool = True) -> None:
        self.level_idx = idx
        self.level = self.chapter_maps[idx]
        self.px, self.py, self.p_angle = self.level.player_spawn
        n_obj = len(self.level.objectives)
        self.obj_done = [False] * n_obj
        self.obj_progress = [0.0] * n_obj
        self.seq_order = list(range(n_obj))
        self.seq_pos = 0
        self.step_timer = self.level.step_time_limit
        self.zone_active = False
        self.zone_inside = False
        self.zone_progress = 0.0
        self.charging_label = ""
        self.charging_progress = 0.0
        self.blackout_timer = self.level.blackout_period
        self.blackout_state = "off"
        self.blackout_alpha = 0.0
        self.retina_hint = False
        self.exit_open = False
        self.exit_open_anim = 0.0
        self.monsters = [Monster173(mx, my, variant=i % 2) for i, (mx, my) in enumerate(self.level.monster_spawns)]
        for m in self.monsters:
            m.dist = math.hypot(m.x - self.px, m.y - self.py)
        self.moisture = 1.0
        self.forced_blink_timer = 0.0
        self.fear_level = 0.0
        self.display_bpm = 70.0
        self._vel_fwd = 0.0
        self._vel_strafe = 0.0
        self._vel_turn = 0.0
        self._bob_amp = 0.0
        self._floor_fade = 0.85 if show_banner else 0.0
        self._sc_cd = 0.0
        self.battery = 1.0
        self._adrenaline_timer = 0.0
        self.carrying_fuse = False
        self.fuses_delivered = 0
        self._fuse_install_prog = 0.0
        self.phantom_reveal_timer = 0.0
        self._phantom_prox_timer = 0.0
        self._pickups_taken = [False] * len(self.level.pickups)
        self.combo = 0
        self._combo_timer = 0.0
        self._red_alert = False
        self._blink_whisper = None
        self._stare_burn_max = 0.0
        self._stare_hum_cd = 0.0
        self._shake_amt = 0.0
        self._jolt_rem = 0.0
        self._shock_flash = 0.0
        self._close_call_timer = 0.0
        self._was_eyes_dark = False
        self._pre_dark_dists = [m.dist for m in self.monsters]
        self._flicker_timer = 0.0
        self._flicker_val = 0.0
        self._ambient_scare_cd = 9.0
        self._fl_ox = 0.0
        self._fl_oy = 0.0
        self._prev_turn_rate = 0.0
        self._sparks.clear()
        self._spark_sfx_cd = 0.0
        self._retina_sfx_cd = 0.0
        self._retina_scan_prog = 0.0
        self._floor_story_shown = False
        self.stamina = 1.0
        self._exhausted = False
        self._sprinting = False
        self.flash_cd = 0.0
        self._flash_boost = 0.0
        self._flash_dim_timer = 0.0
        self._overdrive_active = False
        self._prev_in_fov = [True for _ in self.monsters]
        self._turn_shock_cd = 0.0
        self._radio_ping_cd = 2.8
        self._behind_scrape_cd = 0.0
        self._zone_milestone = 0
        self._alarm_siren_cd = 0.0
        self._escape_timer = 0.0
        self._escape_slammed = False
        self._escape_sighed = False
        self._echo_timer = 0.0
        self._echo_cd = 0.0
        self._sc_active = False
        self._sc_target_idx = -1
        self._sc_feedback = None
        self._flash_max_cd = 8.0 if "flash_master" in self.perks else 12.0
        self.walk_bob = 0.0
        self._sim_close_held = False
        self._sim_wink_held = False
        self._wink_energy = 1.0
        self._wink_alpha = 0.0
        self._ghost_open_active = False
        self._ghost_phase_cd = 0.0
        self._in_ghost_cell = False
        self._blast_ring_t = 0.0
        self._wink_parry_cd = 0.0
        self.spawn_grace = 0.0 if (self._headless or self.autoplay) else 1.8
        self._sim_mouse_moved = False
        self.banner_timer = self.banner_dur if show_banner else 0.0
        self._subtitle = None
        self._subtitle_timer = 0.0
        if show_banner:
            self.audio.play("stage_boom", 0.65)

    def _floor_story_line(self) -> str:
        f = self.level.floor_num
        if self.chapter > 1:
            return f"KHU {self.chapter} • TẦNG {f}: Có thứ gì đó nhanh hơn đang chờ trong bóng tối..."
        stories = {
            6: "03:17 AM — Khách sạn đã cắt điện. Đừng rời mắt khỏi thứ ở cuối hành lang.",
            5: "Tầng 5 — Đồng hồ dừng từ đêm mất tích. Cẩn thận cơn giật thị giác.",
            4: "Tầng 4 — Đừng quay đi khi máy đang quét mắt. Nó luôn chọn góc mù.",
            3: "Tầng 3 — Nguồn điện chập chờn. Mỗi lần đèn tắt, nó tiến gần hơn.",
            2: "Tầng 2 — Bạn không còn ở đây một mình... Hai cái bóng đang mở gọng kìm.",
            1: "Tầng 1 — Thang máy thoát hiểm ở ngay đây. Giữ vững ánh mắt cuối cùng!",
        }
        return stories.get(f, "Đừng chớp mắt...")

    def _spawn_sparks(self, count: int, col: Tuple[int, int, int] = (255, 206, 98), power: float = 1.0) -> None:
        cx, cy = SCREEN_W * 0.5, SCREEN_H * 0.56
        for _ in range(count):
            if len(self._sparks) >= 48:
                self._sparks.pop(0)
            ang = self._fx_rng.uniform(0.0, math.tau)
            spd = self._fx_rng.uniform(90.0, 320.0) * power
            life = self._fx_rng.uniform(0.28, 0.72)
            rad = self._fx_rng.uniform(1.8, 3.8)
            self._sparks.append([
                cx + self._fx_rng.uniform(-45.0, 45.0),
                cy + self._fx_rng.uniform(-30.0, 30.0),
                math.cos(ang) * spd,
                math.sin(ang) * spd - 65.0 * power,
                life,
                float(col[0]),
                float(col[1]),
                float(col[2]),
                rad,
            ])

    def _spawn_elev_sparks(self, count: int = 26) -> None:
        for _ in range(count):
            ang = self._fx_rng.uniform(0.0, math.tau)
            spd = self._fx_rng.uniform(110.0, 360.0)
            life = self._fx_rng.uniform(0.32, 0.78)
            rad = self._fx_rng.uniform(1.8, 3.6)
            self._elev_impact_sparks.append([
                640.0 + self._fx_rng.uniform(-6.0, 6.0),
                self._fx_rng.uniform(220.0, 520.0),
                math.cos(ang) * spd * 0.85,
                math.sin(ang) * spd - 90.0,
                life,
                float(self._fx_rng.uniform(235, 255)),
                float(self._fx_rng.uniform(175, 224)),
                float(self._fx_rng.uniform(72, 128)),
                rad,
            ])

    def _animate_elev_stalker(self, st: Optional[Monster173], dt: float, spd: float, min_y: float = 1.78, lunge: bool = False) -> float:
        if st is None:
            return 0.0
        moved = max(0.0, st.y - max(min_y, st.y - spd * dt))
        st.y -= moved
        st.state = "BLINK_LUNGE"
        st.enraged = True
        st.move_blend = 1.0
        st.stride_phase = (st.stride_phase + moved * 6.4) % math.tau
        closeness = max(0.0, min(1.0, (5.8 - st.y) / 4.0))
        target_reach = 1.0 if (lunge or st.y < 2.6) else (0.45 + 0.50 * closeness)
        target_hunch = 0.78 if (lunge or st.y < 2.6) else (0.55 + 0.20 * closeness)
        st.reach += (target_reach - st.reach) * min(1.0, dt * 8.0)
        st.hunch += (target_hunch - st.hunch) * min(1.0, dt * 7.5)
        st.head_tilt = math.sin(st.stride_phase * 0.5) * 0.24
        st.lunge_flash = 0.85 if lunge else (0.55 * max(0.0, min(1.0, (2.6 - st.y) / 0.8)) * (0.6 + 0.4 * math.sin(self.total_time * 18.0)))
        st.dist = max(0.8, st.y - 0.95)
        return max(0.0, min(1.0, (6.0 - st.y) / 4.2))

    def _start_elevator(self, next_idx: int) -> None:
        self._elev_from_idx = self.level_idx
        self._elev_to_idx = next_idx
        self._elev_timer = 0.0
        self._elev_dinged = False
        self._elev_thud_done = False
        self._elev_thud_shake = 0.0
        self._elev_phase = "wait_close"
        self._elev_close_prog = 0.0
        self._elev_stalker_z = 0.0
        self._elev_btn_flash = ""
        self._elev_btn_flash_t = 0.0
        self._elev_notice = ""
        self._elev_notice_t = 0.0
        self._elev_ctrl_btns = {}
        self._elev_entry_t = 0.0
        self._elev_entry_x = self.px
        self._elev_entry_y = self.py
        self._elev_entry_ang = self.p_angle
        self._elev_entry_step_played = False
        self._elev_hand_key = ""
        self._elev_hand_t = 0.0
        self._elev_impact_sparks = []
        ex = float(self.level.exit_pos[0])
        c_dist = min((m.dist for m in self.monsters), default=5.5)
        start_y = max(3.6, min(6.2, c_dist + 1.1))
        st = Monster173(ex, start_y, variant=0)
        st.state = "BLINK_LUNGE"
        st.enraged = True
        st.move_blend = 1.0
        st.hunch = 0.58
        st.reach = 0.45
        st.stride_phase = 0.4
        st.dist = max(0.8, start_y - 1.0)
        self._elev_stalker = st
        to_lvl = self.chapter_maps[next_idx]
        mx0, my0 = to_lvl.monster_spawns[0]
        nm = Monster173(mx0, my0, variant=0)
        nm.state = "FROZEN"
        nm.move_blend = 0.0
        nm.dist = math.hypot(mx0 - to_lvl.player_spawn[0], my0 - to_lvl.player_spawn[1])
        self._elev_next_monster = nm
        avail = [p for p in PERK_CATALOG if p[0] not in self.perks]
        if avail:
            k_pick = min(2, len(avail))
            self._elev_perk_choices = self._fx_rng.sample(avail, k_pick)
        else:
            self._elev_perk_choices = []
        self._elev_picked_perk = ""
        self._elev_perk_btns = {}
        self._elev_dur = 2.4 if (self.autoplay or not self._elev_perk_choices) else 4.6
        self.state = "elevator"

    def _elev_press_close(self) -> bool:
        if self._elev_phase == "wait_close":
            self._elev_phase = "closing"
            self._elev_entry_t = 1.0
            self._elev_hand_key = "btn_close"
            self._elev_hand_t = 0.001
            self._elev_btn_flash = "close"
            self._elev_btn_flash_t = 0.25
            self._elev_notice = ""
            self._elev_notice_t = 0.0
            self.audio.play("elev_btn", 0.75)
            self.audio.play("door_open", 0.65)
            return True
        return False

    def _elev_press_floor(self, floor_num: int) -> bool:
        target_f = self.chapter_maps[self._elev_to_idx].floor_num
        self._elev_hand_key = f"floor_{floor_num}"
        self._elev_hand_t = 0.001
        if self._elev_phase != "wait_floor":
            if self._elev_phase == "wait_close":
                self._elev_notice = "ĐÓNG CỬA TRƯỚC! BẤM [>|<] HOẶC [SPACE]"
                self._elev_notice_t = 1.6
                self.audio.play("key", 0.45)
            return False
        if floor_num == target_f:
            self._elev_phase = "descending"
            self._elev_timer = 0.0
            self._elev_btn_flash = f"floor_{floor_num}"
            self._elev_btn_flash_t = 0.35
            self._elev_notice = ""
            self._elev_notice_t = 0.0
            self.audio.play("elev_btn", 0.82)
            self.audio.play("elevator_ride", 0.72)
            return True
        self.audio.play("key", 0.45)
        self._elev_btn_flash = f"floor_{floor_num}"
        self._elev_btn_flash_t = 0.22
        self._elev_notice = f"TẦNG {floor_num} BỊ KHÓA — BẤM TẦNG [{target_f}]!"
        self._elev_notice_t = 1.6
        return False

    def _elev_press_alarm(self) -> None:
        self._elev_hand_key = "btn_alarm"
        self._elev_hand_t = 0.001
        self._elev_btn_flash = "alarm"
        self._elev_btn_flash_t = 0.30
        self._elev_notice = "CHUÔNG CỨU HỘ ĐÃ ĐỨT DÂY..."
        self._elev_notice_t = 1.8
        self.audio.play("elevator_ding", 0.55)

    def _elev_press_open_btn(self) -> None:
        self._elev_hand_key = "btn_open"
        self._elev_hand_t = 0.001
        self._elev_btn_flash = "open"
        self._elev_btn_flash_t = 0.25
        self._elev_notice = "KHÔNG ĐƯỢC MỞ CỬA — NÓ ĐANG Ở NGOÀI ĐÓ!"
        self._elev_notice_t = 1.8
        self.audio.play("key", 0.50)

    def pick_perk(self, choice_idx: int) -> bool:
        if self._elev_picked_perk or not (0 <= choice_idx < len(self._elev_perk_choices)):
            return False
        pk_id, pk_name, _pk_desc = self._elev_perk_choices[choice_idx]
        self.perks.add(pk_id)
        self._elev_picked_perk = pk_name
        self._flash_max_cd = 8.0 if "flash_master" in self.perks else 12.0
        self.audio.play("pickup", 0.72)
        if self.state == "elevator":
            self._elev_timer = max(self._elev_timer, self._elev_dur * 0.74)
        return True

    def _reset_skill_check_zone(self) -> None:
        zw = 0.32 if "mechanic" in self.perks else 0.22
        z0 = self._fx_rng.uniform(0.22, 0.78 - zw)
        self._sc_z0 = z0
        self._sc_z1 = z0 + zw

    def _add_combo(self, reason: str = "") -> None:
        self.combo += 1
        self._combo_timer = 14.0
        if self.combo > self.stats.max_combo:
            self.stats.max_combo = self.combo
        if reason:
            self._say(f"{reason} (COMBO ×{self.combo})" if self.combo >= 2 else reason, 2.2)

    def _trigger_red_alert_exit(self) -> None:
        if self.exit_open:
            return
        self.exit_open = True
        self.exit_open_anim = 0.0
        self._red_alert = True
        for m in self.monsters:
            m.enraged = True
        self.audio.play("door_open", 0.85)
        self.audio.play("alarm_siren", 0.62)
        self.audio.play("elevator_ding", 0.55)
        self._say("BÁO ĐỘNG ĐỎ — CHẠY VÀO THANG MÁY!", 2.8)

    def _trigger_skill_check(self) -> bool:
        if not self._sc_active or not (0 <= self._sc_target_idx < len(self.obj_progress)):
            return False
        idx = self._sc_target_idx
        if (self._sc_z0 - 0.015) <= self._sc_pos <= (self._sc_z1 + 0.015):
            mt = self.level.mission_type
            boost = 0.36 if mt == "timed_sequence" else (0.32 if mt == "blackout_locks" else 0.30)
            self.obj_progress[idx] = min(1.0, self.obj_progress[idx] + boost)
            self.stamina = min(1.0, self.stamina + 0.18)
            if mt == "blackout_locks":
                self.battery = min(1.0, self.battery + 0.18)
            self.stats.perfect_checks += 1
            self.audio.play("skill_ok", 0.72)
            self._spawn_sparks(14, (255, 224, 96), 1.2)
            self._sc_feedback = (f"HOÀN HẢO! +{int(boost * 100)}%", (104, 236, 162), 0.95)
            self._add_combo()
            self._reset_skill_check_zone()
            return True
        self.obj_progress[idx] = max(0.0, self.obj_progress[idx] - 0.12)
        self._flicker_timer = 0.42
        self._shake_amt = max(self._shake_amt, 0.30)
        self.audio.play("skill_fail", 0.68)
        self._spawn_sparks(10, (242, 72, 68), 1.1)
        self._sc_feedback = ("CHẬP ĐIỆN!", (242, 72, 68), 0.95)
        self._reset_skill_check_zone()
        return False

    def _trigger_camera_flash(self) -> None:
        if self.flash_cd > 0.0 or self.banner_timer > 0.0:
            return
        has_fm = "flash_master" in self.perks
        self._flash_max_cd = 8.0 if has_fm else 12.0
        stun_dur = 2.0 if has_fm else 1.45
        self.flash_cd = self._flash_max_cd
        self._flash_boost = 1.0
        self._shock_flash = max(self._shock_flash, 0.72)
        self._flash_dim_timer = 2.5
        self.audio.play("camera_flash", 0.82)
        clutch = False
        for m in self.monsters:
            if m.in_fov and m.los_clear:
                m.flash_stun_timer = stun_dur
                m.jolt_charge = 0.0
                m.lunge_flash = 0.0
                if m.dist < 2.8:
                    clutch = True
        if clutch:
            self.stats.clutch_flashes += 1
        self._say(f"FLASH! ĐÓNG BĂNG QUÁI ({stun_dur:.1f}s)", 1.6)

    def _start_escape_sequence(self) -> None:
        self.state = "escape_seq"
        self._escape_timer = 0.0
        self._escape_slammed = False
        self._escape_sighed = False
        ex = float(self.level.exit_pos[0])
        st = Monster173(ex, 3.6, variant=0)
        st.state = "BLINK_LUNGE"
        st.enraged = True
        st.move_blend = 1.0
        st.hunch = 0.72
        st.reach = 0.90
        st.stride_phase = 0.8
        st.dist = 2.6
        self._escape_stalker = st
        self.audio.play("elevator_ding", 0.65)

    def _start_jumpscare(self) -> None:
        self.state = "jumpscare"
        self._jumpscare_timer = 0.0
        self._jumpscare_static_sfx = False
        self.audio.play("neck_snap", 0.95)
        self.audio.play("jumpscare", 0.95)

    def _build_objectives_render(self) -> List[Tuple[float, float, str, float]]:
        items: List[Tuple[float, float, str, float]] = []
        mt = self.level.mission_type
        is_seq = mt in ("timed_sequence", "twin_sequence")
        cur_seq_idx = self.seq_order[self.seq_pos] if (is_seq and self.seq_pos < len(self.seq_order)) else -1
        for i, (ox, oy) in enumerate(self.level.objectives):
            if i < len(self.obj_done) and self.obj_done[i]:
                st_kind = "done"
            elif is_seq:
                st_kind = "cyan" if i == cur_seq_idx else "locked"
            elif i in self.level.phantom_indices and self.phantom_reveal_timer <= 0.0:
                st_kind = "phantom"
            else:
                st_kind = self.level.objective_kinds[i] if i < len(self.level.objective_kinds) else "active"
            prog = self.obj_progress[i] if i < len(self.obj_progress) else 0.0
            items.append((ox, oy, st_kind, prog))
        if self.level.fuse_panel_pos is not None and not self.exit_open:
            fpx, fpy = self.level.fuse_panel_pos
            items.append((fpx, fpy, "fuse_panel", self._fuse_install_prog if self.carrying_fuse else 0.0))
        if self.zone_active and self.level.zone_pos is not None:
            zx, zy = self.level.zone_pos
            items.append((zx, zy, "zone", self.zone_progress))
        return items

    def _build_pickups_render(self) -> List[Tuple[float, float, str, bool]]:
        out: List[Tuple[float, float, str, bool]] = []
        revealed = self._echo_timer > 0.02
        for i, (pkx, pky, pkind) in enumerate(self.level.pickups):
            if i < len(self._pickups_taken) and self._pickups_taken[i]:
                continue
            out.append((pkx, pky, pkind, revealed))
        return out

    def _mission_hud_text(self) -> str:
        if self.exit_open:
            return "BÁO ĐỘNG ĐỎ — CHẠY!"
        if self.zone_active:
            return f"TẢI MÃ {int(self.zone_progress * 100)}%" if self.zone_progress > 0.01 else "VÀO VÙNG XANH"
        if self.carrying_fuse and self.level.fuse_panel_pos is not None:
            return f"LẮP CẦU CHÌ {self.fuses_delivered}/{len(self.level.objectives)}"
        done = sum(self.obj_done)
        total = len(self.level.objectives)
        mt = self.level.mission_type
        if mt == "power_nodes":
            return f"CẦU CHÌ {self.fuses_delivered}/{total}" if self.level.fuse_panel_pos is not None else f"CẦU DAO {done}/{total}"
        if mt == "timed_sequence":
            return f"RADIO {done}/{total}"
        if mt == "twin_sequence":
            return f"KHÓA KÉP {done}/{total}"
        if mt == "retina_scan":
            return f"QUÉT MẮT {done}/{total}"
        if mt == "blackout_locks":
            return f"KHÓA ĐỎ {done}/{total}"
        if mt == "finale_boss":
            return f"NIÊM PHONG {done}/{total}"
        return f"MỤC TIÊU {done}/{total}"

    def _mission_progress_ratio(self) -> float:
        if self.exit_open:
            return 1.0
        total = max(1, len(self.level.objectives))
        done = sum(self.obj_done)
        if self.level.mission_type == "finale_boss":
            if self.zone_active:
                return min(1.0, 0.5 + 0.5 * self.zone_progress)
            return min(0.5, 0.5 * (done / total))
        return min(1.0, done / total)

    def _trigger_ending(self, ending_id: str, play_sfx: bool = True) -> None:
        self.ending_id = ending_id
        self.stats.ending_id = ending_id
        self.state = "ending"
        if play_sfx:
            if ending_id == "victory":
                self.audio.play("victory_chime", 0.85)
            else:
                self.audio.play("neck_snap", 0.90)
                self.audio.play("jumpscare", 0.92)

    # ---------- Input Handling ----------

    def handle_events(self) -> None:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                self._on_key_down(ev.key)
            elif ev.type == pygame.KEYUP:
                if ev.key == pygame.K_c:
                    self._sim_close_held = False
                elif ev.key == pygame.K_x:
                    self._sim_wink_held = False
            elif ev.type == pygame.MOUSEMOTION and self.state == "playing":
                self._sim_mouse_moved = True
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                self._on_mouse_down(ev.pos, ev.button)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 3:
                self._sim_close_held = False

    def _on_key_down(self, key: int) -> None:
        if key == pygame.K_F1:
            self.debug_overlay = not self.debug_overlay
            return
        if key == pygame.K_F2:
            self.eye_turn = not self.eye_turn
            self._say(f"Xoay góc bằng ánh mắt: {'BẬT' if self.eye_turn else 'TẮT'}", 2.0)
            return
        if key == pygame.K_F3:
            self.autoplay = not self.autoplay
            if self.autoplay:
                self._pre_auto_webcam = (self.cv.mode == "webcam" or self.cv.connecting)
                self.cv.set_sim_mode(True)
                self.menu_mode = "auto"
                self.autoplayer.reset()
                if self.state == "menu":
                    self.start_new_run(skip_calibration=True)
                elif self.state == "playing":
                    self._say("AI Tự Chơi: BẬT", 1.8)
            else:
                if self._pre_auto_webcam and not self._headless:
                    self._pre_auto_webcam = False
                    self.menu_mode = "webcam"
                    self.cv.set_sim_mode(False)
                    if self.state == "playing":
                        self._say("AI Tự Chơi: TẮT — Đang bật lại Webcam...", 2.2)
                else:
                    self._pre_auto_webcam = False
                    self.menu_mode = self.cv.mode
                    if self.state == "playing":
                        self._say("AI Tự Chơi: TẮT", 1.8)
            return

        if self.modal is not None:
            if key == pygame.K_ESCAPE or (self.modal == "guide" and key in (pygame.K_RETURN, pygame.K_SPACE)):
                self.modal = None
                self.audio.play("key", 0.4)
            return

        if self.state == "menu":
            if key in (pygame.K_RETURN, pygame.K_SPACE):
                self.start_new_run()
            elif key == pygame.K_ESCAPE:
                self.running = False
        elif self.state == "elevator":
            if self._elev_phase == "wait_close":
                if key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_c):
                    self._elev_press_close()
            elif self._elev_phase == "wait_floor":
                floor_keys = {
                    pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3,
                    pygame.K_4: 4, pygame.K_5: 5, pygame.K_6: 6,
                }
                if key in floor_keys:
                    self._elev_press_floor(floor_keys[key])
                elif key in (pygame.K_SPACE, pygame.K_RETURN):
                    self._elev_press_floor(self.chapter_maps[self._elev_to_idx].floor_num)
            elif self._elev_phase == "descending":
                if key == pygame.K_1 and self._elev_perk_choices and not self._elev_picked_perk:
                    self.pick_perk(0)
                elif key == pygame.K_2 and self._elev_perk_choices and not self._elev_picked_perk:
                    self.pick_perk(1)
                elif key in (pygame.K_SPACE, pygame.K_RETURN) and self._elev_timer > 0.45:
                    self.audio.stop_sfx("elevator_ride")
                    self._load_level(self._elev_to_idx, show_banner=False)
                    self.state = "playing"
        elif self.state == "escape_seq":
            if key in (pygame.K_SPACE, pygame.K_RETURN) and self._escape_timer > 0.60:
                self._trigger_ending("victory")
        elif self.state == "calibrating":
            if key == pygame.K_ESCAPE:
                self._finish_calibration()
        elif self.state == "playing":
            if self.banner_timer > 0.0 and key in (
                pygame.K_SPACE, pygame.K_RETURN,
                pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d,
                pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT,
            ):
                self.banner_timer = 0.0
            if key == pygame.K_ESCAPE:
                self.state = "paused"
            elif key == pygame.K_m:
                self.show_minimap = not self.show_minimap
            elif key == pygame.K_f:
                self._trigger_camera_flash()
            elif key == pygame.K_SPACE and self.carrying_fuse and self.level.fuse_panel_pos is not None:
                fpx, fpy = self.level.fuse_panel_pos
                if math.hypot(self.px - fpx, self.py - fpy) < 1.65:
                    self._fuse_install_prog = min(1.0, self._fuse_install_prog + 0.35)
            elif key == pygame.K_SPACE and self._sc_active and self._sc_cd <= 0.0:
                self._sc_cd = 0.22
                self._trigger_skill_check()
            elif key == pygame.K_r and self.cv.mode == "webcam":
                self.cv.recenter_gaze()
                self.audio.play("key", 0.45)
                self._say("ĐÃ CĂN MẮT", 1.4)
            elif key in (pygame.K_MINUS, pygame.K_LEFTBRACKET) and self.cv.mode == "webcam":
                thr = self.cv.adjust_ear_threshold(-0.006)
                self._say(f"EAR: {thr:.3f}", 1.4)
            elif key in (pygame.K_EQUALS, pygame.K_RIGHTBRACKET) and self.cv.mode == "webcam":
                thr = self.cv.adjust_ear_threshold(+0.006)
                self._say(f"EAR: {thr:.3f}", 1.4)
            elif key == pygame.K_b and self.cv.mode == "sim":
                self.cv.trigger_sim_blink(0.22)
            elif key == pygame.K_c and self.cv.mode == "sim":
                self._sim_close_held = True
            elif key == pygame.K_x and self.cv.mode == "sim":
                self._sim_wink_held = True
                self.cv.trigger_sim_wink(0.55)
        elif self.state == "paused":
            if key == pygame.K_ESCAPE:
                self.state = "playing"
        elif self.state == "ending":
            if self.ending_id == "victory" and key in (pygame.K_RETURN, pygame.K_SPACE):
                self.continue_next_chapter()
            elif key in (pygame.K_RETURN, pygame.K_r):
                self.start_new_run(skip_calibration=True, keep_chapter=True)
            elif key == pygame.K_ESCAPE:
                self._cal_resume_playing = False
                self._sim_close_held = False
                self.state = "menu"

    def _on_mouse_down(self, pos: Tuple[int, int], button: int) -> None:
        if self.modal is not None:
            if button == 1:
                for k, r in self._modal_btns.items():
                    if not r.collidepoint(pos):
                        continue
                    if k == "close":
                        self.modal = None
                        self.audio.play("key", 0.4)
                    elif k == "vol_down":
                        self.audio.set_muted(False)
                        self.audio.set_master_volume(self.audio.master_volume - 0.10)
                        self.audio.play("key", 0.5)
                    elif k == "vol_up":
                        self.audio.set_muted(False)
                        self.audio.set_master_volume(self.audio.master_volume + 0.10)
                        self.audio.play("key", 0.5)
                    elif k == "mute_toggle":
                        self.audio.set_muted(not self.audio.muted)
                    elif k == "ear_down":
                        self.cv.adjust_ear_threshold(-0.006)
                        self.audio.play("key", 0.4)
                    elif k == "ear_up":
                        self.cv.adjust_ear_threshold(+0.006)
                        self.audio.play("key", 0.4)
                    elif k == "turn_down":
                        self.turn_speed_mult = round(max(0.7, min(1.5, self.turn_speed_mult - 0.1)), 2)
                        self.audio.play("key", 0.4)
                    elif k == "turn_up":
                        self.turn_speed_mult = round(max(0.7, min(1.5, self.turn_speed_mult + 0.1)), 2)
                        self.audio.play("key", 0.4)
                    elif k == "eye_turn":
                        self.eye_turn = not self.eye_turn
                        self.audio.play("key", 0.4)
                    elif k == "minimap":
                        self.show_minimap = not self.show_minimap
                        self.audio.play("key", 0.4)
                    elif k == "bodycam":
                        self.bodycam_fx = not self.bodycam_fx
                        self.audio.play("key", 0.4)
                    elif k == "reset":
                        self.audio.set_master_volume(0.85)
                        self.audio.set_muted(False)
                        self.turn_speed_mult = 1.0
                        self.eye_turn = False
                        self.show_minimap = True
                        self.bodycam_fx = True
                        self.audio.play("key", 0.5)
                    break
            return

        if self.state == "menu" and button == 1:
            for k, r in self._menu_btns.items():
                if not r.collidepoint(pos):
                    continue
                if k.startswith("diff_"):
                    self._set_difficulty(k[5:])
                    self.audio.play("key", 0.4)
                elif k.startswith("stage_"):
                    self.selected_stage = k[6:]
                    self.audio.play("key", 0.4)
                elif k.startswith("mode_"):
                    mk = k[5:]
                    self._user_picked_mode = True
                    if mk == "webcam":
                        self.autoplay = False
                        self.menu_mode = "webcam"
                        self.cv.retry_camera_async()
                    elif mk == "auto":
                        self.autoplay = True
                        self.cv.set_sim_mode(True)
                        self.menu_mode = "auto"
                    self.audio.play("key", 0.45)
                elif k == "start":
                    self.start_new_run(skip_calibration=(self.menu_mode == "auto"))
                elif k == "settings":
                    self.modal = "settings"
                    self.audio.play("key", 0.45)
                elif k == "guide":
                    self.modal = "guide"
                    self.audio.play("key", 0.45)
                return
        elif self.state == "elevator" and button == 1:
            for bk, br in self._elev_ctrl_btns.items():
                if not br.collidepoint(pos):
                    continue
                if bk == "btn_close":
                    self._elev_press_close()
                    return
                if bk == "btn_open":
                    self._elev_press_open_btn()
                    return
                if bk == "btn_alarm":
                    self._elev_press_alarm()
                    return
                if bk.startswith("floor_"):
                    self._elev_press_floor(int(bk.split("_")[1]))
                    return
                if bk.startswith("perk_") and self._elev_perk_choices and not self._elev_picked_perk:
                    self.pick_perk(int(bk.split("_")[1]))
                    return
            if self._elev_phase == "descending" and self._elev_timer > 0.45:
                self.audio.stop_sfx("elevator_ride")
                self._load_level(self._elev_to_idx, show_banner=False)
                self.state = "playing"
            return
        elif self.state == "escape_seq" and button == 1 and self._escape_timer > 0.60:
            self._trigger_ending("victory")
            return
        elif self.state == "calibrating" and button == 1:
            skip_r = self._cal_btns.get("skip")
            if skip_r and skip_r.collidepoint(pos):
                self._finish_calibration()
            return
        elif self.state == "paused" and button == 1:
            for k, r in self._pause_btns.items():
                if r.collidepoint(pos):
                    if k == "resume":
                        self.state = "playing"
                    elif k == "settings":
                        self.modal = "settings"
                        self.audio.play("key", 0.45)
                    elif k == "guide":
                        self.modal = "guide"
                        self.audio.play("key", 0.45)
                    elif k == "recal":
                        self._begin_in_game_recalibration()
                    elif k == "menu":
                        self._cal_resume_playing = False
                        self._sim_close_held = False
                        self.state = "menu"
                    return
        elif self.state == "ending" and button == 1:
            for k, r in self._end_btns.items():
                if r.collidepoint(pos):
                    if k == "continue":
                        self.continue_next_chapter()
                    elif k == "export":
                        p = self.stats.export_csv()
                        self.export_msg = f"Đã lưu: {p.name}"
                        self.audio.play("pickup", 0.55)
                    elif k == "retry":
                        self.start_new_run(skip_calibration=True, keep_chapter=True)
                    elif k == "menu":
                        self._cal_resume_playing = False
                        self._sim_close_held = False
                        self.state = "menu"
                    return
        elif self.state == "playing":
            if self.banner_timer > 0.0:
                self.banner_timer = 0.0
                return
            if self.cv.mode == "sim":
                if button == 1:
                    self.cv.trigger_sim_blink(0.22)
                elif button == 3:
                    self._sim_close_held = True

    # ---------- Step / Update ----------

    def _move_player(self, fwd: float, strafe: float, dt: float) -> None:
        sprint_spd = 3.90 if "adrenaline" in self.perks else 3.45
        spd = sprint_spd if self._sprinting else 2.35
        if self._adrenaline_timer > 0.0:
            spd *= 1.18
        dx = (math.cos(self.p_angle) * fwd - math.sin(self.p_angle) * strafe) * spd * dt
        dy = (math.sin(self.p_angle) * fwd + math.cos(self.p_angle) * strafe) * spd * dt
        rad = 0.24
        nx = self.px + dx
        ny = self.py + dy
        if not (
            is_wall(self.level.grid, nx + rad, self.py, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, nx - rad, self.py, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, nx, self.py + rad, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, nx, self.py - rad, self.exit_open, self._ghost_open_active)
        ):
            self.px = nx
        if not (
            is_wall(self.level.grid, self.px + rad, ny, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, self.px - rad, ny, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, self.px, ny + rad, self.exit_open, self._ghost_open_active)
            or is_wall(self.level.grid, self.px, ny - rad, self.exit_open, self._ghost_open_active)
        ):
            self.py = ny

        gx_c = max(0, min(len(self.level.grid[0]) - 1, int(math.floor(self.px))))
        gy_c = max(0, min(len(self.level.grid) - 1, int(math.floor(self.py))))
        on_ghost = (self.level.grid[gy_c][gx_c] == 10)
        if on_ghost and (not self._in_ghost_cell) and self._ghost_phase_cd <= 0.0:
            self._ghost_phase_cd = 1.2
            self.audio.play("echo_pulse", 0.58)
            self._shock_flash = max(self._shock_flash, 0.32)
            self.stamina = min(1.0, self.stamina + 0.15)
            self._spawn_sparks(18, (118, 246, 255), 1.15)
            self._add_combo("XUYÊN TƯỜNG ÂM GIỚI!")
        self._in_ghost_cell = on_ghost

        spd_frac = min(1.0, math.hypot(fwd, strafe))
        if spd_frac > 0.08:
            bob_hz = 11.5 if self._sprinting else 8.0
            target_amp = (10.5 if self._sprinting else 8.2) * spd_frac
            self._bob_phase = (self._bob_phase + dt * bob_hz) % math.tau
            self._bob_amp += (target_amp - self._bob_amp) * min(1.0, dt * 11.0)
            self.walk_bob = math.sin(self._bob_phase) * self._bob_amp
            step_gap = 0.36 if self._sprinting else 0.52
            self._step_timer -= dt
            if self._step_timer <= 0.0:
                self._step_timer = step_gap
                self.audio.play("footstep", 0.54 if self._sprinting else 0.44)
        else:
            self._bob_amp *= max(0.0, 1.0 - dt * 12.0)
            self.walk_bob = math.sin(self._bob_phase) * self._bob_amp

    def step(self, dt: float) -> None:
        self.total_time += dt
        prev_px, prev_py = self.px, self.py
        if self.state == "playing" and self.cv.mode == "sim" and not self.autoplay:
            if self._sim_mouse_moved:
                mx, _my = pygame.mouse.get_pos()
                gx = (mx - SCREEN_W * 0.5) / (SCREEN_W * 0.48)
            else:
                gx = 0.0
            self.cv.set_sim_input(gaze_x=gx, closed_held=self._sim_close_held, wink_held=self._sim_wink_held)

        if self.state == "playing" and self.autoplay:
            objs_r = self._build_objectives_render()
            eff_gaze_tol = self.diff.gaze_tol * self.level.gaze_tol_mult
            speed_scale = self.level.speed_mult * (self.diff.stalk_speed / 1.55)
            fwd, strafe, turn, gx = self.autoplayer.decide(
                dt, self.level, self.px, self.py, self.p_angle,
                objs_r, self.exit_open, self.level.zone_pos, self.zone_active,
                self.monsters,
                blackout_warning=(self.blackout_state in ("warn", "dark")),
                gaze_tol=eff_gaze_tol,
                speed_mult=speed_scale,
                carrying_fuse=self.carrying_fuse,
                fuse_panel_pos=self.level.fuse_panel_pos,
            )
            self.cv.set_sim_input(gaze_x=gx, closed_held=False)
            if self.banner_timer <= 0.0:
                self.p_angle += turn * 2.2 * dt
                self._move_player(fwd, strafe, dt)

        snap = self.cv.get_snapshot()
        self._last_snap = snap

        if self.state == "menu" and not self._user_picked_mode and not self.autoplay and not self.cv.connecting:
            self.menu_mode = self.cv.mode

        if self.state == "calibrating":
            if self.cv.connecting:
                return
            if self.cv.mode != "webcam":
                self.menu_mode = "sim"
                self._finish_calibration()
                return
            phase, _t, _h, dur = self._cal_steps[self._cal_idx]
            self.cv.record_calibration_sample(phase, snap)
            self._cal_timer += dt
            if self._cal_timer >= dur:
                self._cal_idx += 1
                self._cal_timer = 0.0
                self.audio.play("key", 0.55)
                if self._cal_idx >= len(self._cal_steps):
                    self._finish_calibration()
            return

        if self.state == "escape_seq":
            self.audio.update_tension(dt, 0.25, 0.0, active=False)
            self._escape_timer += dt
            if self._escape_stalker is not None and self._escape_timer < 0.65:
                self._animate_elev_stalker(self._escape_stalker, dt, 2.4, min_y=2.28, lunge=True)
            if not self._escape_slammed and self._escape_timer >= 0.22:
                self._escape_slammed = True
                self.audio.play("door_slam", 0.88)
            if not self._escape_sighed and self._escape_timer >= 0.95:
                self._escape_sighed = True
                self.audio.play("relief_sigh", 0.72)
            if self._escape_timer >= self._escape_dur:
                self._trigger_ending("victory")
            return

        if self.state == "jumpscare":
            self.audio.update_tension(dt, 1.0, 0.0, active=False)
            self._jumpscare_timer += dt
            if not self._jumpscare_static_sfx and self._jumpscare_timer >= self._jumpscare_dur * 0.72:
                self._jumpscare_static_sfx = True
                self.audio.play("static_burst", 0.78)
            if self._jumpscare_timer >= self._jumpscare_dur:
                self._trigger_ending("caught", play_sfx=False)
            return

        if self.state == "elevator":
            self.audio.update_tension(dt, 0.0, 0.0, active=False)
            self._elev_btn_flash_t = max(0.0, self._elev_btn_flash_t - dt)
            if self._elev_btn_flash_t <= 0.0:
                self._elev_btn_flash = ""
            self._elev_notice_t = max(0.0, self._elev_notice_t - dt)
            if self._elev_notice_t <= 0.0:
                self._elev_notice = ""
            self._elev_thud_shake = max(0.0, self._elev_thud_shake - dt * 2.4)
            if self._elev_hand_t > 0.0:
                self._elev_hand_t += dt / 0.36
                if self._elev_hand_t >= 1.0:
                    self._elev_hand_t = 0.0
                    self._elev_hand_key = ""
            if self._elev_impact_sparks:
                alive_esp: List[List[float]] = []
                for sp in self._elev_impact_sparks:
                    sp[4] -= dt
                    if sp[4] > 0.0:
                        sp[0] += sp[2] * dt
                        sp[1] += sp[3] * dt
                        sp[3] += 420.0 * dt
                        alive_esp.append(sp)
                self._elev_impact_sparks = alive_esp
            if self._elev_phase == "wait_close":
                self._elev_timer += dt
                entry_dur = 0.10 if self.autoplay else 0.85
                self._elev_entry_t = min(1.0, self._elev_entry_t + dt / entry_dur)
                if not self._elev_entry_step_played and self._elev_entry_t >= 0.28:
                    self._elev_entry_step_played = True
                    self.audio.play("footstep", 0.56)
                if self._elev_entry_t >= 0.35:
                    self._elev_stalker_z = self._animate_elev_stalker(self._elev_stalker, dt, 0.85, min_y=2.42, lunge=False)
                if self.autoplay and self._elev_timer >= 0.14:
                    self._elev_press_close()
                elif (not self.autoplay) and self._elev_timer >= 6.0:
                    self._elev_press_close()
                    self._elev_thud_shake = 0.85
            elif self._elev_phase == "closing":
                self._elev_close_prog = min(1.0, self._elev_close_prog + dt / 0.58)
                self._elev_stalker_z = self._animate_elev_stalker(self._elev_stalker, dt, 2.2, min_y=2.28, lunge=True)
                if self._elev_close_prog >= 1.0:
                    self._elev_phase = "wait_floor"
                    self._elev_timer = 0.0
                    self.audio.play("door_slam", 0.88)
                    self._elev_thud_shake = 1.0
                    self._spawn_elev_sparks(26)
            elif self._elev_phase == "wait_floor":
                self._elev_timer += dt
                if self.autoplay and self._elev_timer >= 0.12:
                    self._elev_press_floor(self.chapter_maps[self._elev_to_idx].floor_num)
            elif self._elev_phase == "descending":
                self._elev_timer += dt
                p_elev = min(1.0, self._elev_timer / max(0.1, self._elev_dur))
                if not self._elev_thud_done and p_elev >= 0.46:
                    self._elev_thud_done = True
                    self._elev_thud_shake = 1.0
                    self.audio.play("elevator_thud", 0.68)
                    self.audio.play("light_buzz", 0.42)
                if not self._elev_dinged and self._elev_timer >= self._elev_dur * 0.80:
                    self._elev_dinged = True
                    self.audio.play("elevator_ding", 0.65)
                if self._elev_timer >= self._elev_dur:
                    self._load_level(self._elev_to_idx, show_banner=False)
                    self.state = "playing"
            return

        if self.state != "playing":
            self.audio.update_tension(dt, 0.0, 0.0, active=False)
            return

        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
            return

        if not self._floor_story_shown:
            self._floor_story_shown = True
            self._say(self._floor_story_line(), 3.6)

        self._shake_amt = max(0.0, self._shake_amt - dt * 2.2)
        self._shock_flash = max(0.0, self._shock_flash - dt * 2.2)
        self._close_call_timer = max(0.0, self._close_call_timer - dt)
        self._spark_sfx_cd = max(0.0, self._spark_sfx_cd - dt)
        self._retina_sfx_cd = max(0.0, self._retina_sfx_cd - dt)
        self.flash_cd = max(0.0, self.flash_cd - dt)
        self._flash_boost = max(0.0, self._flash_boost - dt * 3.8)
        self._flash_dim_timer = max(0.0, self._flash_dim_timer - dt)
        self._turn_shock_cd = max(0.0, self._turn_shock_cd - dt)
        self._behind_scrape_cd = max(0.0, self._behind_scrape_cd - dt)
        self._alarm_siren_cd = max(0.0, self._alarm_siren_cd - dt)
        self._echo_timer = max(0.0, self._echo_timer - dt)
        self._echo_cd = max(0.0, self._echo_cd - dt)
        self._ghost_phase_cd = max(0.0, self._ghost_phase_cd - dt)
        self._wink_parry_cd = max(0.0, self._wink_parry_cd - dt)
        if self._blast_ring_t > 0.0:
            self._blast_ring_t += dt / 0.42
            if self._blast_ring_t >= 1.0:
                self._blast_ring_t = 0.0
        self._sc_cd = max(0.0, self._sc_cd - dt)
        self._stare_hum_cd = max(0.0, self._stare_hum_cd - dt)
        self._adrenaline_timer = max(0.0, self._adrenaline_timer - dt)
        self.phantom_reveal_timer = max(0.0, self.phantom_reveal_timer - dt)
        if self._combo_timer > 0.0:
            self._combo_timer = max(0.0, self._combo_timer - dt)
            if self._combo_timer <= 0.0:
                self.combo = 0
        if self._blink_whisper is not None:
            bw_t, bw_dur = self._blink_whisper
            bw_dur -= dt
            self._blink_whisper = (bw_t, bw_dur) if bw_dur > 0.0 else None
        if not self.autoplay and self.spawn_grace <= 0.0 and not self.exit_open:
            self.battery = max(0.25, self.battery - dt * 0.0085)
        if self._floor_fade > 0.0:
            self._floor_fade = max(0.0, self._floor_fade - dt * 2.6)
        if self._sc_feedback is not None:
            fb_txt, fb_col, fb_t = self._sc_feedback
            fb_t -= dt
            self._sc_feedback = (fb_txt, fb_col, fb_t) if fb_t > 0.0 else None
        self._overdrive_active = False
        # Update spark particles (gravity + fade)
        alive_sparks: List[List[float]] = []
        for sp in self._sparks:
            sp[4] -= dt
            if sp[4] > 0.0:
                sp[0] += sp[2] * dt
                sp[1] += sp[3] * dt
                sp[3] += 360.0 * dt
                alive_sparks.append(sp)
        self._sparks = alive_sparks

        # Ambient psychological horror scares (light flicker / stereo whisper / phantom scrape)
        if self._flicker_timer > 0.0:
            self._flicker_timer = max(0.0, self._flicker_timer - dt)
            self._flicker_val = 0.85 if (math.sin(self.total_time * 54.0) > 0.15) else 0.12
        else:
            self._flicker_val = 0.0
        if self.spawn_grace <= 0.0 and self.blackout_state == "off":
            self._ambient_scare_cd -= dt
            if self._ambient_scare_cd <= 0.0:
                self._ambient_scare_cd = self._fx_rng.uniform(9.5, 15.0)
                scare_t = self._ambient_scare_idx % 3
                self._ambient_scare_idx += 1
                pan_s = -0.88 if (self._ambient_scare_idx % 2 == 0) else 0.88
                if scare_t == 0:
                    self._flicker_timer = 0.45
                    self.audio.play("light_buzz", 0.42)
                elif scare_t == 1:
                    self.audio.play("whisper_ghost", 0.38, pan=pan_s)
                else:
                    self.audio.play("scrape", 0.24, pan=pan_s * 0.92)
        if self._subtitle_timer > 0.0:
            self._subtitle_timer -= dt
            if self._subtitle_timer <= 0.0:
                self._subtitle = None

        # Manual keyboard movement, sprint & turning (when not Auto-Playing)
        overdrive_held = False
        st_regen = 0.35 if "adrenaline" in self.perks else 0.24
        if not self.autoplay:
            keys = pygame.key.get_pressed()
            fwd = float(keys[pygame.K_w] or keys[pygame.K_UP]) - float(keys[pygame.K_s] or keys[pygame.K_DOWN])
            strafe = float(keys[pygame.K_d]) - float(keys[pygame.K_a])
            kb_turn = float(keys[pygame.K_RIGHT] or keys[pygame.K_e]) - float(keys[pygame.K_LEFT] or keys[pygame.K_q])
            want_sprint = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) and (fwd != 0.0 or strafe != 0.0)
            if want_sprint and not self._exhausted:
                self._sprinting = True
                self.stamina = max(0.0, self.stamina - dt * 0.42)
                if self.stamina <= 0.0:
                    self._exhausted = True
                    self._sprinting = False
                    self.audio.play("breath_panic", 0.55)
            else:
                self._sprinting = False
                self.stamina = min(1.0, self.stamina + dt * st_regen)
                if self._exhausted and self.stamina >= 0.28:
                    self._exhausted = False
            eye_cmd = 0.0
            if self.eye_turn and snap.eye_state in ("OPEN", "WINK") and snap.gaze_zone != "AWAY":
                yaw_n = max(-1.0, min(1.0, snap.head_yaw / 0.42))
                steer = max(-1.0, min(1.0, 0.70 * snap.gaze_x + 0.45 * yaw_n))
                dz = 0.15
                if abs(steer) > dz:
                    u = min(1.0, (abs(steer) - dz) / 0.65)
                    eye_cmd = math.copysign(u ** 1.30, steer) * 1.35
                target_vis = max(-1.0, min(1.0, eye_cmd / 1.35))
                self._eye_steer_vis += (target_vis - self._eye_steer_vis) * min(1.0, dt * 14.0)
            else:
                self._eye_steer_vis = 0.0
            turn = kb_turn if kb_turn != 0.0 else eye_cmd
            self._vel_turn += (turn - self._vel_turn) * min(1.0, dt * 18.0)
            if turn == 0.0 and abs(self._vel_turn) < 0.002:
                self._vel_turn = 0.0
            self.p_angle += self._vel_turn * 1.85 * self.turn_speed_mult * dt
            if fwd != 0.0 or strafe != 0.0:
                mag = max(1.0, math.hypot(fwd, strafe))
                tf, ts = fwd / mag, strafe / mag
                accel = 15.0
            else:
                tf, ts = 0.0, 0.0
                accel = 18.0
            self._vel_fwd += (tf - self._vel_fwd) * min(1.0, dt * accel)
            self._vel_strafe += (ts - self._vel_strafe) * min(1.0, dt * accel)
            if tf == 0.0 and abs(self._vel_fwd) < 0.01:
                self._vel_fwd = 0.0
            if ts == 0.0 and abs(self._vel_strafe) < 0.01:
                self._vel_strafe = 0.0
            self._move_player(self._vel_fwd, self._vel_strafe, dt)
        else:
            self._sprinting = False
            self.stamina = min(1.0, self.stamina + dt * 0.30)

        # Pure Real-Eye Rule: NO forced-blink meter draining!
        eff_eye = snap.eye_state
        winking_now = (eff_eye == "WINK") and self.blackout_state != "dark" and self._wink_energy > 0.02
        if winking_now:
            self._wink_energy = max(0.0, self._wink_energy - dt / 3.5)
            self._wink_alpha = min(1.0, self._wink_alpha + dt * 12.0)
        else:
            self._wink_energy = min(1.0, self._wink_energy + dt / 2.8)
            self._wink_alpha = max(0.0, self._wink_alpha - dt * 9.0)
        self._ghost_open_active = (self._echo_timer > 0.0) or (self._wink_alpha > 0.18) or self._in_ghost_cell
        if snap.completed_blink:
            self.stats.voluntary_blinks += 1
            if self._echo_cd <= 0.0 and self.blackout_state != "dark":
                dur_e = 5.5 if "echo_sense" in self.perks else 3.8
                self._echo_timer = dur_e
                self._echo_max_dur = dur_e
                self._echo_cd = 0.65
                self.phantom_reveal_timer = max(self.phantom_reveal_timer, 7.5)
                self.stats.echo_blinks += 1
                self.audio.play("echo_pulse", 0.42)
                if min(m.dist for m in self.monsters) < 5.5 and self._fx_rng.random() < 0.45:
                    wh_pool = ("NÓ VỪA ĐI QUA CỬA PHÒNG BÊN...", "ĐỪNG QUAY LẠI", "NHÌN THẲNG MẮT NÓ ĐỂ ĐẨY LÙI!")
                    self._blink_whisper = (self._fx_rng.choice(wh_pool), 0.90)
        self.moisture = 1.0
        self.forced_blink_timer = 0.0

        t_close = 1.0 if eff_eye in ("BLINK", "CLOSED") else (0.28 if eff_eye == "WINK" else 0.0)
        self.eye_closure += (t_close - self.eye_closure) * min(1.0, dt * (20.0 if t_close > self.eye_closure else 15.0))

        # Blackout cycle (Tầng 4 & Tầng 6) with smooth alpha easing
        if self.level.blackout_period > 0.0 and self.spawn_grace <= 0.0 and not self.exit_open:
            self.blackout_timer -= dt
            if self.blackout_state == "off":
                self.blackout_alpha = max(0.0, self.blackout_alpha - dt * 5.5)
                if self.blackout_timer <= self.level.blackout_warn:
                    self.blackout_state = "warn"
                    self.audio.play("forced_blink", 0.50)
            elif self.blackout_state == "warn":
                t_warn = 0.24 * (0.5 + 0.5 * math.sin(self.total_time * 38.0))
                self.blackout_alpha += (t_warn - self.blackout_alpha) * min(1.0, dt * 18.0)
                if self.blackout_timer <= 0.0:
                    self.blackout_state = "dark"
                    self.blackout_timer = self.level.blackout_dur
                    self.audio.play("stage_boom", 0.72)
                    if self.level.mission_type == "blackout_locks":
                        self.audio.play("alarm_siren", 0.28)
            elif self.blackout_state == "dark":
                self.blackout_alpha += (0.93 - self.blackout_alpha) * min(1.0, dt * 10.5)
                if self.blackout_timer <= 0.0:
                    self.blackout_state = "off"
                    self.blackout_timer = self.level.blackout_period
                    self.audio.play("key", 0.55)
        else:
            self.blackout_state = "off"
            self.blackout_alpha = max(0.0, self.blackout_alpha - dt * 6.0)

        # Update floor mission objectives across all 6 distinct floor types
        self.charging_label = ""
        self.charging_progress = 0.0
        self.zone_inside = False
        self.retina_hint = False
        self._retina_scan_prog = 0.0
        prev_sc_active = self._sc_active
        self._sc_active = False
        self._sc_target_idx = -1
        charge_sec_eff = self.level.charge_sec / (1.25 if "mechanic" in self.perks else 1.0)
        if not self.exit_open:
            mt = self.level.mission_type
            tot_n = len(self.level.objectives)
            is_seq = mt in ("timed_sequence", "twin_sequence")

            if is_seq:
                if self.seq_pos < len(self.seq_order):
                    cur_i = self.seq_order[self.seq_pos]
                    self.step_timer -= dt
                    ox, oy = self.level.objectives[cur_i]
                    if math.hypot(self.px - ox, self.py - oy) < 1.45:
                        self.obj_progress[cur_i] = min(1.0, self.obj_progress[cur_i] + dt / max(0.2, charge_sec_eff))
                        if self.obj_progress[cur_i] >= 1.0:
                            self.obj_done[cur_i] = True
                            self.seq_pos += 1
                            self.step_timer = self.level.step_time_limit
                            self.audio.play("pickup", 0.74)
                            self.audio.play("spark_zap", 0.56)
                            self._spawn_sparks(16, (96, 232, 224), 1.15)
                            # Loud radio burst lures Stalker toward this room!
                            if mt == "timed_sequence":
                                for m in self.monsters:
                                    m.lure_target = (ox, oy)
                                    m.lure_timer = 4.2
                            self._add_combo()
                            done_n = sum(self.obj_done)
                            if mt == "timed_sequence":
                                r_logs = (
                                    "RADIO 1/4: '...tiếng sóng vừa kéo quái về phòng này!'",
                                    "RADIO 2/4: '...đèn hành lang tắt lúc 03:17...'",
                                    "RADIO 3/4: '...chớp mắt mở đồ ẩn trong phòng bên!'",
                                    "RADIO 4/4: '...mở được rồi! Chạy vào thang máy!'",
                                )
                            else:
                                r_logs = (
                                    "KHÓA KÉP 1/4: 'Cẩn thận... hai cái bóng đang tách cánh!'",
                                    "KHÓA KÉP 2/4: 'Nhìn thẳng để Khóa Tâm đẩy lùi nó!'",
                                    "KHÓA KÉP 3/4: 'Chỉ còn 1 công tắc cuối cùng!'",
                                    "KHÓA KÉP 4/4: 'Thang máy tầng 1 ngay phía dưới!'",
                                )
                            if done_n <= len(r_logs):
                                self._say(r_logs[done_n - 1], 2.8)
                        else:
                            self.charging_progress = self.obj_progress[cur_i]
                            self.charging_label = f"ĐANG DÒ RADIO #{cur_i + 1}..." if mt == "timed_sequence" else f"ĐANG GIẢI MÃ #{cur_i + 1}..."
                            if not self.autoplay:
                                self._sc_active = True
                                self._sc_target_idx = cur_i
                            if self._spark_sfx_cd <= 0.0:
                                self._spark_sfx_cd = 0.55
                                self._spawn_sparks(3, (96, 232, 224), 0.7)
                                self.audio.play("spark_zap", 0.30)
                    else:
                        self.obj_progress[cur_i] = max(0.0, self.obj_progress[cur_i] - dt * 0.30)
                        self._radio_ping_cd -= dt
                        if self._radio_ping_cd <= 0.0:
                            self._radio_ping_cd = 3.4
                            ang_r = math.atan2(oy - self.py, ox - self.px)
                            rel_r = (ang_r - self.p_angle + math.pi) % math.tau - math.pi
                            self.audio.play("radio_beep", 0.24, pan=max(-0.9, min(0.9, math.sin(rel_r))))

                    if self.seq_pos >= len(self.seq_order):
                        self.step_timer = 0.0
                        self._trigger_red_alert_exit()
                    elif self.step_timer <= 0.0:
                        self.obj_progress[cur_i] = 0.0
                        self.charging_progress = 0.0
                        self.charging_label = ""
                        self.step_timer = self.level.step_time_limit
                        if len(self.seq_order) - self.seq_pos > 1:
                            self.seq_order.append(self.seq_order.pop(self.seq_pos))
                        self.audio.play("static_burst", 0.55)
                        self._say("MẤT SÓNG RADIO — CHUYỂN TRẠM KHÁC!", 1.8)

            elif mt == "finale_boss" and self.zone_active:
                if self._alarm_siren_cd <= 0.0:
                    self._alarm_siren_cd = 3.2
                    self.audio.play("alarm_siren", 0.36)
                if self.level.zone_pos is not None:
                    zx, zy = self.level.zone_pos
                    if math.hypot(self.px - zx, self.py - zy) < 1.75:
                        self.zone_inside = True
                        self.zone_progress = min(1.0, self.zone_progress + dt / max(0.5, self.level.zone_hold_sec))
                        if self.zone_progress >= 0.82 and self._zone_milestone < 3:
                            self._zone_milestone = 3
                            self._say("SẮP XONG — CHẠY VÀO CỬA THANG MÁY!", 1.8)
                        elif self.zone_progress >= 0.55 and self._zone_milestone < 2:
                            self._zone_milestone = 2
                            self._say("55% — GIỮ VỮNG ÁNH MẮT!", 1.6)
                        elif self.zone_progress >= 0.25 and self._zone_milestone < 1:
                            self._zone_milestone = 1
                            self._say("25% — CỬA ĐANG MỞ KHÓA!", 1.6)
                        if self.zone_progress >= 1.0:
                            self.zone_active = False
                            self._trigger_red_alert_exit()
                        else:
                            self.charging_label = "ĐANG GỌI THANG MÁY THOÁT HIỂM..."
                            self.charging_progress = self.zone_progress

            else:
                # Fuse-Carry installation at Tầng 6 Central Breaker Cabinet
                if self.carrying_fuse and self.level.fuse_panel_pos is not None:
                    fpx, fpy = self.level.fuse_panel_pos
                    if math.hypot(self.px - fpx, self.py - fpy) < 1.65:
                        self._fuse_install_prog = min(1.0, self._fuse_install_prog + dt / 1.80)
                        self.charging_label = "ĐANG LẮP CẦU CHÌ VÀO TỦ ĐIỆN..."
                        self.charging_progress = self._fuse_install_prog
                        if self._fuse_install_prog >= 1.0:
                            self._fuse_install_prog = 0.0
                            self.carrying_fuse = False
                            self.fuses_delivered += 1
                            self._flash_boost = max(self._flash_boost, 0.45)
                            self._shake_amt = max(self._shake_amt, 0.28)
                            self.audio.play("fuse_slam", 0.88)
                            self._spawn_sparks(24, (255, 212, 92), 1.35)
                            self._add_combo(f"ĐÃ LẮP CẦU CHÌ {self.fuses_delivered}/{tot_n}!")
                    else:
                        self._fuse_install_prog = max(0.0, self._fuse_install_prog - dt * 0.6)

                # Non-sequential objectives: power_nodes/fuses, retina_scan (+phantom), blackout_locks, finale_boss Phase 1
                for i, d in enumerate(self.obj_done):
                    if d:
                        continue
                    ox, oy = self.level.objectives[i]
                    kind = self.level.objective_kinds[i] if i < len(self.level.objective_kinds) else "active"
                    dist_o = math.hypot(self.px - ox, self.py - oy)
                    is_phantom_hidden = (i in self.level.phantom_indices) and (self.phantom_reveal_timer <= 0.0)
                    if is_phantom_hidden and dist_o < 1.65:
                        self._phantom_prox_timer += dt
                        if self._phantom_prox_timer >= 0.60:
                            self.phantom_reveal_timer = 7.5
                            self._phantom_prox_timer = 0.0
                            is_phantom_hidden = False
                            self.audio.play("echo_pulse", 0.36)
                    if kind == "retina":
                        ang_o = math.atan2(oy - self.py, ox - self.px)
                        rel_o = (ang_o - self.p_angle + math.pi) % math.tau - math.pi
                        facing_scanner = abs(rel_o) <= math.radians(28.0)
                        can_scan = (not is_phantom_hidden) and dist_o < 2.25 and facing_scanner and eff_eye in ("OPEN", "WINK") and self.blackout_state != "dark"
                        if dist_o < 2.25 and not facing_scanner:
                            self.retina_hint = True
                        if can_scan:
                            self.obj_progress[i] = min(1.0, self.obj_progress[i] + dt / max(0.2, charge_sec_eff))
                            if self.obj_progress[i] >= 1.0:
                                self.obj_done[i] = True
                                self.audio.play("pickup", 0.74)
                                self._spawn_sparks(16, (218, 122, 255), 1.05)
                                self._add_combo()
                                done_n = sum(self.obj_done)
                                if mt == "retina_scan":
                                    r_msgs = (
                                        "QUÉT 1/4: Đừng dừng lại — quay lại kiểm tra sau lưng!",
                                        "QUÉT 2/4: Chớp mắt để lộ các trạm ảo ảnh ẩn!",
                                        "QUÉT 3/4: Chỉ còn 1 trạm quét cuối!",
                                        "QUÉT 4/4: Xác nhận võng mạc xong!",
                                    )
                                    if done_n <= len(r_msgs):
                                        self._say(r_msgs[done_n - 1], 2.4)
                            elif self.obj_progress[i] >= self.charging_progress:
                                self.charging_progress = self.obj_progress[i]
                                self.charging_label = "ĐANG QUÉT MỐNG MẮT..."
                                self._retina_scan_prog = self.obj_progress[i]
                                if self._retina_sfx_cd <= 0.0:
                                    self._retina_sfx_cd = 0.48
                                    self.audio.play("retina_hum", 0.34)
                                if self._retina_scan_prog > 0.15 and self._behind_scrape_cd <= 0.0:
                                    self._behind_scrape_cd = 0.55
                                    b_pan = 0.78 if (int(self.total_time * 3.0) % 2 == 0) else -0.78
                                    self.audio.play("scrape", 0.14 + 0.34 * self._retina_scan_prog, pan=b_pan)
                        else:
                            self.obj_progress[i] = max(0.0, self.obj_progress[i] - dt * 0.12)
                    elif kind == "fuse" and self.carrying_fuse:
                        continue
                    else:
                        if kind == "reactor" and self.blackout_state == "dark" and not any(m.flash_stun_timer > 0.0 for m in self.monsters):
                            continue
                        decay = 0.40 if kind == "reactor" else 0.25
                        pick_r = 1.55 if kind == "fuse" else 1.45
                        if dist_o < pick_r:
                            self.obj_progress[i] = min(1.0, self.obj_progress[i] + dt / max(0.2, charge_sec_eff))
                            sp_col = (255, 118, 72) if kind == "reactor" else (255, 212, 92)
                            if self.obj_progress[i] >= 1.0:
                                self.obj_done[i] = True
                                self._spawn_sparks(18, sp_col, 1.2)
                                if kind == "fuse" and self.level.fuse_panel_pos is not None:
                                    self.carrying_fuse = True
                                    self.audio.play("item_pickup", 0.80)
                                    self._say("ĐÃ LẤY CẦU CHÌ — ĐEM LẮP VÀO TỦ ĐIỆN TRUNG TÂM!", 2.8)
                                else:
                                    self.audio.play("pickup", 0.72)
                                    self.audio.play("spark_zap", 0.65)
                                    self._add_combo()
                                    done_n = sum(self.obj_done)
                                    if mt == "blackout_locks":
                                        b_msgs = (
                                            "VAN ĐỎ 1/4: Nguồn điện đang chập chờn mạnh hơn...",
                                            "VAN ĐỎ 2/4: Đèn quét đỏ vừa lộ bóng nó!",
                                            "VAN ĐỎ 3/4: Chỉ còn 1 van đỏ cuối!",
                                            "VAN ĐỎ 4/4: Toàn bộ van khẩn cấp đã mở!",
                                        )
                                        if done_n <= len(b_msgs):
                                            self._say(b_msgs[done_n - 1], 2.4)
                            elif self.obj_progress[i] >= self.charging_progress:
                                self.charging_progress = self.obj_progress[i]
                                self.charging_label = "ĐANG RÚT CẦU CHÌ..." if kind == "fuse" else ("ĐANG VẶN VAN ĐỎ..." if kind == "reactor" else "ĐANG ĐÓNG CẦU DAO...")
                                if not self.autoplay:
                                    self._sc_active = True
                                    self._sc_target_idx = i
                                if self._spark_sfx_cd <= 0.0:
                                    self._spark_sfx_cd = 0.55
                                    self._spawn_sparks(3, sp_col, 0.72)
                                    self.audio.play("spark_zap", 0.30)
                        else:
                            self.obj_progress[i] = max(0.0, self.obj_progress[i] - dt * decay)

                if all(self.obj_done) and not self.carrying_fuse:
                    if mt == "finale_boss":
                        self.zone_active = True
                        self.zone_progress = 0.0
                        self._zone_milestone = 0
                        self._alarm_siren_cd = 3.2
                        self.audio.play("stage_boom", 0.76)
                        self.audio.play("alarm_siren", 0.58)
                        self._say("CÒI BÁO ĐỘNG ĐÃ KÍCH — GIỮ VÙNG XANH GỌI THANG MÁY!", 2.6)
                    else:
                        self._trigger_red_alert_exit()

        # Update Skill-Check sweeping needle while actively repairing a console
        if self._sc_active:
            if not prev_sc_active:
                self._sc_pos = 0.05
                self._sc_dir = 1.0
                self._reset_skill_check_zone()
            self._sc_pos += self._sc_dir * 0.88 * dt
            if self._sc_pos >= 1.0:
                self._sc_pos = 1.0
                self._sc_dir = -1.0
            elif self._sc_pos <= 0.0:
                self._sc_pos = 0.0
                self._sc_dir = 1.0

        # Shadow Pickup collection (Pin / Flash / Adrenaline)
        for i, (pkx, pky, pkind) in enumerate(self.level.pickups):
            if i < len(self._pickups_taken) and self._pickups_taken[i]:
                continue
            if math.hypot(self.px - pkx, self.py - pky) < 1.15:
                self._pickups_taken[i] = True
                self.stats.pickups_got += 1
                self.audio.play("item_pickup", 0.78)
                self._spawn_sparks(12, (118, 248, 192), 1.0)
                if pkind == "battery":
                    self.battery = min(1.0, self.battery + 0.55)
                    self._add_combo("ĐÃ NHẶT PIN ĐÈN PIN (+55%)")
                elif pkind == "flash":
                    self.flash_cd = 0.0
                    self._add_combo("ĐÃ NHẶT TỤ FLASH — SẴN SÀNG [F]!")
                else:
                    self.stamina = 1.0
                    self._exhausted = False
                    self._adrenaline_timer = 5.0
                    self._add_combo("ADRENALINE! TỐC ĐỘ TĂNG 5s")

        # Smoothly slide 3D elevator doors open once unlocked (1.45s tense escape grind!)
        if self.exit_open and self.exit_open_anim < 1.0:
            self.exit_open_anim = min(1.0, self.exit_open_anim + dt / 1.45)
        if self._red_alert and self._alarm_siren_cd <= 0.0:
            self._alarm_siren_cd = 3.6
            self.audio.play("alarm_siren", 0.34)

        # Check reaching open EXIT gate -> descend via elevator or escape climax!
        if self.exit_open and math.hypot(self.px - self.level.exit_pos[0], self.py - self.level.exit_pos[1]) < 0.85:
            self.floors_cleared += 1
            if self.level_idx + 1 < len(self.chapter_maps):
                self._start_elevator(self.level_idx + 1)
                return
            self._start_escape_sequence()
            return

        # Smooth whip-pan camera jolt (eliminates jarring 1-frame 32° stutter)
        if abs(self._jolt_rem) > 1e-4:
            step_j = self._jolt_rem * min(1.0, dt * 13.0)
            if abs(self._jolt_rem - step_j) < 0.004:
                step_j = self._jolt_rem
            self.p_angle += step_j
            self._jolt_rem -= step_j

        # Update ALL monsters (STRICT eye rule + Psychic Jolt + Blackout!)
        if self.spawn_grace > 0.0:
            self.spawn_grace = max(0.0, self.spawn_grace - dt)
            for m in self.monsters:
                m.dist = math.hypot(m.x - self.px, m.y - self.py)
                m.state = "FROZEN"
                m.is_seen = True
                m.in_fov = True
                m.los_clear = True
        else:
            is_dark = self.blackout_state == "dark"
            inv_dt = 1.0 / max(1e-3, dt)
            pvx = (self.px - prev_px) * inv_dt
            pvy = (self.py - prev_py) * inv_dt
            eff_jolt = self.level.jolt_period * (1.35 if "iron_nerve" in self.perks else 1.0)
            for i, m in enumerate(self.monsters):
                others = [(om.x, om.y) for j, om in enumerate(self.monsters) if j != i]
                m_ev = m.update(
                    dt=dt,
                    grid=self.level.grid,
                    px=self.px,
                    py=self.py,
                    p_angle=self.p_angle,
                    eye_state=eff_eye,
                    gaze_x=snap.gaze_x,
                    gaze_zone=snap.gaze_zone,
                    exit_open=self.exit_open,
                    diff=self.diff,
                    speed_mult=self.level.speed_mult,
                    gaze_tol_mult=self.level.gaze_tol_mult,
                    jolt_period=eff_jolt,
                    blackout=is_dark,
                    pvx=pvx,
                    pvy=pvy,
                    others=others,
                )
                if m_ev.jolt_angle != 0.0:
                    self._jolt_rem += m_ev.jolt_angle
                    self._shake_amt = max(self._shake_amt, 0.45)
                if m_ev.play_snap:
                    self.audio.play("neck_snap", 0.65, pan=m_ev.pan)
                if m_ev.play_scrape:
                    self.audio.play("scrape", 0.30 + 0.55 * max(0.0, 1.0 - m.dist / 9.0), pan=m_ev.pan)
                if m_ev.shake > 0.0:
                    self._shake_amt = max(self._shake_amt, m_ev.shake)
                if m.state == "CAUGHT":
                    self._start_jumpscare()
                    return

        # Stare-Burn Active Eye-Combat ("KHÓA TÂM ĐỐT QUÁI")
        self._stare_burn_max = 0.0
        if self.spawn_grace <= 0.0 and eff_eye == "OPEN" and self.blackout_state != "dark":
            for m in self.monsters:
                if m.los_clear and m.burn_cd <= 0.0 and m.flash_stun_timer <= 0.0 and m.dist < 5.8:
                    ang_m = math.atan2(m.y - self.py, m.x - self.px)
                    rel_m = abs(((ang_m - self.p_angle + math.pi) % math.tau) - math.pi)
                    gaze_err = abs(snap.gaze_x - (m.screen_u * 2.0 - 1.0))
                    if rel_m < math.radians(13.0) and gaze_err < 0.32:
                        m.stare_burn = min(1.0, m.stare_burn + dt / 1.65)
                        if self._stare_hum_cd <= 0.0:
                            self._stare_hum_cd = 0.38
                            self.audio.play("retina_hum", 0.24 + 0.20 * m.stare_burn)
                        if m.stare_burn >= 1.0:
                            m.apply_stare_burn_recoil(self.level.grid, self.px, self.py, self.exit_open)
                            self._blast_ring_t = 0.001
                            self.audio.play("stare_burn_pop", 0.88)
                            self._spawn_sparks(24, (132, 248, 255), 1.4)
                            self._shock_flash = max(self._shock_flash, 0.45)
                            self._shake_amt = max(self._shake_amt, 0.35)
                            self.stamina = min(1.0, self.stamina + 0.25)
                            self.stats.stare_burns += 1
                            if self.zone_active:
                                self.zone_progress = min(1.0, self.zone_progress + 0.18)
                                self._add_combo("KHÓA TÂM +18% GỌI THANG MÁY!")
                            else:
                                self._add_combo("KHÓA TÂM ĐẨY LÙI QUÁI!")
                    else:
                        m.stare_burn = max(0.0, m.stare_burn - dt * 1.4)
                else:
                    m.stare_burn = max(0.0, m.stare_burn - dt * 1.6)
                if m.stare_burn > self._stare_burn_max:
                    self._stare_burn_max = m.stare_burn
        else:
            for m in self.monsters:
                m.stare_burn = max(0.0, m.stare_burn - dt * 2.0)

        # One-Eye WINK-PARRY ("PHẢN ĐÒN TÂM LINH") counters Psychic Jolt while keeping monster 0.0 m/s frozen!
        if eff_eye == "WINK" and self._wink_parry_cd <= 0.0 and self.blackout_state != "dark" and self.spawn_grace <= 0.0:
            for m in self.monsters:
                if m.is_seen and m.los_clear and m.jolt_charge >= 0.50 and m.flash_stun_timer <= 0.0:
                    m.apply_stare_burn_recoil(self.level.grid, self.px, self.py, self.exit_open, push_dist=2.8, stun_sec=2.6)
                    self._wink_parry_cd = 1.5
                    self._blast_ring_t = 0.001
                    self._shock_flash = max(self._shock_flash, 0.72)
                    self._shake_amt = max(self._shake_amt, 0.45)
                    self.stamina = min(1.0, self.stamina + 0.35)
                    self.battery = min(1.0, self.battery + 0.20)
                    self.audio.play("stare_burn_pop", 0.92)
                    self._spawn_sparks(32, (118, 252, 255), 1.6)
                    self.stats.stare_burns += 1
                    if self.zone_active:
                        self.zone_progress = min(1.0, self.zone_progress + 0.20)
                    self._add_combo("PHẢN ĐÒN TÂM LINH! (NHÁY 1 MẮT)")
                    break

        # Post-Blink / Post-Blackout Shock & Close-Call Adrenaline Detector + Echo-Blink / Blink-Shift trigger
        eyes_dark = (self.eye_closure > 0.42) or (self.blackout_state == "dark")
        if eyes_dark and not self._was_eyes_dark:
            self._pre_dark_dists = [m.dist for m in self.monsters]
        elif (not eyes_dark) and self._was_eyes_dark:
            if self.blackout_state != "dark" and self._echo_cd <= 0.0:
                dur_e = 5.5 if "echo_sense" in self.perks else 3.8
                self._echo_timer = dur_e
                self._echo_max_dur = dur_e
                self._echo_cd = 0.65
                self.phantom_reveal_timer = max(self.phantom_reveal_timer, 7.5)
                self.stats.echo_blinks += 1
                self.audio.play("echo_pulse", 0.42)
            if len(self._pre_dark_dists) == len(self.monsters):
                max_jump = 0.0
                min_vis = 99.0
                pan_shock = 0.0
                for pd, m in zip(self._pre_dark_dists, self.monsters):
                    if m.in_fov and m.los_clear:
                        jump = pd - m.dist
                        if jump > max_jump:
                            max_jump = jump
                            pan_shock = max(-0.85, min(0.85, (m.screen_u - 0.5) * 1.6))
                        if m.dist < min_vis:
                            min_vis = m.dist
                if max_jump >= 0.55 and min_vis < 5.0:
                    self._shock_flash = min(1.0, 0.58 + max_jump * 0.30)
                    self._shake_amt = max(self._shake_amt, 0.55)
                    self.audio.play("shock_sting", 0.68, pan=pan_shock)
                    if min_vis < 2.4:
                        self.stats.close_calls += 1
                        self._close_call_timer = 1.6
        self._was_eyes_dark = eyes_dark

        # Turn-Around Shock Detector (flipping around onto a close monster!)
        if self.spawn_grace <= 0.0 and not eyes_dark and len(self._prev_in_fov) == len(self.monsters):
            for prev_seen, m in zip(self._prev_in_fov, self.monsters):
                if (not prev_seen) and m.in_fov and m.los_clear and m.dist < 3.0 and self._turn_shock_cd <= 0.0:
                    self._turn_shock_cd = 5.5
                    self._shock_flash = max(self._shock_flash, 0.55)
                    self._shake_amt = max(self._shake_amt, 0.48)
                    t_pan = max(-0.85, min(0.85, (m.screen_u - 0.5) * 1.6))
                    self.audio.play("gasp_shock", 0.65)
                    self.audio.play("shock_sting", 0.52, pan=t_pan)
                    if m.dist < 2.2:
                        self.stats.close_calls += 1
                        self._close_call_timer = 1.4
                    break
        self._prev_in_fov = [m.in_fov for m in self.monsters]

        # Smooth handheld flashlight inertia driven by walk bob, turn velocity & gaze
        target_fl_x = max(-0.44, min(0.44, snap.gaze_x * 0.28 - self._vel_turn * 0.14 + math.sin(self.total_time * 1.7) * 0.025))
        target_fl_y = max(-0.28, min(0.28, self.walk_bob * 0.008 + math.cos(self.total_time * 2.1) * 0.02))
        self._fl_ox += (target_fl_x - self._fl_ox) * min(1.0, dt * 9.5)
        self._fl_oy += (target_fl_y - self._fl_oy) * min(1.0, dt * 9.5)

        closest_m = min(self.monsters, key=lambda m: m.dist)
        # Heartbeat & fear ONLY surge when a monster is VERY close (< 3.8m) OR during blackout!
        if closest_m.dist < 3.8:
            close_prox = max(0.0, min(1.0, ((3.8 - closest_m.dist) / 3.0) ** 1.25))
        else:
            close_prox = 0.0
        unseen_close = any((not m.is_seen) and m.dist < 4.2 for m in self.monsters)
        jolt_close = max((m.jolt_charge for m in self.monsters if m.dist < 4.8), default=0.0)
        jolt_boost = 0.16 * max(0.0, (jolt_close - 0.55) / 0.45)
        if self.blackout_state == "dark":
            blackout_fear = 0.82
        elif self.blackout_state == "warn":
            blackout_fear = 0.40
        else:
            blackout_fear = 0.0
        target_fear = min(
            1.0,
            max(
                blackout_fear,
                close_prox + (0.14 if unseen_close else 0.0) + jolt_boost,
            ) + (0.12 if (self.blackout_state == "dark" and close_prox > 0.2) else 0.0),
        )
        rate = 4.8 if target_fear > self.fear_level else 1.5
        self.fear_level += (target_fear - self.fear_level) * min(1.0, dt * rate)
        target_bpm = 70.0 + self.fear_level * 102.0 + self._shock_flash * 26.0
        bpm_rate = 5.2 if target_bpm > self.display_bpm else 1.8
        self.display_bpm += (target_bpm - self.display_bpm) * min(1.0, dt * bpm_rate)
        self.audio.update_tension(dt, self.fear_level, 0.0, active=True)
        self.stats.update(
            dt=dt, level_idx=self.level_idx, ear_avg=snap.ear_avg, ear_threshold=snap.ear_threshold,
            eye_state=eff_eye, gaze_x=snap.gaze_x, gaze_zone=snap.gaze_zone, moisture=self.moisture,
            monster_dist=closest_m.dist, monster_state=closest_m.state,
            can_see_monster=all(m.is_seen for m in self.monsters), keycards_got=sum(self.obj_done),
            fps=snap.fps, latency_ms=snap.latency_ms,
        )

    # ---------- Render ----------

    def render(self) -> None:
        snap = self._last_snap
        if self.state == "menu":
            msg = "AI tự động" if self.menu_mode == "auto" else self.cv.status_message
            self._menu_btns = self.renderer.draw_menu(self.total_time, self.diff_key, self.menu_mode, self.selected_stage, msg)
        elif self.state == "calibrating":
            if self.cv.connecting:
                ttl = "Đang kết nối webcam..."
                hint = "Chờ webcam khởi động hoặc bấm Bỏ qua (ESC) để chơi ngay"
                prog = 0.0
            else:
                _ph, ttl, hint, dur = self._cal_steps[min(self._cal_idx, len(self._cal_steps) - 1)]
                prog = min(1.0, self._cal_timer / max(0.1, dur))
            self._cal_btns = self.renderer.draw_calibration(ttl, hint, prog, snap)
        elif self.state == "elevator":
            p_elev = min(1.0, self._elev_timer / max(0.1, self._elev_dur)) if self._elev_phase == "descending" else 0.0
            flk_d = 0.0
            if self._elev_phase == "descending" and 0.44 <= p_elev <= 0.58:
                flk_d = 0.78 if math.sin(self.total_time * 62.0) > 0.1 else 0.15
            all_btns = self.renderer.draw_elevator_transition(
                self.chapter_maps[self._elev_from_idx],
                self.chapter_maps[self._elev_to_idx],
                p_elev,
                self.total_time,
                thud_shake=self._elev_thud_shake,
                flicker_dim=flk_d,
                perk_choices=self._elev_perk_choices,
                picked_perk=self._elev_picked_perk,
                elev_phase=self._elev_phase,
                close_prog=self._elev_close_prog,
                stalker_z=self._elev_stalker_z,
                btn_flash=self._elev_btn_flash,
                notice=self._elev_notice,
                entry_t=self._elev_entry_t,
                entry_pose=(self._elev_entry_x, self._elev_entry_y, self._elev_entry_ang),
                stalker_ref=self._elev_stalker,
                next_monster_ref=self._elev_next_monster,
                hand_key=self._elev_hand_key,
                hand_t=self._elev_hand_t,
                impact_sparks=self._elev_impact_sparks,
                bodycam=self.bodycam_fx,
            )
            self._elev_ctrl_btns = all_btns
            self._elev_perk_btns = {k: v for k, v in all_btns.items() if k.startswith("perk_")}
        elif self.state == "escape_seq":
            self.renderer.draw_escape_sequence(
                min(1.0, self._escape_timer / max(0.1, self._escape_dur)),
                self.total_time,
                chapter=self.chapter,
                level=self.level,
                stalker_ref=self._escape_stalker,
                bodycam=self.bodycam_fx,
            )
        elif self.state == "jumpscare":
            self.renderer.draw_jumpscare(
                min(1.0, self._jumpscare_timer / max(0.1, self._jumpscare_dur)),
                self.total_time,
            )
        elif self.state in ("playing", "paused"):
            t = self.total_time
            env_t = 0.65 + 0.35 * math.sin(t * 2.1) * math.cos(t * 0.9)
            trem = ((self.fear_level ** 1.55) + self._shake_amt * 1.35) * env_t
            tremor_yaw = (0.55 * math.sin(t * 7.3) + 0.30 * math.sin(t * 11.7 + 1.1) + 0.15 * math.sin(t * 17.3 + 2.4)) * 0.020 * trem
            tremor_y = (0.50 * math.cos(t * 8.1) + 0.35 * math.sin(t * 13.4 + 0.7) + 0.15 * math.cos(t * 19.2)) * 11.0 * trem
            tremor_x = int((0.55 * math.sin(t * 9.4 + 0.4) + 0.45 * math.cos(t * 14.9 + 1.9)) * 7.5 * trem)
            bob = self.walk_bob + tremor_y
            render_angle = self.p_angle + tremor_yaw
            closest_m = min(self.monsters, key=lambda m: m.dist)
            prox = max(0.0, min(1.0, ((3.8 - closest_m.dist) / 3.0) ** 1.25)) if closest_m.dist < 3.8 else 0.0
            objs_r = self._build_objectives_render()
            door_ease = 1.0 - (1.0 - self.exit_open_anim) ** 3
            alarm_p = (0.5 + 0.5 * math.sin(t * 9.0)) if (
                self._red_alert
                or self.blackout_state in ("warn", "dark")
                or self.zone_active
                or (self.step_timer > 0.0 and self.step_timer <= 3.5)
            ) else 0.0
            sparks_render = [
                (sp[0], sp[1], min(1.0, sp[4] / 0.5), (int(sp[5]), int(sp[6]), int(sp[7])), sp[8])
                for sp in self._sparks
            ]
            echo_a = min(1.0, self._echo_timer / max(0.1, self._echo_max_dur)) if self._echo_timer > 0.0 else 0.0
            fl_sc = 1.35 if "flashlight_boost" in self.perks else 1.0
            perk_labels = [_PERK_MAP[p] for p in sorted(self.perks) if p in _PERK_MAP]
            pickups_r = self._build_pickups_render()
            self.renderer.draw_world(
                self.level, self.px, self.py, render_angle, self.exit_open,
                self.monsters, objs_r, self.total_time, bob,
                self.eye_closure, 0.0, prox, snap.eye_state == "FACE_LOST",
                blackout_alpha=self.blackout_alpha,
                shake_x=tremor_x,
                fear_level=self.fear_level,
                exit_open_anim=door_ease,
                fl_ox=self._fl_ox,
                fl_oy=self._fl_oy,
                flicker=self._flicker_val,
                shock_flash=self._shock_flash,
                alarm_pulse=alarm_p,
                bodycam=self.bodycam_fx,
                particles=sparks_render,
                retina_scan_prog=self._retina_scan_prog,
                flash_boost=self._flash_boost,
                flash_dim=(1.0 if self._flash_dim_timer > 0.0 else 0.0),
                echo_alpha=echo_a,
                flashlight_scale=fl_sc,
                floor_fade=self._floor_fade,
                pickups_render=pickups_r,
                battery_level=self.battery,
                wink_alpha=self._wink_alpha,
                blast_ring_t=self._blast_ring_t,
            )
            ctx_prompt = ""
            if any(m.is_seen and m.los_clear and m.jolt_charge >= 0.50 for m in self.monsters):
                ctx_prompt = "QUÁI SẮP GIẬT — NHÁY 1 MẮT [X] ĐỂ PHẢN ĐÒN!"
            elif self.carrying_fuse and self.level.fuse_panel_pos is not None and math.hypot(self.px - self.level.fuse_panel_pos[0], self.py - self.level.fuse_panel_pos[1]) < 1.85:
                ctx_prompt = "BẤM [SPACE] ĐỂ CẮM CẦU CHÌ NGAY"
            elif self.exit_open and math.hypot(self.px - self.level.exit_pos[0], self.py - self.level.exit_pos[1]) < 3.6:
                ctx_prompt = "BƯỚC VÀO CABIN THANG MÁY → ĐÓNG CỬA"
            elif self.blackout_state == "dark":
                ctx_prompt = "MẤT ĐIỆN — BẤM [F] CHỚP FLASH HOẶC LÙI TRÁNH"
            elif any(
                self.level.grid[gy][gx] == 10 and math.hypot(self.px - (gx + 0.5), self.py - (gy + 0.5)) < 2.2
                for gy in range(len(self.level.grid))
                for gx in range(len(self.level.grid[0]))
            ):
                ctx_prompt = "ĐANG MỞ CỔNG ÂM GIỚI — BƯỚC XUYÊN TƯỜNG!" if self._ghost_open_active else "TƯỜNG ẢO — CHỚP [B] / NHÁY 1 MẮT [X] ĐỂ XUYÊN QUA"
            elif self.level.phantom_indices and self.phantom_reveal_timer <= 0.0:
                if any(
                    not self.obj_done[i] and math.hypot(self.px - self.level.objectives[i][0], self.py - self.level.objectives[i][1]) < 3.4
                    for i in self.level.phantom_indices
                ):
                    ctx_prompt = "TRẠM ẢO ẢNH — CHỚP MẮT ĐỂ HIỆN HÌNH"
            live_bpm = int(round(self.display_bpm))
            self.renderer.draw_hud(
                self.level, self._mission_hud_text(), self._mission_progress_ratio(),
                self.exit_open, self.monsters, self.px, self.py, render_angle,
                objs_r, snap, show_minimap=self.show_minimap,
                autoplay_status=(self.autoplayer.status if self.autoplay else ""),
                subtitle=self._subtitle, eye_turn=self.eye_turn,
                charging_label=self.charging_label,
                charging_progress=self.charging_progress,
                step_timer=(self.step_timer if self.level.mission_type in ("timed_sequence", "twin_sequence") and not self.exit_open else 0.0),
                step_limit=self.level.step_time_limit,
                zone_active=self.zone_active,
                zone_inside=self.zone_inside,
                zone_progress=self.zone_progress,
                blackout_state=self.blackout_state,
                blackout_cd=max(0.0, self.blackout_timer),
                retina_hint=self.retina_hint,
                shake_x=tremor_x,
                fear_level=self.fear_level,
                chapter=self.chapter,
                eye_steer=self._eye_steer_vis,
                bpm=live_bpm,
                clock_sec=self.total_time,
                bodycam=self.bodycam_fx,
                close_call_timer=self._close_call_timer,
                stamina=self.stamina,
                exhausted=self._exhausted,
                flash_cd=self.flash_cd,
                flash_max_cd=self._flash_max_cd,
                flash_stun_active=any(m.flash_stun_timer > 0.0 for m in self.monsters),
                overdrive_active=self._overdrive_active,
                sc_active=self._sc_active,
                sc_pos=self._sc_pos,
                sc_z0=self._sc_z0,
                sc_z1=self._sc_z1,
                sc_feedback=self._sc_feedback,
                echo_alpha=echo_a,
                active_perks=perk_labels,
                battery_level=self.battery,
                carrying_fuse=self.carrying_fuse,
                red_alert=self._red_alert,
                combo=self.combo,
                stare_burn_max=self._stare_burn_max,
                blink_whisper=self._blink_whisper,
                pickups_render=pickups_r,
                context_prompt=ctx_prompt,
                walk_bob=self.walk_bob,
                sprinting=self._sprinting,
                wink_alpha=self._wink_alpha,
                wink_energy=self._wink_energy,
                ghost_open=self._ghost_open_active,
            )
            if self.debug_overlay:
                self.renderer.draw_debug_overlay(snap, self.monster, self.level)
            if self.banner_timer > 0.0:
                self.renderer.draw_stage_banner(self.level, min(1.0, self.banner_timer / max(0.3, self.banner_dur) * 1.4))
            if self.state == "paused":
                self._pause_btns = self.renderer.draw_pause(self.audio.muted, self.eye_turn)
        elif self.state == "ending":
            self._end_btns = self.renderer.draw_ending(
                self.ending_id, self.stats, self.export_msg,
                chapter=self.chapter, floors_cleared=self.floors_cleared,
            )
        if self.modal == "settings":
            self._modal_btns = self.renderer.draw_settings(
                self.audio.master_volume,
                self.audio.muted,
                snap.ear_threshold,
                self.turn_speed_mult,
                self.eye_turn,
                self.show_minimap,
                bodycam=self.bodycam_fx,
            )
        elif self.modal == "guide":
            self._modal_btns = self.renderer.draw_guide()
        pygame.display.flip()

    def run(self) -> None:
        try:
            while self.running:
                dt = min(0.05, self.clock.tick(TARGET_FPS) / 1000.0)
                self.handle_events()
                self.step(dt)
                self.render()
        finally:
            self.cv.stop()
            self.audio.stop_all()
            pygame.quit()
