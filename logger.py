"""10 Hz CSV telemetry logger for Đừng Chớp Mắt (Blink Detection + Eye Tracking)."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from config import LOGS_DIR

CSV_COLUMNS = [
    "elapsed_sec",
    "level_idx",
    "ear_avg",
    "ear_threshold",
    "eye_state",
    "gaze_x",
    "gaze_zone",
    "moisture",
    "monster_dist",
    "monster_state",
    "can_see_monster",
    "keycards_got",
    "fps",
    "latency_ms",
]


@dataclass
class SessionStats:
    difficulty: str = "normal"
    mode: str = "sim"
    ending_id: str = ""
    elapsed_sec: float = 0.0
    voluntary_blinks: int = 0
    forced_blinks: int = 0
    close_calls: int = 0
    perfect_checks: int = 0
    echo_blinks: int = 0
    clutch_flashes: int = 0
    stare_burns: int = 0
    pickups_got: int = 0
    max_combo: int = 0
    longest_stare_sec: float = 0.0
    _cur_stare_sec: float = 0.0
    _frozen_sec: float = 0.0
    _fps_sum: float = 0.0
    _lat_sum: float = 0.0
    _sample_n: int = 0
    _log_accum: float = 0.0
    rows: List[dict] = field(default_factory=list)

    def reset(self, difficulty: str, mode: str) -> None:
        self.difficulty = difficulty
        self.mode = mode
        self.ending_id = ""
        self.elapsed_sec = 0.0
        self.voluntary_blinks = 0
        self.forced_blinks = 0
        self.close_calls = 0
        self.perfect_checks = 0
        self.echo_blinks = 0
        self.clutch_flashes = 0
        self.stare_burns = 0
        self.pickups_got = 0
        self.max_combo = 0
        self.longest_stare_sec = 0.0
        self._cur_stare_sec = 0.0
        self._frozen_sec = 0.0
        self._fps_sum = 0.0
        self._lat_sum = 0.0
        self._sample_n = 0
        self._log_accum = 0.0
        self.rows.clear()

    @property
    def freeze_ratio_pct(self) -> float:
        return (self._frozen_sec / max(1e-3, self.elapsed_sec)) * 100.0

    @property
    def survivor_grade(self) -> tuple[str, str]:
        if self.ending_id != "victory":
            return ("C", "HÚ VÍA")
        score = (
            self.freeze_ratio_pct * 0.65
            + min(30.0, self.perfect_checks * 6.0)
            + min(15.0, self.clutch_flashes * 5.0)
            + min(15.0, self.stare_burns * 5.0)
            + min(10.0, self.max_combo * 2.5)
            + min(10.0, self.echo_blinks * 1.5)
            - min(24.0, self.close_calls * 3.0)
        )
        if score >= 78.0:
            return ("S+", "THẦN KINH THÉP")
        if score >= 62.0:
            return ("A", "BẢN LĨNH")
        if score >= 45.0:
            return ("B", "SỐNG SÓT")
        return ("C", "HÚ VÍA")

    @property
    def avg_fps(self) -> float:
        return self._fps_sum / max(1, self._sample_n)

    @property
    def avg_latency_ms(self) -> float:
        return self._lat_sum / max(1, self._sample_n)

    def update(
        self,
        dt: float,
        level_idx: int,
        ear_avg: float,
        ear_threshold: float,
        eye_state: str,
        gaze_x: float,
        gaze_zone: str,
        moisture: float,
        monster_dist: float,
        monster_state: str,
        can_see_monster: bool,
        keycards_got: int,
        fps: float,
        latency_ms: float,
    ) -> None:
        self.elapsed_sec += dt
        if eye_state == "OPEN":
            self._cur_stare_sec += dt
            self.longest_stare_sec = max(self.longest_stare_sec, self._cur_stare_sec)
        else:
            self._cur_stare_sec = 0.0
        if can_see_monster:
            self._frozen_sec += dt
        if fps > 0:
            self._fps_sum += fps
            self._lat_sum += latency_ms
            self._sample_n += 1
        self._log_accum += dt
        if self._log_accum >= 0.10:
            self._log_accum -= 0.10
            self.rows.append({
                "elapsed_sec": round(self.elapsed_sec, 2),
                "level_idx": level_idx,
                "ear_avg": round(ear_avg, 3),
                "ear_threshold": round(ear_threshold, 3),
                "eye_state": eye_state,
                "gaze_x": round(gaze_x, 3),
                "gaze_zone": gaze_zone,
                "moisture": round(moisture, 3),
                "monster_dist": round(monster_dist, 2),
                "monster_state": monster_state,
                "can_see_monster": int(can_see_monster),
                "keycards_got": keycards_got,
                "fps": round(fps, 1),
                "latency_ms": round(latency_ms, 1),
            })

    def export_csv(self, output_dir: Path | None = None) -> Path:
        out = output_dir or LOGS_DIR
        out.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = self.ending_id or "session"
        path = out / f"dung_chop_mat_3d_{self.difficulty}_{tag}_{ts}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        return path
