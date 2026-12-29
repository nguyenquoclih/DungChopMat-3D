"""Configuration and difficulty presets for Đừng Chớp Mắt (3D Containment Escape)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"

# Display & 3D Raycaster
SCREEN_W = 1280
SCREEN_H = 720
TARGET_FPS = 60
RAY_W = 640
RAY_H = 360
FOV = math.radians(66.0)
GAME_TITLE = "ĐỪNG CHỚP MẮT — 3D Containment Escape"

# CV Camera Defaults (640x480 for fast, low-latency iris & blink tracking)
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30
DEBOUNCE_FRAMES = 4
BLINK_MIN_SEC = 0.06
BLINK_MAX_SEC = 0.35
FACE_LOST_GRACE_SEC = 0.75
DEFAULT_EAR_OPEN = 0.28
DEFAULT_EAR_CLOSED = 0.12
EAR_THRESHOLD_RATIO = 0.25

# Palette
BLACK = (0, 0, 0)
WHITE = (238, 240, 236)
UI_TEXT = (224, 230, 226)
UI_DIM = (146, 158, 154)
UI_ACCENT = (96, 222, 214)       # teal = FROZEN / locked
UI_WARN = (240, 192, 86)         # amber = keycard / caution
UI_DANGER = (228, 66, 68)        # crimson = UNSEEN / BLINK_LUNGE
UI_GREEN = (104, 236, 162)       # green = EXIT unlocked / victory
UI_BORDER = (58, 76, 82)

STAGE_START_CHOICES: List[Tuple[str, str]] = [
    ("all", "6 Tầng Đủ"),
    ("0", "Tầng 6"),
    ("1", "Tầng 5"),
    ("2", "Tầng 4"),
    ("3", "Tầng 3"),
    ("4", "Tầng 2"),
    ("5", "Tầng 1"),
]


@dataclass(frozen=True)
class DifficultyConfig:
    key: str
    label: str
    rating: str
    stalk_speed: float      # tiles/sec when unseen (looking away / wall / back turned)
    blink_speed: float      # tiles/sec continuous surge while blinking/closed/face lost
    blink_burst: float      # instant teleport-step (tiles) on blink onset
    max_open_sec: float     # seconds before Blink Meter hits 0 -> forced blink
    forced_blink_sec: float # duration of forced involuntary blink
    gaze_tol: float         # tolerance between player's eye gaze_x and monster screen_x
    kill_dist: float        # world tiles distance to catch player


DIFFICULTIES: Dict[str, DifficultyConfig] = {
    "easy": DifficultyConfig(
        key="easy",
        label="Dễ",
        rating="2/5",
        stalk_speed=0.95,
        blink_speed=2.1,
        blink_burst=0.32,
        max_open_sec=18.0,
        forced_blink_sec=0.45,
        gaze_tol=0.72,
        kill_dist=0.66,
    ),
    "normal": DifficultyConfig(
        key="normal",
        label="Chuẩn",
        rating="3/5",
        stalk_speed=1.35,
        blink_speed=3.0,
        blink_burst=0.58,
        max_open_sec=14.0,
        forced_blink_sec=0.60,
        gaze_tol=0.62,
        kill_dist=0.68,
    ),
    "nightmare": DifficultyConfig(
        key="nightmare",
        label="Ác Mộng",
        rating="5/5",
        stalk_speed=1.90,
        blink_speed=4.6,
        blink_burst=0.85,
        max_open_sec=10.0,
        forced_blink_sec=0.85,
        gaze_tol=0.48,
        kill_dist=0.72,
    ),
}
DIFFICULTY_ORDER = ["easy", "normal", "nightmare"]
DEFAULT_DIFFICULTY = "normal"
