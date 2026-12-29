"""Entry point for Đừng Chớp Mắt — 3D Containment Escape."""

from __future__ import annotations

import argparse

from config import DEFAULT_DIFFICULTY, DIFFICULTY_ORDER
from game import DontBlink3DGame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đừng Chớp Mắt — 3D Containment Escape (SCP-173 inspired)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--sim", action="store_true", help="Force mouse/keyboard simulation mode")
    parser.add_argument("--autoplay", action="store_true", help="Launch directly in AI Auto-Play mode")
    parser.add_argument("--difficulty", choices=DIFFICULTY_ORDER, default=DEFAULT_DIFFICULTY, help="Difficulty preset")
    parser.add_argument("--mute", action="store_true", help="Disable audio output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    game = DontBlink3DGame(
        camera_index=args.camera,
        force_sim=args.sim,
        difficulty=args.difficulty,
        audio_enabled=(not args.mute),
        autoplay=args.autoplay,
    )
    game.run()


if __name__ == "__main__":
    main()
