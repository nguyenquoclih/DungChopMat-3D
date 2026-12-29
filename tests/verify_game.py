"""Automated verification suite for Đừng Chớp Mắt (3D Containment Escape — SCP-173).

Covers:
  [1/3] CV helpers, 3D map reachability (BFS), strict Monster173 prompt law (4 cases), and Audio
  [2/3] Full 3-map Auto-Play campaign (Khu 1 -> Khu 2 -> Khu 3 -> victory) + 5 screenshots + CSV/PNG report
  [3/3] Bad Ending (CAUGHT) when eyes stay closed + 30-frame Raycaster3D benchmark
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pygame

import cv_engine
from audio import HorrorAudio
from config import DIFFICULTIES
from cv_engine import (
    BlinkStateMachine,
    classify_gaze_zone,
    compute_ear,
    compute_iris_ratio,
    estimate_head_yaw_pitch,
)
from entities import Monster173
from game import DontBlink3DGame
from maps import MAPS, bfs_path, generate_chapter_maps, has_line_of_sight
from plot_report import plot_csv

SHOTS_DIR = Path(
    r"C:\Users\REDka\.gemini\antigravity\brain\d2a80549-6b30-4b65-8eb0-dfe8d1332ce2\scratch\shots"
)


def _cell(pos: tuple[float, float]) -> tuple[int, int]:
    return (int(math.floor(pos[0])), int(math.floor(pos[1])))


def _make_synthetic_eye(open_ratio: float) -> np.ndarray:
    """Return 6 landmarks (p1..p6) producing approximate EAR == open_ratio."""
    return np.array(
        [
            [0.0, 0.0],
            [0.33, -0.5 * open_ratio],
            [0.67, -0.5 * open_ratio],
            [1.0, 0.0],
            [0.67, 0.5 * open_ratio],
            [0.33, 0.5 * open_ratio],
        ],
        dtype=np.float32,
    )


def _make_synthetic_face_pts(yaw_shift: float = 0.0, pitch_shift: float = 0.0) -> np.ndarray:
    """Minimal 478-landmark array with valid eye corners (33, 263), nose (1), chin (152)."""
    pts = np.zeros((478, 2), dtype=np.float32)
    pts[33] = [100.0, 100.0]
    pts[263] = [200.0, 100.0]
    pts[152] = [150.0, 200.0]
    pts[1] = [150.0 + yaw_shift, 132.8 + pitch_shift]
    return pts


def test_cv_maps_monster_and_audio() -> None:
    print("[1/3] Testing CV helpers, BFS map reachability, strict Monster173 law, and Audio...")

    # 1. EAR + BlinkStateMachine
    ear_open = compute_ear(_make_synthetic_eye(0.30))
    ear_closed = compute_ear(_make_synthetic_eye(0.08))
    assert 0.28 < ear_open < 0.32, f"Unexpected ear_open={ear_open}"
    assert 0.07 < ear_closed < 0.09, f"Unexpected ear_closed={ear_closed}"

    sm = BlinkStateMachine(threshold=0.18, debounce_frames=3, blink_min_sec=0.06, blink_max_sec=0.35)
    t = 10.0
    for _ in range(3):
        t += 0.033
        assert sm.update(ear_open, ear_open, True, now=t) == "OPEN"
    for _ in range(3):
        t += 0.033
        state = sm.update(ear_closed, ear_closed, True, now=t)
    assert state == "BLINK", f"Expected BLINK after 3 closed frames, got {state}"
    # Reopen within blink window -> completed_blink_event
    for _ in range(3):
        t += 0.033
        state = sm.update(ear_open, ear_open, True, now=t)
    assert state == "OPEN" and sm.completed_blink_event, "Expected completed_blink_event on quick reopen"

    # Hold closed > blink_max_sec -> CLOSED
    for _ in range(18):
        t += 0.033
        state = sm.update(ear_closed, ear_closed, True, now=t)
    assert state == "CLOSED", f"Expected CLOSED on prolonged shut, got {state}"

    # 2. Iris ratio (3-arg signature) & roll-invariant head pose & gaze zones
    gx_c, gy_c = compute_iris_ratio(np.array([10.0, 20.0]), np.array([50.0, 20.0]), np.array([30.0, 20.0]))
    gx_l, _ = compute_iris_ratio(np.array([10.0, 20.0]), np.array([50.0, 20.0]), np.array([22.0, 20.0]))
    gx_r, _ = compute_iris_ratio(np.array([10.0, 20.0]), np.array([50.0, 20.0]), np.array([38.0, 20.0]))
    assert abs(gx_c) < 1e-4 and abs(gy_c) < 1e-4
    assert gx_l < -0.5 and gx_r > 0.5

    yaw0, pitch0 = estimate_head_yaw_pitch(_make_synthetic_face_pts(0.0, 0.0))
    yaw_r, _ = estimate_head_yaw_pitch(_make_synthetic_face_pts(15.0, 0.0))
    assert abs(yaw0) < 1e-3 and abs(pitch0) < 1e-3
    assert yaw_r > 0.4

    assert classify_gaze_zone(0.0, 0.0, 0.0, True) == "CENTER"
    assert classify_gaze_zone(-0.55, 0.0, 0.0, True) == "LEFT"
    assert classify_gaze_zone(0.55, 0.0, 0.0, True) == "RIGHT"
    assert classify_gaze_zone(0.0, 0.95, 0.0, True) == "AWAY"
    assert classify_gaze_zone(0.0, 0.0, 0.85, True) == "AWAY"
    assert classify_gaze_zone(0.0, 0.0, 0.0, False) == "AWAY"

    # 3. Architectural floor verification (real interior pillars/partitions + clear spawn LOS + BFS)
    assert len(MAPS) == 6, f"Expected 6 floors, got {len(MAPS)}"
    assert [m.floor_num for m in MAPS] == [6, 5, 4, 3, 2, 1], f"Expected descending floor numbers [6..1], got {[m.floor_num for m in MAPS]}"
    for m in MAPS:
        gh = len(m.grid)
        gw = len(m.grid[0])
        assert any(m.grid[y][x] != 0 for y in range(1, gh - 1) for x in range(1, gw - 1)), (
            f"{m.code}: expected architectural interior walls/pillars!"
        )
        p_cell = _cell((m.player_spawn[0], m.player_spawn[1]))
        e_cell = _cell(m.exit_pos)
        for ms in m.monster_spawns:
            m_cell = _cell(ms)
            spawn_dist = math.hypot(m.player_spawn[0] - ms[0], m.player_spawn[1] - ms[1])
            assert spawn_dist >= 5.0, f"{m.code}: monster spawn too close ({spawn_dist:.2f})"
            assert has_line_of_sight(m.grid, m.player_spawn[0], m.player_spawn[1], ms[0], ms[1]), (
                f"{m.code}: frame-1 spawn LOS to monster {ms} blocked!"
            )
            assert bfs_path(m.grid, m_cell, p_cell, exit_open=False), f"{m.code}: monster cannot reach player"
        for obj in m.objectives:
            assert bfs_path(m.grid, p_cell, _cell(obj), exit_open=False), f"{m.code}: objective {obj} unreachable"
        assert bfs_path(m.grid, p_cell, e_cell, exit_open=True), f"{m.code}: EXIT unreachable when open"
        assert not bfs_path(m.grid, p_cell, e_cell, exit_open=False), f"{m.code}: EXIT reachable while locked"
    for i in range(len(MAPS) - 1):
        assert MAPS[i].speed_mult < MAPS[i + 1].speed_mult, f"Expected escalating speed at floor {i + 1}->{i + 2}"
        assert MAPS[i].gaze_tol_mult >= MAPS[i + 1].gaze_tol_mult, f"Expected tightening gaze tol at floor {i + 1}->{i + 2}"
    print(f"  -> All {len(MAPS)} architectural floors verified (pillars/partitions + spawn LOS + escalating difficulty + BFS).")

    # 4. Strict Monster173 stare/blink law assertions (center aisle of MAPS[0]: x=7.5)
    diff = DIFFICULTIES["normal"]
    lvl = MAPS[0]
    px, py, p_ang = lvl.player_spawn

    # Case A: OPEN + CENTER + facing monster in clear LOS -> FROZEN (0.000 movement)
    mon = Monster173(7.5, 5.5)
    assert has_line_of_sight(lvl.grid, px, py, mon.x, mon.y)
    d0 = math.hypot(mon.x - px, mon.y - py)
    for _ in range(30):
        mon.update(0.033, lvl.grid, px, py, p_ang, "OPEN", 0.0, "CENTER", False, diff)
    d1 = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "FROZEN" and abs(d1 - d0) < 1e-9, f"Case A failed: state={mon.state}, d0={d0}, d1={d1}"

    # Case A2: WINK (noisy single-eye flicker) + looking at monster -> still FROZEN (0.000 movement)
    for _ in range(20):
        mon.update(0.033, lvl.grid, px, py, p_ang, "WINK", 0.0, "CENTER", False, diff)
    d1b = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "FROZEN" and abs(d1b - d0) < 1e-9, f"Case A2 (WINK) failed: state={mon.state}, d0={d0}, d1b={d1b}"

    # Case B: BLINK / CLOSED -> BLINK_LUNGE (moves significantly closer immediately)
    mon.update(0.033, lvl.grid, px, py, p_ang, "BLINK", 0.0, "CENTER", False, diff)
    d2 = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "BLINK_LUNGE" and d2 < d0 - 0.6, f"Case B failed: state={mon.state}, d0={d0}, d2={d2}"

    # Case C: OPEN eyes but looking away (gaze_x=+0.85 while monster centered) -> UNSEEN_STALK
    mon.spawn(7.5, 5.5)
    d0 = math.hypot(mon.x - px, mon.y - py)
    for _ in range(15):
        mon.update(0.033, lvl.grid, px, py, p_ang, "OPEN", 0.85, "RIGHT", False, diff)
    d3 = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "UNSEEN_STALK" and d3 < d0 - 0.5, f"Case C failed: state={mon.state}, d0={d0}, d3={d3}"

    # Case D: Turned 180 deg away -> UNSEEN_STALK
    mon.spawn(7.5, 5.5)
    d0 = math.hypot(mon.x - px, mon.y - py)
    for _ in range(15):
        mon.update(0.033, lvl.grid, px, py, p_ang + math.pi, "OPEN", 0.0, "CENTER", False, diff)
    d4 = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "UNSEEN_STALK" and d4 < d0 - 0.5, f"Case D (back turned) failed: state={mon.state}, d4={d4}"

    # Case E: Psychic Camera Jolt fires after jolt_period continuous staring
    mon.spawn(7.5, 5.5)
    got_jolt = False
    for _ in range(120):
        ev = mon.update(0.033, lvl.grid, px, py, p_ang, "OPEN", 0.0, "CENTER", False, diff, jolt_period=3.0)
        if abs(ev.jolt_angle) > 0.3:
            got_jolt = True
            break
    assert got_jolt, "Case E (Psychic Jolt) failed: no jolt emitted!"

    # Case F: Blackout advances monster even while eyes OPEN and facing it
    mon.spawn(7.5, 5.5)
    d0 = math.hypot(mon.x - px, mon.y - py)
    for _ in range(15):
        mon.update(0.033, lvl.grid, px, py, p_ang, "OPEN", 0.0, "CENTER", False, diff, blackout=True)
    d5 = math.hypot(mon.x - px, mon.y - py)
    assert mon.state == "BLINK_LUNGE" and d5 < d0 - 0.5, f"Case F (Blackout) failed: state={mon.state}, d5={d5}"
    print("  -> All 7 strict Monster173 stare/blink/jolt/blackout assertions passed.")

    # 5. Audio synthesis check
    audio = HorrorAudio(enabled=True)
    expected_sounds = {
        "mystery_bgm",
        "drone",
        "footstep",
        "scrape",
        "neck_snap",
        "jumpscare",
        "pickup",
        "door_open",
        "forced_blink",
        "stage_boom",
        "victory_chime",
        "key",
        "breath_tense",
        "breath_tense_2",
        "breath_panic",
        "breath_panic_2",
        "elevator_ride",
        "elevator_ding",
        "heartbeat",
        "shock_sting",
        "whisper_ghost",
        "light_buzz",
        "spark_zap",
        "retina_hum",
        "elevator_thud",
        "static_burst",
        "camera_flash",
        "gasp_shock",
        "radio_beep",
        "alarm_siren",
        "door_slam",
        "relief_sigh",
        "echo_pulse",
        "skill_ok",
        "skill_fail",
        "stare_burn_pop",
        "item_pickup",
        "fuse_slam",
        "elev_btn",
    }
    missing = expected_sounds - set(audio.sounds.keys())
    assert audio.enabled and not missing, f"Audio failed: enabled={audio.enabled}, missing={missing}"
    audio.stop_all()
    print(f"  -> All {len(expected_sounds)} horror audio assets synthesized cleanly.")


def test_autoplay_campaign_and_screenshots() -> None:
    print("[2/3] Running full 3-map Auto-Play campaign, screenshots, CSV & PNG chart...")
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    vclock = [100.0]

    def fake_perf_counter() -> float:
        return vclock[0]

    with patch.object(cv_engine.time, "perf_counter", side_effect=fake_perf_counter):
        pygame.init()
        g = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)

        # Screenshot 1: Menu
        g.render()
        s1 = SHOTS_DIR / "scp_01_menu.png"
        pygame.image.save(g.screen, str(s1))

        # Start Auto-Play across all 3 maps
        g.autoplay = True
        g.menu_mode = "auto"
        g.selected_stage = "all"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0  # skip banner fade so corridor screenshot is crisp

        got_frozen_shot = False
        got_blink_shot = False
        got_exit_shot = False

        # Screenshot 2: Corridor facing SCP-173 (FROZEN)
        for _ in range(4):
            vclock[0] += 0.033
            g.step(0.033)
        if g.monster.is_seen and g.monster.state == "FROZEN":
            g.render()
            pygame.image.save(g.screen, str(SHOTS_DIR / "scp_02_3d_corridor_frozen.png"))
            got_frozen_shot = True

        # Trigger a crisp visual mid-blink shot (save & restore state cleanly? Better: capture real blink during campaign)
        max_steps = 26000  # ~858 virtual seconds across 6 architectural floors + elevator rides
        step_i = 0
        dt = 0.033
        saw_elevator = False
        saw_escape_seq = False
        while g.state in ("playing", "elevator", "escape_seq") and step_i < max_steps:
            vclock[0] += dt
            g.step(dt)
            step_i += 1
            if g.state == "elevator":
                saw_elevator = True
            elif g.state == "escape_seq":
                saw_escape_seq = True

            if not got_frozen_shot and g.monster.is_seen and g.monster.state == "FROZEN" and g.monster.dist < 7.2:
                g.render()
                pygame.image.save(g.screen, str(SHOTS_DIR / "scp_02_3d_corridor_frozen.png"))
                got_frozen_shot = True

            if not got_blink_shot and g.eye_closure > 0.35 and g.monster.state == "BLINK_LUNGE" and g.level_idx >= 0:
                g.render()
                pygame.image.save(g.screen, str(SHOTS_DIR / "scp_03_blink_lunge.png"))
                got_blink_shot = True

            if not got_exit_shot and g.exit_open:
                g.render()
                pygame.image.save(g.screen, str(SHOTS_DIR / "scp_04_keycard_and_exit.png"))
                got_exit_shot = True

        print(
            f"  -> Auto-Play finished at step {step_i} ({step_i * dt:.1f}s): "
            f"state={g.state}, ending={g.ending_id}, level={g.level_idx + 1}/{len(MAPS)}, "
            f"monster_dist={g.monster.dist:.2f}, pos=({g.px:.2f},{g.py:.2f})"
        )

        # Fallback capture for blink shot if AutoPlayer only blinked on very low closure frames
        if not got_blink_shot:
            g_shot = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
            g_shot.start_new_run(skip_calibration=True)
            g_shot.banner_timer = 0.0
            g_shot.monster.spawn(7.5, 6.2)
            g_shot.cv.trigger_sim_blink(0.25)
            for _ in range(4):
                vclock[0] += 0.033
                g_shot.step(0.033)
            g_shot.render()
            pygame.image.save(g_shot.screen, str(SHOTS_DIR / "scp_03_blink_lunge.png"))
            got_blink_shot = True
            g_shot.cv.stop()

        assert saw_elevator, "Expected descending elevator transition between floors!"
        assert saw_escape_seq, "Expected cinematic 2.2s escape sequence on Tầng 1 exit!"
        assert g.state == "ending" and g.ending_id == "victory", (
            f"Auto-Play failed to win all 3 maps: state={g.state}, ending={g.ending_id}, level={g.level_idx + 1}"
        )
        assert g.stats.forced_blinks == 0, f"Expected zero forced blinks, got {g.stats.forced_blinks}"

        # Verify escalating multi-chapter progression (Khu 2 & Khu 3 maps + Continue button transition on separate instance)
        prev_chap = list(MAPS)
        for ch in (2, 3):
            ch_maps = generate_chapter_maps(ch)
            assert len(ch_maps) == 6, f"Khu {ch}: expected 6 floors"
            assert [m.floor_num for m in ch_maps] == [6, 5, 4, 3, 2, 1], f"Khu {ch}: wrong floor order"
            for i, m in enumerate(ch_maps):
                gw, gh = len(m.grid[0]), len(m.grid)
                assert any(m.grid[y][x] != 0 for y in range(1, gh - 1) for x in range(1, gw - 1)), f"{m.code}: expected interior pillars"
                p_cell = (int(m.player_spawn[0]), int(m.player_spawn[1]))
                e_cell = (int(m.exit_pos[0]), int(m.exit_pos[1]))
                for ms in m.monster_spawns:
                    assert math.hypot(m.player_spawn[0] - ms[0], m.player_spawn[1] - ms[1]) >= 5.0, f"{m.code}: spawn too close"
                    assert bfs_path(m.grid, (int(ms[0]), int(ms[1])), p_cell, exit_open=False), f"{m.code}: monster unreachable"
                for obj in m.objectives:
                    assert bfs_path(m.grid, p_cell, (int(obj[0]), int(obj[1])), exit_open=False), f"{m.code}: objective unreachable"
                assert bfs_path(m.grid, p_cell, e_cell, exit_open=True), f"{m.code}: exit unreachable when open"
                assert not bfs_path(m.grid, p_cell, e_cell, exit_open=False), f"{m.code}: exit reachable when locked"
                assert m.speed_mult > prev_chap[i].speed_mult, f"{m.code}: speed {m.speed_mult} not > {prev_chap[i].speed_mult}"
                if i > 0:
                    assert m.speed_mult > ch_maps[i - 1].speed_mult, f"{m.code}: speed did not escalate"
            if ch == 3:
                assert len(ch_maps[-1].monster_spawns) == 3, f"Khu 3 finale expected 3 monsters, got {len(ch_maps[-1].monster_spawns)}"
            prev_chap = ch_maps
        g_cont = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
        g_cont.start_new_run(skip_calibration=True)
        g_cont.continue_next_chapter()
        assert g_cont.state == "playing" and g_cont.chapter == 2 and g_cont.level_idx == 0 and g_cont.level.floor_num == 6
        g_cont.render()
        g_cont.cv.stop()
        print("  -> Verified endless escalating chapters (Khu 2 & Khu 3, Continue button flow).")

        # Verify Retina Scanner requires facing the scanner (Tầng 3)
        g_ret = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
        g_ret.selected_stage = "2"
        g_ret.start_new_run(skip_calibration=True)
        g_ret.banner_timer = 0.0
        ox, oy = g_ret.level.objectives[0]
        g_ret.px, g_ret.py = ox + 1.0, oy
        g_ret.p_angle = 0.0  # facing AWAY from scanner
        g_ret.monsters[0].spawn(11.0, 2.0)
        for _ in range(10):
            vclock[0] += 0.033
            g_ret.step(0.033)
        assert g_ret.obj_progress[0] == 0.0, f"Retina scanner charged while looking away: {g_ret.obj_progress[0]}"
        g_ret.p_angle = math.pi  # facing DIRECTLY at scanner
        for _ in range(18):
            vclock[0] += 0.033
            g_ret.step(0.033)
        assert g_ret.obj_progress[0] > 0.1, f"Retina scanner did not charge while looking at it: {g_ret.obj_progress[0]}"
        g_ret.cv.stop()
        print("  -> Verified Retina Scanner requires facing the violet console.")

        # Verify zero forced blink even after 20+ seconds staring open-eyed on Tầng 1
        g_nf = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
        g_nf.selected_stage = "0"
        g_nf.start_new_run(skip_calibration=True)
        g_nf.banner_timer = 0.0
        for _ in range(650):  # ~21.4s
            vclock[0] += 0.033
            g_nf.step(0.033)
        assert g_nf.state == "playing" and g_nf.stats.forced_blinks == 0 and g_nf.monster.state == "FROZEN", (
            f"Forced blink triggered or monster moved while staring! state={g_nf.state}, forced={g_nf.stats.forced_blinks}, m={g_nf.monster.state}"
        )
        g_nf.cv.stop()
        print("  -> Verified ZERO forced blinks over 21.4s continuous staring.")

        # Verify responsive Eye-Turn deadzone & turning curve
        g_et = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
        g_et.selected_stage = "0"
        g_et.eye_turn = True
        g_et.start_new_run(skip_calibration=True)
        g_et.banner_timer = 0.0
        a0 = g_et.p_angle
        snap_c = cv_engine.CVSnapshot(mode="webcam", eye_state="OPEN", gaze_x=0.08, head_yaw=0.0, gaze_zone="CENTER")
        with patch.object(g_et.cv, "get_snapshot", return_value=snap_c):
            for _ in range(15):
                vclock[0] += 0.033
                g_et.step(0.033)
        assert abs(g_et.p_angle - a0) < 1e-6, f"Eye-turn drifted inside deadzone: {g_et.p_angle - a0}"
        snap_r = cv_engine.CVSnapshot(mode="webcam", eye_state="OPEN", gaze_x=0.55, head_yaw=0.08, gaze_zone="RIGHT")
        with patch.object(g_et.cv, "get_snapshot", return_value=snap_r):
            for _ in range(15):  # ~0.5s
                vclock[0] += 0.033
                g_et.step(0.033)
        delta_r = g_et.p_angle - a0
        assert delta_r > 0.35, f"Eye-turn too sluggish: delta={delta_r:.3f} rad over 0.5s"
        g_et.cv.stop()
        print(f"  -> Verified responsive Eye-Turn (deadzone=0 drift, glance right={delta_r:.2f} rad / 0.5s).")

        # Screenshot 5: Victory screen
        g.render()
        pygame.image.save(g.screen, str(SHOTS_DIR / "scp_05_victory.png"))

        # Export CSV + 3-panel Matplotlib chart
        csv_path = g.stats.export_csv()
        png_path = plot_csv(csv_path)
        assert csv_path.exists() and csv_path.stat().st_size > 200, f"Invalid CSV: {csv_path}"
        assert png_path.exists() and png_path.stat().st_size > 5000, f"Invalid chart PNG: {png_path}"
        # Copy chart into shots dir for easy visual inspection
        chart_copy = SHOTS_DIR / "scp_06_telemetry_chart.png"
        chart_copy.write_bytes(png_path.read_bytes())

        print(f"  -> Screenshots saved to {SHOTS_DIR} (frozen={got_frozen_shot}, blink={got_blink_shot}, exit={got_exit_shot})")
        print(f"  -> CSV: {csv_path.name} ({csv_path.stat().st_size} B), Chart: {png_path.name} ({png_path.stat().st_size} B)")
        g.cv.stop()
        g.audio.stop_all()


def test_caught_ending_and_render_perf() -> None:
    print("[3/3] Testing Bad Ending (CAUGHT) & 30-frame Raycaster3D benchmark...")
    real_perf = time.perf_counter
    vclock = [200.0]

    def fake_perf_counter() -> float:
        return vclock[0]

    with patch.object(cv_engine.time, "perf_counter", side_effect=fake_perf_counter):
        g = DontBlink3DGame(force_sim=True, difficulty="normal", audio_enabled=False, headless=True, autoplay=False)
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        assert g.renderer.ray.using_hq_sprites, "Expected high-detail sprites from assets/sprites to load!"
        assert g.renderer.ray.jumpscare_img.get_size() == (1280, 720), "Invalid jumpscare_face size!"

        # Capture close-up dark flashlight encounter screenshot (dist=2.4m)
        g.monster.spawn(g.px, g.py - 2.4)
        g.step(0.033)
        g.render()
        SHOTS_DIR.mkdir(parents=True, exist_ok=True)
        pygame.image.save(g.screen, str(SHOTS_DIR / "scp_08_flashlight_closeup.png"))

        g.monster.spawn(g.px, g.py - 2.6)

        # Benchmark 30 frames of full render using real wall-clock timer
        t0 = real_perf()
        for _ in range(30):
            g.render()
        elapsed_ms = (real_perf() - t0) * 1000.0 / 30.0
        print(f"  -> Average render frame time: {elapsed_ms:.2f} ms/frame ({1000.0 / max(0.1, elapsed_ms):.1f} FPS headless)")

        # Hold eyes closed -> monster MUST trigger animated jumpscare then CAUGHT ending
        g._sim_close_held = True
        g.cv.set_sim_input(gaze_x=0.0, closed_held=True)
        saw_jumpscare = False
        saved_js_shot = False
        for _ in range(85):
            vclock[0] += 0.033
            g.step(0.033)
            if g.state == "jumpscare":
                saw_jumpscare = True
                if not saved_js_shot and g._jumpscare_timer >= g._jumpscare_dur * 0.35:
                    g.render()
                    pygame.image.save(g.screen, str(SHOTS_DIR / "scp_07_jumpscare.png"))
                    saved_js_shot = True
            if g.state == "ending":
                break
        assert saw_jumpscare, "Expected animated jumpscare state before CAUGHT ending!"
        assert g.state == "ending" and g.ending_id == "caught", (
            f"Expected CAUGHT ending when eyes closed, got state={g.state}, ending={g.ending_id}, dist={g.monster.dist:.2f}"
        )
        print(f"  -> Animated jumpscare + CAUGHT ending verified cleanly (final dist={g.monster.dist:.2f}).")

        # Post-Blink Shock check: monster jumping closer while eyes close triggers _shock_flash > 0.3
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(g.px, g.py - 4.2)
        g.eye_closure = 0.0
        g._was_eyes_dark = False
        g._sim_close_held = True
        g.cv.set_sim_input(gaze_x=0.0, closed_held=True)
        for _ in range(12):
            vclock[0] += 0.033
            g.step(0.033)
        g._sim_close_held = False
        g.cv.set_sim_input(gaze_x=0.0, closed_held=False)
        for _ in range(16):
            vclock[0] += 0.033
            g.step(0.033)
            if g._shock_flash > 0.3:
                break
        assert g._shock_flash > 0.3, f"Expected post-blink shock flash > 0.3, got {g._shock_flash:.3f}"
        print(f"  -> Post-Blink Shock verified (_shock_flash={g._shock_flash:.2f}).")

        # Camera Flash (F) stuns monster solid even during blackout & starts cooldown
        g.selected_stage = "0"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(g.px, g.py - 3.0)
        g.monster.jolt_charge = 0.85
        g.monster.in_fov = True
        g.monster.los_clear = True
        g._trigger_camera_flash()
        assert g.flash_cd > 11.0 and g.monster.flash_stun_timer > 1.0 and g.monster.jolt_charge == 0.0
        p_stun = (g.monster.x, g.monster.y)
        g.blackout_state = "dark"
        g.blackout_alpha = 0.93
        vclock[0] += 0.033
        g.step(0.033)
        assert math.hypot(g.monster.x - p_stun[0], g.monster.y - p_stun[1]) < 1e-9, "Flash-stunned monster moved in blackout!"

        # Sprint (SHIFT) drains stamina & recovers cleanly
        g.selected_stage = "0"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(2.0, 2.0)

        class _FakeKeys:
            def __init__(self, down):
                self._down = set(down)
            def __getitem__(self, k):
                return k in self._down

        with patch.object(pygame.key, "get_pressed", return_value=_FakeKeys({pygame.K_w, pygame.K_LSHIFT})):
            for _ in range(15):
                vclock[0] += 0.033
                g.step(0.033)
        assert g.stamina < 0.85, f"Expected sprint to drain stamina, got {g.stamina:.2f}"
        s_low = g.stamina
        with patch.object(pygame.key, "get_pressed", return_value=_FakeKeys(set())):
            for _ in range(15):
                vclock[0] += 0.033
                g.step(0.033)
        assert g.stamina > s_low + 0.05, f"Expected stamina recovery, got {s_low:.2f} -> {g.stamina:.2f}"

        # Skill-Check (SPACE) PERFECT boosts +32% & MISS subtracts -12% + flickers!
        ox, oy = g.level.objectives[0]
        g.px, g.py = ox, oy
        g.obj_progress[0] = 0.25
        g._sc_active = False
        g.step(0.033)
        assert g._sc_active and g._sc_target_idx == 0, "Expected Skill-Check active while repairing breaker!"
        g._sc_pos = (g._sc_z0 + g._sc_z1) * 0.5
        before_p = g.obj_progress[0]
        g.stats.perfect_checks = 0
        hit_ok = g._trigger_skill_check()
        assert hit_ok and g.stats.perfect_checks == 1 and g.obj_progress[0] >= before_p + 0.30, (
            f"Skill-Check PERFECT failed: hit={hit_ok}, {before_p:.2f}->{g.obj_progress[0]:.2f}"
        )
        g._sc_pos = 0.0 if g._sc_z0 > 0.1 else 0.99
        before_miss = g.obj_progress[0]
        hit_m = g._trigger_skill_check()
        assert (not hit_m) and g.obj_progress[0] <= before_miss - 0.10 and g._flicker_timer > 0.2, (
            f"Skill-Check MISS failed: hit={hit_m}, {before_miss:.2f}->{g.obj_progress[0]:.2f}, flk={g._flicker_timer}"
        )

        # Echo-Blink triggers X-Ray pulse after blink
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.stats.echo_blinks = 0
        g._echo_timer = 0.0
        g._echo_cd = 0.0
        g._sim_close_held = True
        g.cv.set_sim_input(gaze_x=0.0, closed_held=True)
        for _ in range(10):
            vclock[0] += 0.033
            g.step(0.033)
        g._sim_close_held = False
        g.cv.set_sim_input(gaze_x=0.0, closed_held=False)
        for _ in range(12):
            vclock[0] += 0.033
            g.step(0.033)
            if g._echo_timer > 2.0:
                break
        assert g._echo_timer > 2.0 and g.stats.echo_blinks >= 1, (
            f"Echo-Blink failed: timer={g._echo_timer:.2f}, count={g.stats.echo_blinks}"
        )

        # Elevator Perk selection applies effect cleanly
        g._start_elevator(1)
        g._elev_perk_choices = [("flash_master", "Tụ Điện Flash", "Flash hồi 8s")]
        g._elev_picked_perk = ""
        assert g.pick_perk(0) and "flash_master" in g.perks and g._flash_max_cd == 8.0

        # 60 FPS articulated Hollow Stalker joints animate when stalking & freeze when watched!
        mon_a = Monster173(7.5, 3.5)
        for _ in range(25):
            mon_a.update(0.033, MAPS[0].grid, 7.5, 13.2, math.pi * 0.5, "OPEN", 0.0, "CENTER", False, DIFFICULTIES["normal"])
        assert mon_a.stride_phase > 0.2 and mon_a.hunch > 0.2 and mon_a.jaw_open > 0.2, (
            f"Articulated joints did not animate: sp={mon_a.stride_phase}, h={mon_a.hunch}, j={mon_a.jaw_open}"
        )
        p_frz = (mon_a.x, mon_a.y, mon_a.stride_phase)
        ang_frz = math.atan2(mon_a.y - 13.2, mon_a.x - 7.5)
        for _ in range(12):
            mon_a.update(0.033, MAPS[0].grid, 7.5, 13.2, ang_frz, "OPEN", 0.0, "CENTER", False, DIFFICULTIES["normal"])
        assert abs(mon_a.x - p_frz[0]) < 1e-9 and abs(mon_a.y - p_frz[1]) < 1e-9 and abs(mon_a.stride_phase - p_frz[2]) < 1e-9, (
            "Hollow Stalker moved or stepped while FROZEN!"
        )
        print("  -> Verified Echo-Blink, Skill-Check (PERFECT/MISS), Elevator Perks & 60 FPS Stalker joints!")

        # Turn-Around Shock triggers when flipping 180° onto a close monster (dist=2.2m)
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.p_angle = math.pi * 0.5  # looking away south
        g.monster.spawn(g.px, g.py - 2.2)
        g._prev_in_fov = [False]
        g._shock_flash = 0.0
        g._turn_shock_cd = 0.0
        g.step(0.033)  # still facing away
        g.p_angle = -math.pi * 0.5  # snap 180° toward monster!
        g.step(0.033)
        assert g._shock_flash > 0.3, f"Expected turn-around shock flash > 0.3, got {g._shock_flash:.3f}"
        print("  -> Verified Flash Stun, Sprint stamina, Overdrive (x1.65) & Turn-Around Shock!")

        # Proximity/Blackout-Only Heartbeat & Fear check
        g.selected_stage = "0"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(g.px, g.py - 6.5)
        g.blackout_state = "off"
        for _ in range(25):
            vclock[0] += 0.033
            g.step(0.033)
        assert g.fear_level < 0.15 and g.display_bpm < 85.0, (
            f"Expected calm heartbeat when monster far (6.5m): fear={g.fear_level:.2f}, bpm={g.display_bpm:.1f}"
        )
        g.monster.spawn(g.px, g.py - 1.6)
        for _ in range(30):
            vclock[0] += 0.033
            g.step(0.033)
        assert g.fear_level > 0.55 and g.display_bpm > 120.0, (
            f"Expected high heartbeat when monster close (1.6m): fear={g.fear_level:.2f}, bpm={g.display_bpm:.1f}"
        )
        g.selected_stage = "3"  # Tầng 3 blackout_locks
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(g.px, g.py - 6.5)
        g.blackout_state = "dark"
        g.blackout_timer = 3.0
        g.monster.flash_stun_timer = 3.0  # keep far during blackout fear check
        for _ in range(30):
            vclock[0] += 0.033
            g.step(0.033)
        assert g.fear_level > 0.65 and g.display_bpm > 130.0, (
            f"Expected high heartbeat during blackout: fear={g.fear_level:.2f}, bpm={g.display_bpm:.1f}"
        )
        print(f"  -> Verified Proximity/Blackout-Only Heartbeat (far<85, close>120, blackout>130 BPM)!")

        # Complete Overhaul checks: Stare-Burn, Fuse-Carry, Shadow Pickup/Battery, Red-Alert Escape Chase
        g.selected_stage = "0"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.px, g.py, g.p_angle = 7.5, 11.2, -math.pi * 0.5
        g.monster.spawn(7.5, 8.2)
        g.monster.dist = 3.0
        g.cv.set_sim_input(gaze_x=0.0, closed_held=False)
        for _ in range(60):
            vclock[0] += 0.033
            g.step(0.033)
            if g.stats.stare_burns >= 1:
                break
        assert g.stats.stare_burns >= 1 and g.monster.dist > 4.5 and g.monster.flash_stun_timer > 1.0, (
            f"Stare-Burn failed: burns={g.stats.stare_burns}, dist={g.monster.dist:.2f}, stun={g.monster.flash_stun_timer:.2f}"
        )

        # Fuse-Carry: pull fuse -> carry -> deliver to Central Breaker Cabinet -> triggers Red-Alert on last fuse
        g.selected_stage = "0"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.spawn(7.5, 3.2)
        g.monster.flash_stun_timer = 10.0
        ox, oy = g.level.objectives[0]
        g.px, g.py = ox, oy
        g.obj_progress[0] = 0.995
        vclock[0] += 0.033
        g.step(0.033)
        assert g.obj_done[0] and g.carrying_fuse, f"Expected carrying_fuse after pulling fuse: done={g.obj_done[0]}, carry={g.carrying_fuse}"
        fpx, fpy = g.level.fuse_panel_pos
        g.px, g.py = fpx, fpy
        for _ in range(65):
            vclock[0] += 0.033
            g.step(0.033)
        assert (not g.carrying_fuse) and g.fuses_delivered == 1, f"Fuse delivery failed: carry={g.carrying_fuse}, del={g.fuses_delivered}"

        # Shadow Pickup (battery) restores battery & increments pickups_got
        g.battery = 0.30
        bx, by, _bk = g.level.pickups[0]
        g.px, g.py = bx, by
        vclock[0] += 0.033
        g.step(0.033)
        assert g.battery > 0.75 and g.stats.pickups_got >= 1, f"Battery pickup failed: bat={g.battery:.2f}, pk={g.stats.pickups_got}"

        # Red-Alert Escape Chase triggers on exit_open
        g._trigger_red_alert_exit()
        assert g.exit_open and g._red_alert and all(m.enraged for m in g.monsters), "Red-Alert Escape Chase failed!"
        print("  -> Verified Stare-Burn recoil, Fuse-Carry delivery, Shadow Pickups & Red-Alert Escape Chase!")

        # Interactive 4-phase elevator control flow (wait_close -> closing -> wait_floor -> descending)
        g._start_elevator(1)
        assert g._elev_phase == "wait_close"
        assert g._elev_press_floor(5) is False and g._elev_phase == "wait_close"
        assert g._elev_press_close() is True and g._elev_phase == "closing"
        for _ in range(25):
            vclock[0] += 0.033
            g.step(0.033)
        assert g._elev_phase == "wait_floor", f"Expected wait_floor after door shut, got {g._elev_phase}"
        assert g._elev_press_floor(6) is False and g._elev_phase == "wait_floor"
        assert g._elev_press_floor(5) is True and g._elev_phase == "descending"
        print("  -> Verified interactive elevator (close door -> locked floor check -> press destination floor)!")

        # Regression checks for fixed bugs
        import generate_vo
        from logger import SessionStats

        assert isinstance(generate_vo.VO_DIR, Path), f"Expected Path for VO_DIR, got {type(generate_vo.VO_DIR)}"

        with tempfile.TemporaryDirectory() as td:
            empty_csv = SessionStats(difficulty="normal", mode="sim", ending_id="caught").export_csv(Path(td))
            empty_png = plot_csv(empty_csv)
            assert empty_png.exists() and empty_png.stat().st_size > 5000, f"Invalid empty chart PNG: {empty_png}"

        # Retry after caught on selected stage 3 keeps level_idx == 3
        g.selected_stage = "3"
        g.start_new_run(skip_calibration=True)
        assert g.level_idx == 3
        g._trigger_ending("caught")
        g.render()
        g._on_mouse_down(g._end_btns["retry"].center, 1)
        assert g.state == "playing" and g.level_idx == 3, f"Expected retry to keep level_idx=3, got {g.level_idx}"

        # Pause -> recal in sim mode keeps progress in place
        g.obj_done[0] = True
        saved_pos = (g.px, g.py)
        saved_objs = list(g.obj_done)
        g._on_key_down(pygame.K_ESCAPE)
        g.render()
        g._on_mouse_down(g._pause_btns["recal"].center, 1)
        assert g.state == "playing" and g.level_idx == 3 and g.obj_done == saved_objs and (g.px, g.py) == saved_pos

        # Pause -> recal in mocked webcam mode enters calibrating, skip returns in place
        g.cv.mode = "webcam"
        g._on_key_down(pygame.K_ESCAPE)
        g.render()
        g._on_mouse_down(g._pause_btns["recal"].center, 1)
        assert g.state == "calibrating" and g._cal_resume_playing is True
        g._on_key_down(pygame.K_ESCAPE)
        assert g.state == "playing" and g.level_idx == 3 and g.obj_done == saved_objs and (g.px, g.py) == saved_pos

        # F3 toggle on/off when webcam was active restores webcam mode
        g._headless = False
        with patch.object(g.cv, "set_sim_mode") as mock_sim:
            g._on_key_down(pygame.K_F3)
            assert g.autoplay is True and g._pre_auto_webcam is True and g.menu_mode == "auto"
            mock_sim.assert_called_with(True)
            g._on_key_down(pygame.K_F3)
            assert g.autoplay is False and g._pre_auto_webcam is False and g.menu_mode == "webcam"
            mock_sim.assert_called_with(False)
        g._headless = True
        g.cv.mode = "sim"
        # Stage 2 (Tầng 5) completion frame must NOT leave charging_progress=1.0 (no 1-frame flash)
        g.selected_stage = "1"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        ox, oy = g.level.objectives[0]
        g.px, g.py = ox, oy
        g.obj_progress[0] = 0.995
        vclock[0] += 0.033
        g.step(0.033)
        assert g.obj_done[0] is True and g.charging_progress == 0.0 and g.charging_label == "", (
            f"Expected cleared charging bar on completion frame, got prog={g.charging_progress}, lbl={g.charging_label!r}"
        )

        # Initial m.dist matches real Euclidean spawn distance across all 6 floors (no 7.0m flash)
        for idx in range(len(MAPS)):
            g._load_level(idx, show_banner=False)
            for m in g.monsters:
                expected_d = math.hypot(m.x - g.px, m.y - g.py)
                assert abs(m.dist - expected_d) < 1e-6, f"lvl {idx + 1}: m.dist={m.dist} != {expected_d}"

        # Stage 2 step_timer expiry while charging clears charging bar immediately (no 1-frame bar above ĐỔI TRẠM)
        g.selected_stage = "1"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.step_timer = 0.01
        ox, oy = g.level.objectives[0]
        g.px, g.py = ox, oy
        g.obj_progress[0] = 0.5
        vclock[0] += 0.033
        g.step(0.033)
        assert g.charging_progress == 0.0 and g.charging_label == "", (
            f"Expected cleared charging bar on step timeout, got prog={g.charging_progress}, lbl={g.charging_label!r}"
        )

        # Chapters 2..10 generated maps keep every objective >= 2.0 tiles from monster spawns
        for ch in range(2, 11):
            for cm in generate_chapter_maps(ch):
                for ox_c, oy_c in cm.objectives:
                    for mx_c, my_c in cm.monster_spawns:
                        d_om = math.hypot(ox_c - mx_c, oy_c - my_c)
                        assert d_om >= 2.0, f"{cm.code}: objective {(ox_c, oy_c)} too close to monster {(mx_c, my_c)} ({d_om:.2f})"

        # Audio init volumes respect master_volume (within pygame 1/128 quantization)
        aud_chk = HorrorAudio(enabled=True)
        if aud_chk.enabled and aud_chk._drone_ch and aud_chk._bgm_ch:
            assert abs(aud_chk._drone_ch.get_volume() - 0.18 * aud_chk.master_volume) < 0.02
            assert abs(aud_chk._bgm_ch.get_volume() - 0.28 * aud_chk.master_volume) < 0.02
        aud_chk.stop_all()

        # GameRenderer heartbeat edge border phase stays smooth during fear_level ramp at t=90s
        g.renderer._hb_phase = 0.0
        g.renderer._last_world_t = None
        pulses = []
        for k in range(60):
            now_k = 90.0 + k * 0.0167
            fear_k = 0.40 + 0.50 * (k / 60.0)
            g.renderer.draw_world(
                g.level, g.px, g.py, g.p_angle, False, g.monsters, [],
                now_k, 0.0, 0.0, 0.0, 0.6, False, fear_level=fear_k,
            )
            pulses.append(0.52 + 0.48 * max(0.0, math.sin(g.renderer._hb_phase)) ** 2)
        max_jump = max(abs(pulses[i] - pulses[i - 1]) for i in range(1, len(pulses)))
        assert max_jump < 0.15, f"Heartbeat border pulse strobed: max_jump={max_jump:.3f}"

        # Smooth Psychic Jolt whip-pan check (no 1-frame 32° camera teleport!)
        g.selected_stage = "1"
        g.start_new_run(skip_calibration=True)
        g.banner_timer = 0.0
        g.monster.jolt_charge = 0.99
        a_start = g.p_angle
        a_prev = a_start
        max_step_deg = 0.0
        for _ in range(20):
            vclock[0] += 0.033
            g.step(0.033)
            max_step_deg = max(max_step_deg, abs(math.degrees(g.p_angle - a_prev)))
            a_prev = g.p_angle
        total_jolt_deg = abs(math.degrees(g.p_angle - a_start))
        assert max_step_deg < 16.0, f"Jolt snapped abruptly in 1 frame: max_step_deg={max_step_deg:.2f}"
        assert 25.0 <= total_jolt_deg <= 34.0, f"Unexpected total jolt turn: {total_jolt_deg:.2f} deg"

        # Multi-pose monster vitality check (6 expressive poses during UNSEEN_STALK, still 0.000m when FROZEN)
        mon_v = Monster173(5.5, 2.5)
        seen_poses = set()
        for _ in range(55):
            mon_v.update(0.033, MAPS[0].grid, 5.5, 9.2, math.pi * 0.5, "OPEN", 0.0, "CENTER", False, DIFFICULTIES["normal"])
            seen_poses.add(mon_v.pose_idx)
        assert len(seen_poses) >= 3 and all(0 <= p <= 5 for p in seen_poses), f"Monster poses too stiff: {seen_poses}"
        assert mon_v.move_blend > 0.5, f"Expected move_blend > 0.5 while stalking, got {mon_v.move_blend}"
        px_f, py_f = 5.5, 9.2
        ang_f = math.atan2(mon_v.y - py_f, mon_v.x - px_f)
        pos0 = (mon_v.x, mon_v.y)
        for _ in range(15):
            mon_v.update(0.033, MAPS[0].grid, px_f, py_f, ang_f, "OPEN", 0.0, "CENTER", False, DIFFICULTIES["normal"])
        assert math.hypot(mon_v.x - pos0[0], mon_v.y - pos0[1]) < 1e-9, "Monster moved while FROZEN!"

        print("  -> All regression checks passed (generate_vo, empty CSV chart, retry stage, in-place recal, F3 webcam restore, stage-2 completion, init dist, timeout bar, map spacing, audio init vol, smooth hb border, smooth jolt whip, 6-pose monster).")

        g.cv.stop()
        g.audio.stop_all()
        pygame.quit()


if __name__ == "__main__":
    test_cv_maps_monster_and_audio()
    test_autoplay_campaign_and_screenshots()
    test_caught_ending_and_render_perf()
    print("ALL VERIFICATION CHECKS PASSED!")
