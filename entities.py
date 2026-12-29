"""SCP-173 style 3D monster AI obeying the exact prompt law:

FREEZE (0.0 m/s) ONLY when:
  - eyes are OPEN
  - player is NOT looking away from screen (gaze_zone != 'AWAY')
  - monster is inside player's 3D FOV
  - NO wall blocks line of sight
  - player's eye gaze_x aligns with monster's screen position

Otherwise (BLINK, CLOSED, FACE_LOST, AWAY, wrong gaze side, back turned, or behind wall):
  - Monster immediately hunts the player along BFS / intercepting flank paths with
    blind-side awareness, multi-monster pincer separation, and wall-clearance steering!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from config import DifficultyConfig, FOV
from maps import bfs_path, has_line_of_sight, is_wall

_STALK_POSES = (1, 0, 2, 3)


@dataclass
class MonsterEvents:
    play_scrape: bool = False
    play_snap: bool = False
    pan: float = 0.0
    shake: float = 0.0
    jolt_angle: float = 0.0


class Monster173:
    def __init__(self, x: float = 5.5, y: float = 2.5, variant: int = 0) -> None:
        self.x: float = x
        self.y: float = y
        self.variant: int = variant
        self.state: str = "FROZEN"     # FROZEN | UNSEEN_STALK | BLINK_LUNGE | CAUGHT
        self.is_seen: bool = True
        self.los_clear: bool = True
        self.in_fov: bool = True
        self.dist: float = 7.0
        self.screen_u: float = 0.5     # 0=left edge, 0.5=center, 1=right edge
        self.pose_idx: int = 0
        self.jolt_charge: float = 0.0
        self.anim_phase: float = 0.0
        self.move_blend: float = 0.0
        self.lunge_flash: float = 0.0
        self.jolt_flash: float = 0.0
        self.flash_stun_timer: float = 0.0
        # Stare-Burn, Red-Alert, Radio Lure & Blink-Shift footprint state
        self.stare_burn: float = 0.0
        self.burn_cd: float = 0.0
        self.enraged: bool = False
        self.lure_target: Optional[Tuple[float, float]] = None
        self.lure_timer: float = 0.0
        self.trail_pts: List[Tuple[float, float]] = []
        self._trail_accum: float = 0.0
        # Continuous 60 FPS articulated skeletal joints ("The Hollow Stalker")
        self.stride_phase: float = 0.0
        self.hunch: float = 0.14
        self.reach: float = 0.18
        self.head_tilt: float = -0.10
        self.jaw_open: float = 0.16
        self.twitch_val: float = 0.0
        self._twitch_cd: float = 0.6
        self._twitch_target_tilt: float = -0.10
        self._stalk_cycle_idx: int = 0
        self._jolt_dir: float = 1.0 if variant == 0 else -1.0
        self._flank_sign: float = 1.0 if variant == 0 else -1.0
        self._was_blind: bool = False
        self._step_accum: float = 0.0
        self._blink_burst_cd: float = 0.0

    def spawn(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.state = "FROZEN"
        self.is_seen = True
        self.pose_idx = 0
        self.jolt_charge = 0.0
        self.anim_phase = 0.0
        self.move_blend = 0.0
        self.lunge_flash = 0.0
        self.jolt_flash = 0.0
        self.flash_stun_timer = 0.0
        self.stare_burn = 0.0
        self.burn_cd = 0.0
        self.enraged = False
        self.lure_target = None
        self.lure_timer = 0.0
        self.trail_pts = []
        self._trail_accum = 0.0
        self.stride_phase = 0.0
        self.hunch = 0.14
        self.reach = 0.18
        self.head_tilt = -0.10
        self.jaw_open = 0.16
        self.twitch_val = 0.0
        self._twitch_cd = 0.6
        self._twitch_target_tilt = -0.10
        self._stalk_cycle_idx = 0
        self._was_blind = False
        self._step_accum = 0.0
        self._blink_burst_cd = 0.0

    def evaluate_visibility(
        self,
        grid: List[List[int]],
        px: float,
        py: float,
        p_angle: float,
        eye_state: str,
        gaze_x: float,
        gaze_zone: str,
        exit_open: bool,
        diff: DifficultyConfig,
        gaze_tol_mult: float = 1.0,
        blackout: bool = False,
    ) -> Tuple[bool, float, float, bool, bool]:
        dx = self.x - px
        dy = self.y - py
        self.dist = math.hypot(dx, dy)
        ang_to_m = math.atan2(dy, dx)
        rel = (ang_to_m - p_angle + math.pi) % math.tau - math.pi
        self.in_fov = abs(rel) <= FOV * 0.58
        self.screen_u = 0.5 + (rel / FOV)
        self.los_clear = has_line_of_sight(grid, px, py, self.x, self.y, exit_open=exit_open)

        if blackout:
            self.is_seen = False
            return False, self.dist, rel, self.in_fov, self.los_clear

        target_gx = (self.screen_u - 0.5) * 2.0
        eye_looking = (
            eye_state in ("OPEN", "WINK")
            and gaze_zone != "AWAY"
            and abs(gaze_x - target_gx) <= diff.gaze_tol * gaze_tol_mult
        )
        self.is_seen = self.in_fov and self.los_clear and eye_looking
        return self.is_seen, self.dist, rel, self.in_fov, self.los_clear

    @staticmethod
    def _can_stand(
        grid: List[List[int]],
        x: float,
        y: float,
        exit_open: bool,
        rad: float = 0.32,
    ) -> bool:
        return not (
            is_wall(grid, x, y, exit_open=exit_open)
            or is_wall(grid, x + rad, y, exit_open=exit_open)
            or is_wall(grid, x - rad, y, exit_open=exit_open)
            or is_wall(grid, x, y + rad, exit_open=exit_open)
            or is_wall(grid, x, y - rad, exit_open=exit_open)
        )

    def _move_along_bfs(
        self,
        grid: List[List[int]],
        px: float,
        py: float,
        step_dist: float,
        exit_open: bool,
        target_pos: Optional[Tuple[float, float]] = None,
    ) -> float:
        if self.los_clear:
            tx, ty = target_pos if target_pos is not None else (px, py)
        else:
            m_cell = (int(math.floor(self.x)), int(math.floor(self.y)))
            p_cell = (int(math.floor(px)), int(math.floor(py)))
            path = bfs_path(grid, m_cell, p_cell, exit_open=exit_open)
            if path:
                tx, ty = path[0][0] + 0.5, path[0][1] + 0.5
            else:
                tx, ty = target_pos if target_pos is not None else (px, py)

        vx, vy = tx - self.x, ty - self.y
        vd = math.hypot(vx, vy)
        if vd < 1e-4:
            return 0.0
        move = min(step_dist, max(0.0, self.dist - 0.45))
        nx = self.x + (vx / vd) * move
        ny = self.y + (vy / vd) * move
        moved = 0.0
        if self._can_stand(grid, nx, self.y, exit_open):
            moved += abs(nx - self.x)
            self.x = nx
        elif not is_wall(grid, nx, self.y, exit_open=exit_open):
            # Fallback when already pressed tight against a wall so monster never jams
            cur_clear = self._can_stand(grid, self.x, self.y, exit_open)
            if not cur_clear:
                moved += abs(nx - self.x)
                self.x = nx
        if self._can_stand(grid, self.x, ny, exit_open):
            moved += abs(ny - self.y)
            self.y = ny
        elif not is_wall(grid, self.x, ny, exit_open=exit_open):
            cur_clear = self._can_stand(grid, self.x, self.y, exit_open)
            if not cur_clear:
                moved += abs(ny - self.y)
                self.y = ny
        return moved

    def _compute_smart_target(
        self,
        grid: List[List[int]],
        px: float,
        py: float,
        rel: float,
        pvx: float,
        pvy: float,
        others: Optional[List[Tuple[float, float]]],
        blind_lunge: bool,
    ) -> Tuple[float, float]:
        gh = len(grid)
        gw = len(grid[0])
        if blind_lunge or self.dist <= 2.1:
            if self.dist > 1.5:
                tx = px + pvx * 0.15
                ty = py + pvy * 0.15
            else:
                tx, ty = px, py
            if others:
                for ox, oy in others:
                    sdx, sdy = self.x - ox, self.y - oy
                    sd = math.hypot(sdx, sdy)
                    if sd < 1.35:
                        sep_w = (1.35 - sd) * 0.85
                        inv_s = 1.0 / max(0.05, sd)
                        tx += sdx * inv_s * sep_w
                        ty += sdy * inv_s * sep_w
        else:
            # 1. Intercept player movement vector
            lead_t = min(0.55, self.dist * 0.12)
            tx = px + pvx * lead_t
            ty = py + pvy * lead_t

            dx_pm = self.x - px
            dy_pm = self.y - py
            d_pm = max(1e-4, math.hypot(dx_pm, dy_pm))
            perp_x = -dy_pm / d_pm
            perp_y = dx_pm / d_pm

            # 2. Multi-monster pincer & anti-overlap separation, or single-monster blind-side flank
            if others:
                ox_avg = sum(ox for ox, _ in others) / len(others)
                oy_avg = sum(oy for _, oy in others) / len(others)
                side_dot = (self.x - ox_avg) * perp_x + (self.y - oy_avg) * perp_y
                flank_dir = 1.0 if side_dot > 0.05 else (-1.0 if side_dot < -0.05 else self._flank_sign)
                flank_amt = min(1.4, (self.dist - 2.0) * 0.35) * flank_dir
                tx += perp_x * flank_amt
                ty += perp_y * flank_amt
                for ox, oy in others:
                    sdx, sdy = self.x - ox, self.y - oy
                    sd = math.hypot(sdx, sdy)
                    if sd < 2.2:
                        sep_w = (2.2 - sd) * 1.35
                        inv_s = 1.0 / max(0.05, sd)
                        tx += sdx * inv_s * sep_w
                        ty += sdy * inv_s * sep_w
            elif self.in_fov:
                side_sign = 1.0 if rel >= 0.0 else -1.0
                flank_amt = min(0.85, (self.dist - 2.0) * 0.22) * side_sign
                tx += perp_x * flank_amt
                ty += perp_y * flank_amt

        tx = max(1.35, min(gw - 1.35, tx))
        ty = max(1.35, min(gh - 1.35, ty))
        return tx, ty

    def apply_stare_burn_recoil(
        self,
        grid: List[List[int]],
        px: float,
        py: float,
        exit_open: bool,
        push_dist: float = 2.6,
        stun_sec: float = 2.2,
    ) -> float:
        """Banish monster backward along clear sightline away from player without clipping walls."""
        dx, dy = self.x - px, self.y - py
        d = max(1e-4, math.hypot(dx, dy))
        ux, uy = dx / d, dy / d
        pushed = 0.0
        step = 0.20
        n_steps = max(1, int(round(push_dist / step)))
        for _ in range(n_steps):
            nx, ny = self.x + ux * step, self.y + uy * step
            if self._can_stand(grid, nx, ny, exit_open):
                self.x, self.y = nx, ny
                pushed += step
            else:
                break
        self.stare_burn = 0.0
        self.jolt_charge = 0.0
        self.lunge_flash = 0.0
        self.flash_stun_timer = stun_sec
        self.burn_cd = 6.5
        self.dist = math.hypot(self.x - px, self.y - py)
        return pushed

    def update(
        self,
        dt: float,
        grid: List[List[int]],
        px: float,
        py: float,
        p_angle: float,
        eye_state: str,
        gaze_x: float,
        gaze_zone: str,
        exit_open: bool,
        diff: DifficultyConfig,
        speed_mult: float = 1.0,
        gaze_tol_mult: float = 1.0,
        jolt_period: float = 0.0,
        blackout: bool = False,
        pvx: float = 0.0,
        pvy: float = 0.0,
        others: Optional[List[Tuple[float, float]]] = None,
    ) -> MonsterEvents:
        ev = MonsterEvents()
        self._blink_burst_cd = max(0.0, self._blink_burst_cd - dt)
        self.lunge_flash = max(0.0, self.lunge_flash - dt * 2.4)
        self.jolt_flash = max(0.0, self.jolt_flash - dt * 2.5)
        self.flash_stun_timer = max(0.0, self.flash_stun_timer - dt)
        self.burn_cd = max(0.0, self.burn_cd - dt)
        if self.lure_timer > 0.0:
            self.lure_timer = max(0.0, self.lure_timer - dt)
            if self.lure_timer <= 0.0 or (
                self.lure_target is not None and math.hypot(self.x - self.lure_target[0], self.y - self.lure_target[1]) < 1.2
            ):
                self.lure_target = None
        is_seen, dist, rel, _in_fov, _los = self.evaluate_visibility(
            grid, px, py, p_angle, eye_state, gaze_x, gaze_zone, exit_open, diff,
            gaze_tol_mult=gaze_tol_mult, blackout=blackout,
        )
        ev.pan = max(-0.9, min(0.9, math.sin(rel)))

        if self.flash_stun_timer > 0.0:
            # Camera flash blinds & freezes monster solid even in blackout/blink!
            self.state = "FROZEN"
            self.is_seen = True
            self._was_blind = False
            self.jolt_charge = 0.0
            self.move_blend = max(0.0, self.move_blend - dt * 8.0)
            return ev

        if is_seen:
            # STRICT RULE: absolute freeze (0.0 m/s) while player watches it!
            # Mid-stride joints (stride_phase, hunch, reach) stay FROZEN like a cursed statue.
            self.state = "FROZEN"
            self._was_blind = False
            self.move_blend = max(0.0, self.move_blend - dt * 6.5)
            self.twitch_val *= max(0.0, 1.0 - dt * 12.0)
            if jolt_period > 0.0:
                self.jolt_charge += dt / jolt_period
                if self.jolt_charge >= 1.0:
                    self.jolt_charge = 0.0
                    self.jolt_flash = 1.0
                    self.lunge_flash = 1.0
                    self.pose_idx = 4
                    self.head_tilt = self._jolt_dir * 0.72
                    self.jaw_open = 0.96
                    ev.jolt_angle = self._jolt_dir * math.radians(32.0)
                    self._jolt_dir *= -1.0
                    ev.shake = 0.42
                    ev.play_snap = True
                elif self.jolt_charge >= 0.55:
                    jr = (self.jolt_charge - 0.55) / 0.45
                    self.head_tilt += (self._jolt_dir * (0.28 + 0.60 * jr) - self.head_tilt) * min(1.0, dt * 7.5)
                    self.jaw_open = max(self.jaw_open, 0.28 + 0.58 * jr)
                    self.twitch_val = math.sin(self.jolt_charge * 110.0) * (0.25 + 0.75 * jr)
                    if self.jolt_charge >= 0.80:
                        self.pose_idx = 5
            return ev

        self.jolt_charge = max(0.0, self.jolt_charge - dt * 0.6)
        self.move_blend = min(1.0, self.move_blend + dt * 7.5)
        eff_sm = speed_mult * (1.22 if self.enraged else 1.0)
        lure_active = self.lure_target is not None and self.dist > 3.2
        if blackout:
            self.state = "BLINK_LUNGE"
            step = diff.stalk_speed * eff_sm * 1.15 * dt
            target = self.lure_target if lure_active else self._compute_smart_target(grid, px, py, rel, pvx, pvy, others, blind_lunge=True)
            moved = self._move_along_bfs(grid, px, py, step, exit_open, target_pos=target)
            self._was_blind = True
        else:
            blind = eye_state in ("BLINK", "CLOSED", "FACE_LOST") or gaze_zone == "AWAY"
            if blind:
                self.state = "BLINK_LUNGE"
                step = diff.blink_speed * eff_sm * dt
                if not self._was_blind and self._blink_burst_cd <= 0.0:
                    step += diff.blink_burst * min(1.35, eff_sm)
                    self._blink_burst_cd = 0.35
                    self.lunge_flash = 1.0
                    self.pose_idx = 4
                    ev.play_snap = True
                    ev.play_scrape = True
                    ev.shake = 0.38 if dist < 6.0 else 0.18
                target = self.lure_target if lure_active else self._compute_smart_target(grid, px, py, rel, pvx, pvy, others, blind_lunge=True)
                moved = self._move_along_bfs(grid, px, py, step, exit_open, target_pos=target)
                self._was_blind = True
            else:
                self.state = "UNSEEN_STALK"
                step = diff.stalk_speed * eff_sm * dt
                target = self.lure_target if lure_active else self._compute_smart_target(grid, px, py, rel, pvx, pvy, others, blind_lunge=False)
                moved = self._move_along_bfs(grid, px, py, step, exit_open, target_pos=target)
                self._was_blind = False

        self._trail_accum += moved
        if self._trail_accum >= 0.75:
            self._trail_accum = 0.0
            self.trail_pts.append((self.x, self.y))
            if len(self.trail_pts) > 8:
                self.trail_pts.pop(0)

        self.anim_phase = (self.anim_phase + moved * 5.8 + dt * 2.2) % math.tau
        # Continuous 60 FPS articulated skeletal motion synchronized purely to ground travel
        self.stride_phase = (self.stride_phase + moved * 5.2) % math.tau
        is_lunge = (self.state == "BLINK_LUNGE")
        target_hunch = 0.72 if is_lunge else (0.50 if self.dist < 3.6 else 0.24)
        dist_reach = max(0.0, min(1.0, (4.55 - self.dist) / 2.20))
        target_reach = 0.96 if (is_lunge or self.dist < 2.35) else (0.16 + 0.62 * dist_reach)
        target_jaw = 0.96 if (is_lunge or self.dist < 2.4) else (0.28 + 0.35 * max(0.0, 1.0 - self.dist / 6.0))
        self.hunch += (target_hunch - self.hunch) * min(1.0, dt * 6.5)
        self.reach += (target_reach - self.reach) * min(1.0, dt * 7.0)
        self.jaw_open += (target_jaw - self.jaw_open) * min(1.0, dt * 8.0)
        # Smooth continuous predatory head sway (twitch reserved for Psychic Jolt charge)
        target_tilt = math.sin(self.stride_phase * 0.5) * (0.30 if is_lunge else 0.22)
        self.head_tilt += (target_tilt - self.head_tilt) * min(1.0, dt * 6.0)
        self.twitch_val *= max(0.0, 1.0 - dt * 10.0)
        self._step_accum += moved
        if self._step_accum >= 0.48:
            self._step_accum = 0.0
            if math.hypot(self.x - px, self.y - py) < 2.2:
                self.pose_idx = 4
            else:
                self._stalk_cycle_idx = (self._stalk_cycle_idx + 1) % len(_STALK_POSES)
                self.pose_idx = _STALK_POSES[self._stalk_cycle_idx]
            ev.play_scrape = True
        elif math.hypot(self.x - px, self.y - py) < 2.2:
            self.pose_idx = 4

        self.dist = math.hypot(self.x - px, self.y - py)
        if self.dist <= diff.kill_dist:
            self.state = "CAUGHT"
            ev.shake = 1.0
        return ev
