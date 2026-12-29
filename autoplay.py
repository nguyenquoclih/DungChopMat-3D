"""Smart Open-Chamber Auto-Player for Đừng Chớp Mắt (solves all escalating floors & N monsters).

Strategy:
  - Uses minimal covering arc across ALL active SCP-173 monsters (1, 2, 3, ...), respecting the
    actual difficulty/floor gaze tolerance (`gaze_tol`) and `FOV`.
  - Uses instant eye-tracking gaze lock (`gaze_x`) to freeze monsters immediately after camera jolts
    or when keeping multiple monsters in view while locking the nearest threat.
  - Uses a 16-direction open-room safe-steering evaluator (`_best_evade_dir`) so blackout evasion,
    retina retreats, herding, and close-monster dodging never pin the player into corners.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

from config import FOV
from entities import Monster173
from maps import LevelMap, bfs_path, has_line_of_sight, is_wall


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % math.tau - math.pi


def _minimal_covering_arc(angles: List[float]) -> Tuple[float, float]:
    """Return (arc_mid, arc_span) of the smallest circular arc covering all angles."""
    n = len(angles)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return _wrap_angle(angles[0]), 0.0
    s = sorted(_wrap_angle(a) for a in angles)
    max_gap = -1.0
    gap_idx = 0
    for i in range(n):
        nxt = s[i + 1] if i + 1 < n else s[0] + math.tau
        gap = nxt - s[i]
        if gap > max_gap:
            max_gap = gap
            gap_idx = i
    arc_span = max(0.0, math.tau - max_gap)
    arc_start = s[(gap_idx + 1) % n]
    arc_mid = _wrap_angle(arc_start + arc_span * 0.5)
    return arc_mid, arc_span


def _best_cluster_with_nearest(angles: List[float], nearest_idx: int, max_span: float) -> Tuple[float, int]:
    """Find largest subset containing `nearest_idx` whose covering arc <= `max_span`."""
    n = len(angles)
    if n <= 1:
        return _wrap_angle(angles[0]), 1
    best_count = 1
    best_mid = _wrap_angle(angles[nearest_idx])
    best_span = 0.0

    order = sorted(range(n), key=lambda i: _wrap_angle(angles[i] - angles[nearest_idx]))
    for start in range(n):
        for length in range(n, 0, -1):
            if length < best_count:
                break
            idxs = [order[(start + k) % n] for k in range(length)]
            if nearest_idx not in idxs:
                continue
            mid, span = _minimal_covering_arc([angles[i] for i in idxs])
            if span <= max_span and (length > best_count or (length == best_count and span < best_span)):
                best_count = length
                best_mid = mid
                best_span = span
                break
    return best_mid, best_count


def _is_blocked(grid: List[List[int]], x: float, y: float, exit_open: bool, rad: float = 0.30) -> bool:
    return (
        is_wall(grid, x, y, exit_open=exit_open)
        or is_wall(grid, x + rad, y, exit_open=exit_open)
        or is_wall(grid, x - rad, y, exit_open=exit_open)
        or is_wall(grid, x, y + rad, exit_open=exit_open)
        or is_wall(grid, x, y - rad, exit_open=exit_open)
    )


def _has_clear_corridor(
    grid: List[List[int]],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    exit_open: bool = False,
    rad: float = 0.28,
) -> bool:
    """Check if a player capsule of radius `rad` can travel straight from (x1,y1) to (x2,y2)."""
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return True
    steps = max(2, int(math.ceil(dist / 0.22)))
    for i in range(1, steps + 1):
        t = i / steps
        if _is_blocked(grid, x1 + dx * t, y1 + dy * t, exit_open=exit_open, rad=rad):
            return False
    return True


def _safe_bfs_path(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    monsters: List[Monster173],
    exit_open: bool = False,
    avoid_r: float = 2.55,
) -> List[Tuple[int, int]]:
    """Monster-aware Dijkstra grid path preferring wider lanes away from monsters and pillars."""
    if start == goal:
        return []
    gh = len(grid)
    gw = len(grid[0])
    pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
    dist_map: Dict[Tuple[int, int], float] = {start: 0.0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    found = False

    while pq:
        cur_cost, (cx, cy) = heapq.heappop(pq)
        if cur_cost > dist_map.get((cx, cy), 1e18):
            continue
        if (cx, cy) == goal:
            found = True
            break
        for dx_i, dy_i in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx_i, cy + dy_i
            if not (0 <= nx < gw and 0 <= ny < gh):
                continue
            if is_wall(grid, nx + 0.5, ny + 0.5, exit_open=exit_open):
                continue
            step_cost = 1.0
            if (nx, ny) != goal:
                wx, wy = nx + 0.5, ny + 0.5
                for m in monsters:
                    d = math.hypot(wx - m.x, wy - m.y)
                    if d < avoid_r:
                        step_cost += ((avoid_r - d) * 4.5) ** 2
                # Slight preference for open center lanes over rubbing interior walls/pillars
                for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ux, uy = nx + ax, ny + ay
                    if 0 < ux < gw - 1 and 0 < uy < gh - 1 and is_wall(grid, ux + 0.5, uy + 0.5, exit_open=exit_open):
                        step_cost += 0.25
                        break
            new_cost = cur_cost + step_cost
            if new_cost < dist_map.get((nx, ny), 1e18):
                dist_map[(nx, ny)] = new_cost
                came_from[(nx, ny)] = (cx, cy)
                heapq.heappush(pq, (new_cost, (nx, ny)))

    if not found:
        return []
    path: List[Tuple[int, int]] = []
    cur = goal
    while cur != start:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return path


def _best_evade_dir(
    px: float,
    py: float,
    gw: int,
    gh: int,
    monsters: List[Monster173],
    last_dir: Tuple[float, float] = (0.0, 0.0),
    prefer_x: Optional[float] = None,
    prefer_y: Optional[float] = None,
    prefer_w: float = 0.0,
    herd_weight: float = 0.0,
    grid: Optional[List[List[int]]] = None,
    exit_open: bool = False,
) -> Tuple[float, float]:
    """Pick the best of 16 movement directions with ray-marched interior wall & monster checks."""
    best_score = -1e18
    best_ux, best_uy = 0.0, 0.0
    n_mon = max(1, len(monsters))
    for k in range(16):
        a = k * (math.tau / 16.0)
        ux, uy = math.cos(a), math.sin(a)
        # March step-by-step stopping before any perimeter or interior pillar wall
        mx, my = px, py
        sx, sy = px, py
        for step_i in range(1, 11):
            dist_s = step_i * 0.35
            nx = max(1.30, min(gw - 1.30, px + ux * dist_s))
            ny = max(1.30, min(gh - 1.30, py + uy * dist_s))
            if grid is not None and _is_blocked(grid, nx, ny, exit_open=exit_open, rad=0.30):
                break
            sx, sy = nx, ny
            if dist_s <= 0.95:
                mx, my = nx, ny

        mid_travel = math.hypot(mx - px, my - py)
        seg_x, seg_y = sx - px, sy - py
        seg_len2 = max(1e-4, seg_x * seg_x + seg_y * seg_y)

        wx = min(sx - 1.0, (gw - 1.0) - sx)
        wy = min(sy - 1.0, (gh - 1.0) - sy)
        travel = math.hypot(sx - px, sy - py)
        w_pen = (
            (((1.8 - wx) ** 2) * 2.0 if wx < 1.8 else 0.0)
            + (((1.8 - wy) ** 2) * 2.0 if wy < 1.8 else 0.0)
        )
        score = (min(wx, 2.8) + min(wy, 2.8)) * 0.65 + travel * 1.65 - w_pen
        if mid_travel < 0.62:
            score -= (0.62 - mid_travel) * 16.0

        d_far = [math.hypot(sx - m.x, sy - m.y) for m in monsters]
        d_mid = [math.hypot(mx - m.x, my - m.y) for m in monsters]
        min_far = min(d_far)
        min_mid = min(d_mid)
        min_seg = 1e9
        for m in monsters:
            t_proj = max(0.18, min(1.0, ((m.x - px) * seg_x + (m.y - py) * seg_y) / seg_len2))
            cx = px + seg_x * t_proj
            cy = py + seg_y * t_proj
            min_seg = min(min_seg, math.hypot(cx - m.x, cy - m.y))
        score += min(min_far, 9.0) * 2.6 + (sum(min(d, 9.0) for d in d_far) / n_mon) * 0.55
        if min_seg < 1.65:
            score -= (1.65 - min_seg) * 9.5
        if min_mid < 1.35:
            score -= (1.35 - min_mid) * 8.0
        if min_far < 1.80:
            score -= (1.80 - min_far) * 4.0

        score += (ux * last_dir[0] + uy * last_dir[1]) * 1.15

        if herd_weight > 0.0 and len(monsters) >= 2:
            _, fut_span = _minimal_covering_arc([math.atan2(m.y - sy, m.x - sx) for m in monsters])
            score -= fut_span * herd_weight
        if prefer_w > 0.0 and prefer_x is not None and prefer_y is not None:
            score -= math.hypot(sx - prefer_x, sy - prefer_y) * prefer_w

        if score > best_score:
            best_score = score
            best_ux, best_uy = ux, uy
    return best_ux, best_uy


class AutoPlayer:
    def __init__(self) -> None:
        self.status: str = ""
        self._retina_retreat: bool = False
        self._lure_active: bool = False
        self._herding: bool = False
        self._emergency_evade: bool = False
        self._last_evade_dir: Tuple[float, float] = (0.0, 0.0)
        self._anchor_pos: Optional[Tuple[float, float]] = None
        self._stuck_timer: float = 0.0
        self._bfs_override_timer: float = 0.0

    def reset(self) -> None:
        self.status = "Khởi động"
        self._retina_retreat = False
        self._lure_active = False
        self._herding = False
        self._emergency_evade = False
        self._last_evade_dir = (0.0, 0.0)
        self._anchor_pos = None
        self._stuck_timer = 0.0
        self._bfs_override_timer = 0.0

    def decide(
        self,
        dt: float,
        level: LevelMap,
        px: float,
        py: float,
        p_angle: float,
        objectives_render: List[Tuple[float, float, str, float]],
        exit_open: bool,
        zone_pos: Optional[Tuple[float, float]],
        zone_active: bool,
        monsters: List[Monster173],
        blackout_warning: bool = False,
        gaze_tol: float = 0.62,
        speed_mult: float = 1.0,
        carrying_fuse: bool = False,
        fuse_panel_pos: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, float, float]:
        """Return (move_fwd, move_strafe, turn_rate, gaze_x)."""
        gh = len(level.grid)
        gw = len(level.grid[0])
        nearest_idx = min(range(len(monsters)), key=lambda i: monsters[i].dist)
        nearest = monsters[nearest_idx]

        # Inverse-distance weighted monster centroid
        w_sum = 0.0
        mcx = 0.0
        mcy = 0.0
        for m in monsters:
            w = 1.0 / max(0.5, m.dist)
            w_sum += w
            mcx += m.x * w
            mcy += m.y * w
        mcx /= max(1e-4, w_sum)
        mcy /= max(1e-4, w_sum)

        # Covering arc & eye-tracking bounds for N monsters
        m_angs = [math.atan2(m.y - py, m.x - px) for m in monsters]
        arc_mid, arc_span = _minimal_covering_arc(m_angs)
        max_freeze_span = min(FOV * 0.90, gaze_tol * FOV * 0.78)
        max_fov_span = FOV * 1.06

        # Pick mission target
        target_kind = "exit"
        raw_obj_x, raw_obj_y = level.exit_pos
        if exit_open:
            tx, ty = level.exit_pos
            raw_obj_x, raw_obj_y = tx, ty
            goal_lbl = "Chạy ra EXIT"
        elif carrying_fuse and fuse_panel_pos is not None:
            tx, ty = fuse_panel_pos
            raw_obj_x, raw_obj_y = tx, ty
            target_kind = "panel"
            goal_lbl = "Lắp cầu chì"
        elif zone_active and zone_pos is not None:
            zx, zy = zone_pos
            raw_obj_x, raw_obj_y = zx, zy
            ax, ay = zx - mcx, zy - mcy
            an = max(1e-4, math.hypot(ax, ay))
            cand_tx = max(1.5, min(gw - 1.5, zx + (ax / an) * 1.05))
            cand_ty = max(1.5, min(gh - 1.5, zy + (ay / an) * 1.05))
            if not _is_blocked(level.grid, cand_tx, cand_ty, exit_open=exit_open, rad=0.32):
                tx, ty = cand_tx, cand_ty
            else:
                tx, ty = raw_obj_x, raw_obj_y
            target_kind = "zone"
            goal_lbl = "Giữ Vùng Tải Mã"
        else:
            active_objs = [(x, y, st) for (x, y, st, _p) in objectives_render if st in ("active", "cyan", "retina", "reactor", "fuse", "phantom")]
            if active_objs:
                raw_obj_x, raw_obj_y, target_kind = min(active_objs, key=lambda o: math.hypot(o[0] - px, o[1] - py))
                if target_kind == "phantom":
                    target_kind = "retina"
                if target_kind == "retina":
                    ax, ay = raw_obj_x - mcx, raw_obj_y - mcy
                    an = max(1e-4, math.hypot(ax, ay))
                    cand_tx = max(1.35, min(gw - 1.35, raw_obj_x + (ax / an) * 1.35))
                    cand_ty = max(1.35, min(gh - 1.35, raw_obj_y + (ay / an) * 1.35))
                    if not _is_blocked(level.grid, cand_tx, cand_ty, exit_open=exit_open, rad=0.32):
                        tx, ty = cand_tx, cand_ty
                    else:
                        tx, ty = raw_obj_x, raw_obj_y
                else:
                    tx, ty = raw_obj_x, raw_obj_y
            else:
                tx, ty = level.exit_pos
                raw_obj_x, raw_obj_y = tx, ty
            goal_lbl = "Quét mắt" if target_kind == "retina" else "Làm nhiệm vụ"

        if not exit_open and target_kind != "retina":
            tx = max(1.4, min(gw - 1.4, tx))
            ty = max(1.4, min(gh - 1.4, ty))

        def _gaze_for_angle(target_ang: float) -> float:
            rel_t = _wrap_angle(target_ang - p_angle)
            return max(-0.95, min(0.95, (rel_t / FOV) * 2.0))

        # Retina Scanner alignment, hysteresis & anti-camping lure
        dist_raw_obj = math.hypot(raw_obj_x - px, raw_obj_y - py)
        scan_ang = math.atan2(raw_obj_y - py, raw_obj_x - px)
        all_in_scan_cone = all(abs(_wrap_angle(ma - scan_ang)) <= max_freeze_span * 0.5 for ma in m_angs)
        spot_scan_ang = math.atan2(raw_obj_y - ty, raw_obj_x - tx)
        spot_aligned = (
            (target_kind == "retina")
            and all(
                abs(_wrap_angle(math.atan2(m.y - ty, m.x - tx) - spot_scan_ang)) <= max_freeze_span * 0.5
                for m in monsters
            )
            and min(math.hypot(m.x - tx, m.y - ty) for m in monsters) > 2.1
        )
        min_mon_to_obj = min(math.hypot(m.x - raw_obj_x, m.y - raw_obj_y) for m in monsters)
        eff_speed = max(0.7, speed_mult)
        retreat_lo = 2.65 if len(monsters) == 1 else 3.25
        retreat_hi = retreat_lo + 1.65

        if exit_open or blackout_warning:
            self._retina_retreat = False
            self._lure_active = False
        else:
            # Lure monster away if it camps directly on top of ANY objective (or blocks a non-aligned retina console)
            camp_thr = 2.3 if (target_kind == "retina" and not spot_aligned) else (1.42 if target_kind != "retina" else 0.0)
            clear_thr = 3.6 if target_kind == "retina" else 2.5
            if self._lure_active:
                if (target_kind == "retina" and spot_aligned) or (min_mon_to_obj >= clear_thr and nearest.dist >= 2.6):
                    self._lure_active = False
            elif camp_thr > 0.0 and min_mon_to_obj < camp_thr and dist_raw_obj < 3.6:
                self._lure_active = True

            if target_kind != "retina":
                self._retina_retreat = False
            elif all_in_scan_cone and nearest.dist > 1.9:
                self._retina_retreat = False
            elif self._retina_retreat:
                if nearest.dist >= retreat_hi:
                    self._retina_retreat = False
            elif (not spot_aligned) and dist_raw_obj < 2.20 and nearest.dist < retreat_lo:
                self._retina_retreat = True

        # Determine movement vector
        dist_exit = math.hypot(level.exit_pos[0] - px, level.exit_pos[1] - py)
        blackout_evade = (
            blackout_warning
            and (
                (not exit_open and nearest.dist < max(6.2, 4.8 * eff_speed))
                or (exit_open and nearest.dist < 3.4 and dist_exit > 1.8)
            )
        )
        unseen_danger = any((not m.is_seen) and (m.los_clear or m.dist < 1.85) and m.dist < 2.6 for m in monsters)
        if exit_open and dist_exit < 1.3:
            self._emergency_evade = False
        elif self._emergency_evade:
            if nearest.dist >= 2.25 and not unseen_danger:
                self._emergency_evade = False
        elif (nearest.dist < 1.50 and nearest.los_clear) or nearest.dist < 1.15 or unseen_danger:
            self._emergency_evade = True

        if len(monsters) < 2 or exit_open:
            self._herding = False
        elif self._herding:
            if (arc_span <= max_freeze_span * 0.85 and nearest.dist >= 2.6) or (
                arc_span <= max_fov_span * 0.80 and nearest.dist >= 3.65
            ):
                self._herding = False
        elif arc_span > max_freeze_span and (
            nearest.dist < 2.9 or (arc_span > max_fov_span * 0.88 and nearest.dist < 4.5)
        ):
            self._herding = True

        if self._bfs_override_timer > 0.0:
            self._bfs_override_timer = max(0.0, self._bfs_override_timer - dt)

        if blackout_evade:
            vx, vy = _best_evade_dir(px, py, gw, gh, monsters, last_dir=self._last_evade_dir, grid=level.grid, exit_open=exit_open)
            self._last_evade_dir = (vx, vy)
            goal_lbl = "Lùi tránh mất điện"
        elif self._emergency_evade:
            vx, vy = _best_evade_dir(px, py, gw, gh, monsters, last_dir=self._last_evade_dir, grid=level.grid, exit_open=exit_open)
            self._last_evade_dir = (vx, vy)
            goal_lbl = f"Né khẩn cấp {nearest.dist:.1f}m"
        elif self._lure_active:
            vx, vy = _best_evade_dir(
                px, py, gw, gh, monsters,
                last_dir=self._last_evade_dir,
                prefer_x=gw - raw_obj_x,
                prefer_y=gh - raw_obj_y,
                prefer_w=0.45,
                grid=level.grid, exit_open=exit_open,
            )
            self._last_evade_dir = (vx, vy)
            goal_lbl = f"Dụ quái rời bảng ({nearest.dist:.1f}m)"
        elif self._retina_retreat:
            vx, vy = _best_evade_dir(px, py, gw, gh, monsters, last_dir=self._last_evade_dir, grid=level.grid, exit_open=exit_open)
            self._last_evade_dir = (vx, vy)
            goal_lbl = f"Lùi giữ khoảng cách {nearest.dist:.1f}m"
        elif self._herding:
            vx, vy = _best_evade_dir(
                px, py, gw, gh, monsters,
                last_dir=self._last_evade_dir,
                prefer_x=tx, prefer_y=ty,
                prefer_w=0.25, herd_weight=2.4,
                grid=level.grid, exit_open=exit_open,
            )
            self._last_evade_dir = (vx, vy)
        else:
            self._last_evade_dir = (0.0, 0.0)
            nav_x, nav_y = tx, ty
            los_ok = _has_clear_corridor(level.grid, px, py, tx, ty, exit_open=exit_open, rad=0.28)
            seg_blocked_by_mon = False
            if not (exit_open and dist_exit < 2.2):
                sdx, sdy = tx - px, ty - py
                slen2 = sdx * sdx + sdy * sdy
                if slen2 > 1e-4:
                    for m in monsters:
                        t_p = ((m.x - px) * sdx + (m.y - py) * sdy) / slen2
                        if 0.05 < t_p < 0.95:
                            proj_x = px + sdx * t_p
                            proj_y = py + sdy * t_p
                            if math.hypot(proj_x - m.x, proj_y - m.y) < 2.15:
                                seg_blocked_by_mon = True
                                break
            if (not los_ok) or seg_blocked_by_mon:
                p_cell = (int(math.floor(px)), int(math.floor(py)))
                t_cell = (int(math.floor(tx)), int(math.floor(ty)))
                if self._bfs_override_timer > 0.0:
                    path = bfs_path(level.grid, p_cell, t_cell, exit_open=exit_open)
                else:
                    path = _safe_bfs_path(level.grid, p_cell, t_cell, monsters, exit_open=exit_open)
                if path:
                    if not _has_clear_corridor(level.grid, px, py, path[0][0] + 0.5, path[0][1] + 0.5, exit_open=exit_open, rad=0.26):
                        # Center cleanly inside current cell before threading a tight 1-tile doorway!
                        nav_x, nav_y = p_cell[0] + 0.5, p_cell[1] + 0.5
                    else:
                        chosen = path[0]
                        for cand in path[:4]:
                            cx_p, cy_p = cand[0] + 0.5, cand[1] + 0.5
                            if not _has_clear_corridor(level.grid, px, py, cx_p, cy_p, exit_open=exit_open, rad=0.28):
                                break
                            if cand != path[0]:
                                mid_x, mid_y = (px + cx_p) * 0.5, (py + cy_p) * 0.5
                                if self._bfs_override_timer <= 0.0 and any(math.hypot(mid_x - m.x, mid_y - m.y) < 1.95 for m in monsters):
                                    break
                            chosen = cand
                        nav_x, nav_y = chosen[0] + 0.5, chosen[1] + 0.5
            dx, dy = nav_x - px, nav_y - py
            dist_wp = max(1e-4, math.hypot(dx, dy))
            dist_final = math.hypot(tx - px, ty - py)
            stop_r = 0.55 if target_kind == "retina" else (0.45 if target_kind == "zone" else 0.35)
            if dist_final < stop_r and not exit_open:
                vx, vy = 0.0, 0.0
                self._stuck_timer = 0.0
                self._anchor_pos = (px, py)
            else:
                vx, vy = dx / dist_wp, dy / dist_wp
                if self._anchor_pos is None or math.hypot(px - self._anchor_pos[0], py - self._anchor_pos[1]) >= 0.50:
                    self._anchor_pos = (px, py)
                    self._stuck_timer = 0.0
                else:
                    self._stuck_timer += dt
                    if self._stuck_timer >= 1.2:
                        self._bfs_override_timer = 1.6
                        self._stuck_timer = 0.0
                        self._anchor_pos = (px, py)

            if not (exit_open and dist_exit < 1.3):
                for m in monsters:
                    mdx, mdy = px - m.x, py - m.y
                    md = max(1e-4, math.hypot(mdx, mdy))
                    if md < 2.35 and (self._bfs_override_timer <= 0.0 or md < 1.55):
                        rx, ry = mdx / md, mdy / md
                        t1x, t1y = -ry, rx
                        t2x, t2y = ry, -rx
                        if (t1x * vx + t1y * vy) >= (t2x * vx + t2y * vy):
                            tgx, tgy = t1x, t1y
                        else:
                            tgx, tgy = t2x, t2y
                        weight = min(1.0, (2.35 - md) / 0.95)
                        vx = vx * (1.0 - weight * 0.50) + (rx * 0.70 + tgx * 0.95) * weight
                        vy = vy * (1.0 - weight * 0.50) + (ry * 0.70 + tgy * 0.95) * weight
                        vn = max(1e-4, math.hypot(vx, vy))
                        vx /= vn
                        vy /= vn

            # Keep clear of interior pillar corners & smoothly thread 1-tile doorways (match player radius 0.24+)
            if math.hypot(vx, vy) > 0.1 and not (exit_open and dist_exit < 2.5):
                px_chk, py_chk = px + vx * 0.55, py + vy * 0.55
                if _is_blocked(level.grid, px_chk, py_chk, exit_open=exit_open, rad=0.28):
                    gdx, gdy = nav_x - px, nav_y - py
                    dn = max(1e-4, math.hypot(gdx, gdy))
                    if not _is_blocked(level.grid, px + (gdx / dn) * 0.40, py + (gdy / dn) * 0.40, exit_open=exit_open, rad=0.26):
                        vx, vy = gdx / dn, gdy / dn
                    else:
                        best_slide: Optional[Tuple[float, float]] = None
                        best_dot = 0.0
                        for sx, sy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                            if not _is_blocked(level.grid, px + sx * 0.45, py + sy * 0.45, exit_open=exit_open, rad=0.26):
                                dot = sx * gdx + sy * gdy
                                if dot > best_dot:
                                    best_dot = dot
                                    best_slide = (sx, sy)
                        if best_slide is not None:
                            vx, vy = best_slide
                        else:
                            vx, vy = _best_evade_dir(
                                px, py, gw, gh, monsters,
                                last_dir=self._last_evade_dir,
                                prefer_x=nav_x, prefer_y=nav_y, prefer_w=3.2,
                                grid=level.grid, exit_open=exit_open,
                            )

        # Predict post-move position so camera & gaze lock evaluate accurately for the frame
        vmag = math.hypot(vx, vy)
        if vmag > 1e-4:
            nvx, nvy = vx / vmag, vy / vmag
            nx = max(1.25, min(gw - 1.25, px + nvx * 2.35 * dt))
            ny = max(1.25, min(gh - 1.25, py + nvy * 2.35 * dt))
        else:
            nx, ny = px, py
        next_m_angs = [math.atan2(m.y - ny, m.x - nx) for m in monsters]
        next_arc_mid, next_arc_span = _minimal_covering_arc(next_m_angs)
        next_scan_ang = math.atan2(raw_obj_y - ny, raw_obj_x - nx)

        vis_idxs = [i for i, m in enumerate(monsters) if m.los_clear]
        if vis_idxs and len(vis_idxs) < len(monsters):
            vis_nearest_idx = min(vis_idxs, key=lambda i: monsters[i].dist)
            vis_angs = [next_m_angs[i] for i in vis_idxs]
            vis_arc_mid, vis_arc_span = _minimal_covering_arc(vis_angs)
        else:
            vis_nearest_idx = nearest_idx
            vis_arc_mid, vis_arc_span = next_arc_mid, next_arc_span

        # Choose camera look angle & instant eye-tracking gaze lock
        dist_to_spot = math.hypot(tx - px, ty - py)
        scanning_retina = (
            target_kind == "retina"
            and dist_raw_obj < 2.20
            and not self._retina_retreat
            and not self._lure_active
            and not blackout_warning
            and not exit_open
            and (all_in_scan_cone or (not spot_aligned) or dist_to_spot < 0.55)
        )
        lure_look_away = False
        gaze_target_ang = vis_arc_mid
        if self._lure_active and nearest.dist >= 4.2 and min_mon_to_obj < (3.6 if target_kind == "retina" else 2.5):
            look_ang = _wrap_angle(vis_arc_mid + math.pi)
            lure_look_away = True
            self.status = f"Dụ quái rời bảng ({nearest.dist:.1f}m)"
        elif scanning_retina:
            look_ang = next_scan_ang
            gaze_target_ang = next_scan_ang
            self.status = f"Quét mống mắt ({nearest.dist:.1f}m)"
        elif self._retina_retreat:
            look_ang = vis_arc_mid if vis_arc_span <= max_freeze_span else next_m_angs[vis_nearest_idx]
            gaze_target_ang = look_ang
            self.status = f"Lùi giữ khoảng cách {nearest.dist:.1f}m"
        elif len(monsters) == 1 or vis_arc_span <= max_freeze_span:
            look_ang = vis_arc_mid
            gaze_target_ang = vis_arc_mid
            if len(monsters) >= 2:
                self.status = f"Khóa CẢ {len(monsters)} ({nearest.dist:.1f}m) • {goal_lbl}"
            else:
                self.status = f"Khóa {nearest.dist:.1f}m • {goal_lbl}"
        else:
            cluster_mid, cluster_n = _best_cluster_with_nearest(next_m_angs, vis_nearest_idx, max_freeze_span)
            if next_arc_span <= max_fov_span:
                look_ang = next_arc_mid
                gaze_target_ang = cluster_mid
                self.status = f"Gom {len(monsters)} quái / khóa {cluster_n} ({nearest.dist:.1f}m)"
            else:
                look_ang = cluster_mid
                gaze_target_ang = cluster_mid
                self.status = f"Khóa cụm {cluster_n}/{len(monsters)} ({nearest.dist:.1f}m)"

        rel = _wrap_angle(look_ang - p_angle)
        turn_rate = max(-1.0, min(1.0, rel * 4.5))
        next_p_angle = p_angle + turn_rate * 2.6 * dt
        if lure_look_away:
            gaze_x = 0.0
        else:
            gaze_x = max(-0.95, min(0.95, (_wrap_angle(gaze_target_ang - next_p_angle) / FOV) * 2.0))

        # Project desired world velocity (vx, vy) onto post-turn local (forward, right) axes
        fx, fy = math.cos(next_p_angle), math.sin(next_p_angle)
        rx_a, ry_a = -fy, fx
        move_fwd = vx * fx + vy * fy
        move_strafe = vx * rx_a + vy * ry_a
        mag = math.hypot(move_fwd, move_strafe)
        if mag > 1e-4:
            move_fwd /= mag
            move_strafe /= mag
        else:
            move_fwd = 0.0
            move_strafe = 0.0

        return move_fwd, move_strafe, turn_rate, gaze_x
