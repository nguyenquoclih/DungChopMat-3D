"""Handcrafted 3D facility escape maps, collision helpers, LOS raycast, and BFS pathfinding."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class LevelMap:
    index: int
    floor_num: int
    code: str
    title: str
    subtitle: str
    grid: List[List[int]]
    player_spawn: Tuple[float, float, float]  # (x, y, angle_rad)
    monster_spawns: Tuple[Tuple[float, float], ...]
    exit_pos: Tuple[float, float]
    theme: str
    mission_type: str                         # power_nodes | timed_sequence | retina_scan | blackout_locks | twin_sequence | finale_boss
    objectives: Tuple[Tuple[float, float], ...]
    objective_kinds: Tuple[str, ...]
    charge_sec: float
    step_time_limit: float = 0.0
    zone_pos: Optional[Tuple[float, float]] = None
    zone_hold_sec: float = 0.0
    jolt_period: float = 0.0
    blackout_period: float = 0.0
    blackout_warn: float = 1.8
    blackout_dur: float = 0.85
    speed_mult: float = 1.0
    gaze_tol_mult: float = 1.0
    tier_label: str = "CẤP 1"
    pickups: Tuple[Tuple[float, float, str], ...] = ()
    fuse_panel_pos: Optional[Tuple[float, float]] = None
    phantom_indices: Tuple[int, ...] = ()

    @property
    def monster_spawn(self) -> Tuple[float, float]:
        return self.monster_spawns[0]

    @property
    def keycards(self) -> Tuple[Tuple[float, float], ...]:
        return self.objectives


def _open_room_grid(w: int, h: int, wall_tile: int = 1, accent_tile: int = 2) -> List[List[int]]:
    """Create a realistic everyday furnished room perimeter (100% open interior)."""
    grid: List[List[int]] = []
    mid_x = w // 2
    for y in range(h):
        row: List[int] = []
        for x in range(w):
            if y == 0 and x == mid_x:
                row.append(3)
            elif y == 0 and x in (mid_x - 1, mid_x + 1):
                row.append(6)
            elif y == 0:
                if x in (mid_x - 3, mid_x + 3) and 1 < x < w - 2:
                    row.append(5)
                elif x in (2, w - 3) and 1 < x < w - 2:
                    row.append(2)
                else:
                    row.append(1)
            elif y == h - 1:
                if x % 4 == 2 and 1 < x < w - 2:
                    row.append(4)
                elif x % 4 == 0 and 1 < x < w - 2:
                    row.append(5)
                else:
                    row.append(1)
            elif x == 0 or x == w - 1:
                if y in (3, h - 4):
                    row.append(2)
                elif y == h // 2:
                    row.append(4)
                elif y in (5, h - 6) and 1 < y < h - 2:
                    row.append(5)
                else:
                    row.append(wall_tile)
            else:
                row.append(0)
        grid.append(row)
    return grid


def _architectural_room_grid(
    w: int,
    h: int,
    wall_tile: int = 1,
    accent_tile: int = 2,
    interior_walls: Tuple[Tuple[int, int], ...] = (),
    ghost_walls: Tuple[Tuple[int, int], ...] = (),
) -> List[List[int]]:
    """Create a furnished horror floor with interior pillars, partitions & ghost portal walls."""
    grid = _open_room_grid(w, h, wall_tile=wall_tile, accent_tile=accent_tile)
    mid_x = w // 2
    for ix, iy in interior_walls:
        if 1 <= ix < w - 1 and 1 <= iy < h - 1:
            # Never block elevator exit throat or bottom spawn row
            if ix == mid_x and iy <= 2:
                continue
            grid[iy][ix] = wall_tile
    for gx, gy in ghost_walls:
        if 1 <= gx < w - 1 and 1 <= gy < h - 1:
            if gx == mid_x and gy <= 2:
                continue
            grid[gy][gx] = 10
    return grid


# Descending elevator order: Tầng 6 -> Tầng 5 -> Tầng 4 -> Tầng 3 -> Tầng 2 -> Tầng 1!
# Architectural horror floors with pillars, partition wings, clear frame-1 center sightlines & deeper pacing!
MAPS: List[LevelMap] = [
    LevelMap(
        index=0,
        floor_num=6,
        code="TẦNG 6",
        title="TẦNG 6 — CẦU CHÌ PHÒNG KHÁCH SẠN",
        subtitle="Tìm 3 Cầu Chì Trong Phòng • Lắp Vào Tủ Trung Tâm",
        grid=_architectural_room_grid(
            15, 15, wall_tile=1, accent_tile=2,
            interior_walls=(
                (4, 2), (4, 3), (4, 5), (4, 6), (4, 7), (4, 9), (4, 10), (4, 12),
                (2, 6), (3, 6), (2, 10), (3, 10),
                (10, 2), (10, 3), (10, 5), (10, 6), (10, 7), (10, 9), (10, 10), (10, 12),
                (11, 6), (12, 6), (11, 10), (12, 10),
            ),
            ghost_walls=((4, 3), (4, 7), (10, 7), (10, 12)),
        ),
        player_spawn=(7.5, 13.2, -math.pi * 0.5),
        monster_spawns=((7.5, 3.2),),
        exit_pos=(7.5, 0.5),
        theme="containment",
        mission_type="power_nodes",
        objectives=((2.5, 12.0), (12.5, 8.0), (2.5, 3.5)),
        objective_kinds=("fuse", "fuse", "fuse"),
        charge_sec=3.20,
        speed_mult=1.00,
        gaze_tol_mult=1.00,
        tier_label="CẤP 1",
        pickups=((12.5, 12.0, "battery"), (12.5, 3.5, "flash"), (2.5, 8.0, "adrenaline")),
        fuse_panel_pos=(5.8, 8.5),
    ),
    LevelMap(
        index=1,
        floor_num=5,
        code="TẦNG 5",
        title="TẦNG 5 — ĐÀI RADIO VĂN PHÒNG",
        subtitle="4 Radio Chia Phòng • Dò Tần Số Đánh Lạc Hướng",
        grid=_architectural_room_grid(
            17, 17, wall_tile=1, accent_tile=2,
            interior_walls=(
                (5, 2), (5, 3), (5, 5), (5, 6), (5, 7), (5, 9), (5, 10), (5, 11), (5, 13), (5, 14),
                (2, 6), (3, 6), (2, 11), (3, 11),
                (11, 2), (11, 3), (11, 5), (11, 6), (11, 7), (11, 9), (11, 10), (11, 11), (11, 13), (11, 14),
                (13, 6), (14, 6), (13, 11), (14, 11),
                (7, 7), (9, 7), (7, 11), (9, 11),
            ),
            ghost_walls=((5, 7), (11, 7), (5, 13), (11, 13)),
        ),
        player_spawn=(8.5, 15.2, -math.pi * 0.5),
        monster_spawns=((8.5, 3.2),),
        exit_pos=(8.5, 0.5),
        theme="lab",
        mission_type="timed_sequence",
        objectives=((2.8, 13.5), (14.2, 13.5), (14.2, 8.5), (2.8, 3.8)),
        objective_kinds=("cyan", "cyan", "cyan", "cyan"),
        charge_sec=4.20,
        step_time_limit=28.0,
        jolt_period=6.5,
        speed_mult=1.14,
        gaze_tol_mult=0.96,
        tier_label="CẤP 2",
        pickups=((2.8, 8.5, "battery"), (14.2, 3.8, "flash"), (8.5, 9.5, "adrenaline")),
    ),
    LevelMap(
        index=2,
        floor_num=4,
        code="TẦNG 4",
        title="TẦNG 4 — PHÒNG THÍ NGHIỆM ẢO ẢNH",
        subtitle="4 Bảng Võng Mạc • Chớp Mắt Mở 2 Trạm Ẩn",
        grid=_architectural_room_grid(
            17, 17, wall_tile=1, accent_tile=2,
            interior_walls=(
                (5, 2), (5, 3), (5, 5), (5, 6), (5, 8), (5, 9), (5, 11), (5, 12), (5, 14),
                (11, 2), (11, 3), (11, 5), (11, 6), (11, 8), (11, 9), (11, 11), (11, 12), (11, 14),
                (2, 7), (3, 7), (13, 7), (14, 7),
                (7, 6), (9, 6), (7, 10), (9, 10),
            ),
            ghost_walls=((5, 6), (11, 6), (5, 11), (11, 11)),
        ),
        player_spawn=(8.5, 15.2, -math.pi * 0.5),
        monster_spawns=((8.5, 3.2),),
        exit_pos=(8.5, 0.5),
        theme="lab",
        mission_type="retina_scan",
        objectives=((2.5, 12.5), (14.5, 12.5), (2.5, 4.5), (14.5, 4.5)),
        objective_kinds=("retina", "retina", "retina", "retina"),
        charge_sec=4.00,
        speed_mult=1.22,
        gaze_tol_mult=0.94,
        tier_label="CẤP 3",
        pickups=((2.5, 9.5, "flash"), (14.5, 9.5, "battery"), (8.5, 8.5, "adrenaline")),
        phantom_indices=(1, 3),
    ),
    LevelMap(
        index=3,
        floor_num=3,
        code="TẦNG 3",
        title="TẦNG 3 — HẦM MÁY PHÁT MẤT ĐIỆN",
        subtitle="4 Van Đỏ Trong Hầm • Chạy Trốn Đèn Quét Đỏ",
        grid=_architectural_room_grid(
            19, 19, wall_tile=1, accent_tile=4,
            interior_walls=(
                (5, 2), (5, 3), (5, 5), (5, 6), (5, 7), (5, 10), (5, 11), (5, 12), (5, 14), (5, 15), (5, 16),
                (13, 2), (13, 3), (13, 5), (13, 6), (13, 7), (13, 10), (13, 11), (13, 12), (13, 14), (13, 15), (13, 16),
                (2, 9), (3, 9), (15, 9), (16, 9),
                (7, 6), (11, 6), (7, 12), (11, 12),
            ),
            ghost_walls=((5, 6), (13, 6), (5, 14), (13, 14)),
        ),
        player_spawn=(9.5, 17.2, -math.pi * 0.5),
        monster_spawns=((9.5, 3.5),),
        exit_pos=(9.5, 0.5),
        theme="bunker",
        mission_type="blackout_locks",
        objectives=((2.8, 14.5), (16.2, 14.5), (16.2, 4.5), (2.8, 4.5)),
        objective_kinds=("reactor", "reactor", "reactor", "reactor"),
        charge_sec=4.20,
        jolt_period=6.8,
        blackout_period=8.0,
        speed_mult=1.32,
        gaze_tol_mult=0.90,
        tier_label="CẤP 4",
        pickups=((2.8, 11.5, "battery"), (16.2, 11.5, "flash"), (9.5, 9.5, "adrenaline")),
    ),
    LevelMap(
        index=4,
        floor_num=2,
        code="TẦNG 2",
        title="TẦNG 2 — HÀNH LANG SONG SÁT",
        subtitle="2 Quái Rình Cánh • 4 Công Tắc Đối Xứng",
        grid=_architectural_room_grid(
            19, 19, wall_tile=1, accent_tile=2,
            interior_walls=(
                (9, 5), (9, 6), (9, 9), (9, 10), (9, 13),
                (4, 5), (4, 6), (4, 10), (4, 11), (4, 14),
                (14, 5), (14, 6), (14, 10), (14, 11), (14, 14),
            ),
            ghost_walls=((9, 6), (9, 10), (4, 10), (14, 10)),
        ),
        player_spawn=(9.5, 17.2, -math.pi * 0.5),
        monster_spawns=((5.5, 3.5), (13.5, 3.5)),
        exit_pos=(9.5, 0.5),
        theme="lab",
        mission_type="twin_sequence",
        objectives=((2.5, 14.5), (16.5, 14.5), (2.5, 7.5), (16.5, 4.5)),
        objective_kinds=("cyan", "cyan", "cyan", "cyan"),
        charge_sec=3.80,
        step_time_limit=28.0,
        jolt_period=7.5,
        speed_mult=1.38,
        gaze_tol_mult=0.88,
        tier_label="CẤP 5",
        pickups=((2.5, 11.5, "flash"), (16.5, 9.5, "battery"), (9.5, 7.5, "adrenaline")),
    ),
    LevelMap(
        index=5,
        floor_num=1,
        code="TẦNG 1",
        title="TẦNG 1 — SẢNH NIÊM PHONG CUỐI CÙNG",
        subtitle="Phá 4 Ấn • Khóa Tâm Đẩy Quái Gọi Thang Máy",
        grid=_architectural_room_grid(
            21, 21, wall_tile=1, accent_tile=4,
            interior_walls=(
                (5, 3), (5, 4), (5, 6), (5, 7), (5, 10), (5, 11), (5, 14), (5, 15), (5, 17),
                (15, 3), (15, 4), (15, 6), (15, 7), (15, 10), (15, 11), (15, 14), (15, 15), (15, 17),
                (2, 10), (3, 10), (17, 10), (18, 10),
                (8, 6), (12, 6), (7, 13), (13, 13),
            ),
            ghost_walls=((5, 6), (15, 6), (5, 14), (15, 14)),
        ),
        player_spawn=(10.5, 19.2, -math.pi * 0.5),
        monster_spawns=((6.5, 3.5), (14.5, 3.5)),
        exit_pos=(10.5, 0.5),
        theme="bunker",
        mission_type="finale_boss",
        objectives=((2.6, 15.5), (18.4, 15.5), (2.6, 4.5), (18.4, 4.5)),
        objective_kinds=("retina", "retina", "reactor", "reactor"),
        charge_sec=3.90,
        zone_pos=(10.5, 9.5),
        zone_hold_sec=10.5,
        jolt_period=6.4,
        blackout_period=9.0,
        speed_mult=1.48,
        gaze_tol_mult=0.85,
        tier_label="CẤP 6",
        pickups=((2.6, 12.5, "flash"), (18.4, 12.5, "battery"), (10.5, 14.5, "adrenaline")),
    ),
]


def is_wall(
    grid: List[List[int]],
    x: float,
    y: float,
    exit_open: bool = False,
    ghost_open: bool = False,
) -> bool:
    h = len(grid)
    w = len(grid[0])
    ix, iy = int(math.floor(x)), int(math.floor(y))
    if ix < 0 or iy < 0 or ix >= w or iy >= h:
        return True
    tile = grid[iy][ix]
    if tile == 0:
        return False
    if tile == 3 and exit_open:
        return False
    if tile == 10 and ghost_open:
        return False
    return True


def is_opaque(grid: List[List[int]], x: float, y: float, exit_open: bool = False) -> bool:
    return is_wall(grid, x, y, exit_open=exit_open)


def has_line_of_sight(
    grid: List[List[int]],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    exit_open: bool = False,
) -> bool:
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return True
    steps = max(4, int(dist / 0.08))
    for i in range(1, steps):
        t = i / steps
        if is_opaque(grid, x1 + dx * t, y1 + dy * t, exit_open=exit_open):
            return False
    return True


def bfs_path(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    exit_open: bool = False,
) -> List[Tuple[int, int]]:
    """Exact 4-neighbor BFS shortest path on open cells; returns list excluding start."""
    if start == goal:
        return []
    h = len(grid)
    w = len(grid[0])
    q: deque[Tuple[int, int]] = deque([start])
    came: dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == goal:
            break
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if nx < 0 or ny < 0 or nx >= w or ny >= h or (nx, ny) in came:
                continue
            tile = grid[ny][nx]
            if tile == 0 or (tile == 3 and exit_open):
                came[(nx, ny)] = (cx, cy)
                q.append((nx, ny))
    if goal not in came:
        return []
    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = goal
    while cur is not None and cur != start:
        path.append(cur)
        cur = came[cur]
    path.reverse()
    return path


def _has_wall_clearance(grid: List[List[int]], x: float, y: float, rad: float = 0.85) -> bool:
    for dx, dy in ((0.0, 0.0), (rad, 0.0), (-rad, 0.0), (0.0, rad), (0.0, -rad), (rad * 0.7, rad * 0.7), (-rad * 0.7, rad * 0.7), (rad * 0.7, -rad * 0.7), (-rad * 0.7, -rad * 0.7)):
        if is_wall(grid, x + dx, y + dy, exit_open=False):
            return False
    return True


def _pick_objectives(
    gw: int,
    gh: int,
    count: int,
    px: float,
    py: float,
    rng: random.Random,
    monster_spawns: Tuple[Tuple[float, float], ...] = (),
    grid: Optional[List[List[int]]] = None,
) -> Tuple[Tuple[float, float], ...]:
    """Pick well-spaced objective points inside an architectural room, avoiding walls, pillars & monsters."""
    ex, ey = gw * 0.5, 0.5
    pts: List[Tuple[float, float]] = []
    for _ in range(520):
        if len(pts) >= count:
            break
        cx = round(rng.uniform(2.2, gw - 2.2), 2)
        cy = round(rng.uniform(2.6, gh - 2.2), 2)
        if grid is not None and not _has_wall_clearance(grid, cx, cy, 0.85):
            continue
        if math.hypot(cx - px, cy - py) < 2.2:
            continue
        if math.hypot(cx - ex, cy - ey) < 2.2:
            continue
        if any(math.hypot(cx - mx, cy - my) < 2.2 for mx, my in monster_spawns):
            continue
        if any(math.hypot(cx - ox, cy - oy) < 2.8 for ox, oy in pts):
            continue
        pts.append((cx, cy))
    fallbacks = [
        (2.4, gh - 3.2),
        (gw - 2.4, gh - 3.2),
        (2.4, 4.2),
        (gw - 2.4, 4.2),
        (2.4, gh * 0.5),
        (gw - 2.4, gh * 0.5),
    ]
    for fx, fy in fallbacks:
        if len(pts) >= count:
            break
        if grid is not None and not _has_wall_clearance(grid, fx, fy, 0.55):
            continue
        if any(math.hypot(fx - mx, fy - my) < 2.0 for mx, my in monster_spawns):
            continue
        if all(math.hypot(fx - ox, fy - oy) >= 1.8 for ox, oy in pts):
            pts.append((fx, fy))
    for fx, fy in fallbacks:
        if len(pts) >= count:
            break
        if grid is not None and is_wall(grid, fx, fy, exit_open=False):
            continue
        if all(math.hypot(fx - ox, fy - oy) >= 1.8 for ox, oy in pts):
            pts.append((fx, fy))
    return tuple(pts[:count])


def generate_chapter_maps(chapter: int) -> List[LevelMap]:
    """Return 6 descending architectural floors for Khu `chapter` (endlessly escalating difficulty)."""
    if chapter <= 1:
        return list(MAPS)

    rng = random.Random(chapter * 173 + 97)
    c = chapter - 1
    spd_add = min(0.75, 0.16 * c)
    gaze_drop = min(0.20, 0.04 * c)
    jolt_cut = min(1.8, 0.45 * c)
    bo_cut = min(2.2, 0.55 * c)
    bo_dur = min(1.10, 0.85 + 0.07 * c)
    themes = ("containment", "lab", "bunker")

    specs = [
        # (floor_num, gw, gh, mission_type, name, subtitle, base_spd, base_gaze, obj_kinds, charge, step_lim, jolt, bo, n_mon)
        (6, 17, 17, "timed_sequence", "ĐÀI RADIO", "5 Radio • Phòng Chia Ngăn", 1.18, 0.94, ("cyan", "cyan", "cyan", "cyan", "cyan"), 4.00, 26.0, 6.2, 0.0, 1),
        (5, 17, 17, "retina_scan", "QUÉT MẮT", "4 Bảng Tím • Hành Lang Trụ", 1.28, 0.92, ("retina", "retina", "retina", "retina"), 4.10, 0.0, 0.0, 8.6, 1),
        (4, 19, 19, "blackout_locks", "HẦM MẤT ĐIỆN", "4 Khóa Đỏ • Cột Bê Tông", 1.38, 0.90, ("reactor", "reactor", "reactor", "reactor"), 4.10, 0.0, 6.5, 7.6, 1),
        (3, 19, 19, "twin_sequence", "SONG SÁT", "2 Quái • 5 Khóa Kép", 1.46, 0.88, ("cyan", "cyan", "cyan", "cyan", "cyan"), 3.80, 27.0, 7.0, 0.0, 2),
        (2, 19, 19, "retina_scan", "SONG SÁT TÍM", "2 Quái • 4 Bảng Tím", 1.54, 0.86, ("retina", "retina", "retina", "retina"), 4.00, 0.0, 0.0, 8.0, 2),
        (1, 21, 21, "finale_boss", "NIÊM PHONG", f"{3 if chapter >= 3 else 2} Quái • Thang Máy", 1.64, 0.84, ("retina", "reactor", "retina", "reactor"), 3.90, 0.0, 6.0, 8.5, 3 if chapter >= 3 else 2),
    ]

    out: List[LevelMap] = []
    prev_spd = 0.0
    for idx, (fnum, gw, gh, mtype, name, sub, b_spd, b_gaze, okinds, charge, step_lim, jolt, bo, n_mon) in enumerate(specs):
        px, py = gw * 0.5, gh - 1.8
        # Symmetric interior pillar layout keeping wide navigable aisles & clear spawn LOS
        if idx % 3 == 0:
            iw: Tuple[Tuple[int, int], ...] = (
                (4, 5), (gw - 5, 5), (4, gh - 6), (gw - 5, gh - 6),
                (4, gh // 2), (gw - 5, gh // 2),
            )
        elif idx % 3 == 1:
            iw = (
                (5, 5), (5, 6), (gw - 6, 5), (gw - 6, 6),
                (5, gh - 7), (5, gh - 6), (gw - 6, gh - 7), (gw - 6, gh - 6),
            )
        else:
            iw = (
                (5, 6), (gw - 6, 6), (5, gh // 2), (gw - 6, gh // 2),
                (5, gh - 7), (gw - 6, gh - 7),
            )
        grid = _architectural_room_grid(
            gw, gh, wall_tile=1, accent_tile=2 if idx % 2 == 0 else 4,
            interior_walls=iw,
            ghost_walls=(iw[0], iw[1]),
        )
        if n_mon == 1:
            mspawns: Tuple[Tuple[float, float], ...] = ((gw * 0.5, 3.2),)
        elif n_mon == 2:
            mspawns = ((gw * 0.5 - 4.0, 3.5), (gw * 0.5 + 4.0, 3.5))
        else:
            mspawns = ((gw * 0.5 - 4.5, 3.5), (gw * 0.5, 3.0), (gw * 0.5 + 4.5, 3.5))
        objs = _pick_objectives(gw, gh, len(okinds), px, py, rng, monster_spawns=mspawns, grid=grid)
        pk_pts = _pick_objectives(gw, gh, 3, px, py, rng, monster_spawns=mspawns + objs, grid=grid)
        pk_kinds = ("battery", "flash", "adrenaline")
        pickups_ch = tuple((pk_pts[k][0], pk_pts[k][1], pk_kinds[k % 3]) for k in range(len(pk_pts)))

        spd = min(2.35, b_spd + spd_add)
        if spd <= prev_spd:
            spd = round(prev_spd + 0.02, 2)
        prev_spd = round(spd, 2)

        step_t = max(19.0, step_lim - 0.8 * c) if step_lim > 0.0 else 0.0
        jolt_t = max(4.2, jolt - jolt_cut) if jolt > 0.0 else 0.0
        bo_t = max(5.8, bo - bo_cut) if bo > 0.0 else 0.0
        z_pos = (gw * 0.5, 8.5) if mtype == "finale_boss" else None
        z_hold = min(12.5, 10.2 + 0.4 * c) if mtype == "finale_boss" else 0.0
        theme = themes[(chapter + idx) % len(themes)]

        out.append(
            LevelMap(
                index=idx,
                floor_num=fnum,
                code=f"K{chapter}-T{fnum}",
                title=f"KHU {chapter} • TẦNG {fnum} — {name}",
                subtitle=sub,
                grid=grid,
                player_spawn=(px, py, -math.pi * 0.5),
                monster_spawns=mspawns,
                exit_pos=(gw * 0.5, 0.5),
                theme=theme,
                mission_type=mtype,
                objectives=objs,
                objective_kinds=okinds,
                charge_sec=charge,
                step_time_limit=step_t,
                zone_pos=z_pos,
                zone_hold_sec=z_hold,
                jolt_period=jolt_t,
                blackout_period=bo_t,
                blackout_dur=bo_dur,
                speed_mult=prev_spd,
                gaze_tol_mult=max(0.70, b_gaze - gaze_drop),
                tier_label=f"KHU {chapter} • CẤP {idx + 1}",
                pickups=pickups_ch,
            )
        )
    return out
