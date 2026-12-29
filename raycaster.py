"""Fast vectorized NumPy 3D DDA Raycaster with textured walls, Z-buffer & SCP-173 sprites."""

from __future__ import annotations

import io
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pygame

from config import BASE_DIR, FOV, RAY_H, RAY_W, SCREEN_H, SCREEN_W
from entities import Monster173
from maps import LevelMap

TEX_SIZE = 256
RUG_SIZE = 512
SPRITE_DIR = BASE_DIR / "assets" / "sprites"


def _surf_to_rgb(surf: pygame.Surface) -> np.ndarray:
    """Convert a Pygame Surface to (H, W, 3) float32 RGB array."""
    return np.swapaxes(pygame.surfarray.array3d(surf), 0, 1).astype(np.float32)


def _surf_to_rgb_u8(surf: pygame.Surface) -> np.ndarray:
    """Convert a Pygame Surface to contiguous (H, W, 3) uint8 RGB array."""
    return np.ascontiguousarray(np.swapaxes(pygame.surfarray.array3d(surf), 0, 1), dtype=np.uint8)


def _draw_base_wall(
    w_base: Tuple[int, int, int],
    w_stripe: Tuple[int, int, int],
    trim_col: Tuple[int, int, int],
    seed: int,
) -> pygame.Surface:
    rng = np.random.default_rng(seed)
    s = pygame.Surface((TEX_SIZE, TEX_SIZE))
    s.fill(w_base)
    # Delicate vertical wallpaper tone stripes
    for x in range(0, TEX_SIZE, 32):
        pygame.draw.rect(s, w_stripe, (x, 0, 16, TEX_SIZE))
    # Subtle aged plaster grain & procedural damp decay
    arr = _surf_to_rgb(s)
    yy_n, xx_n = np.mgrid[0:TEX_SIZE, 0:TEX_SIZE].astype(np.float32)
    yy = yy_n / float(TEX_SIZE)
    arr += rng.normal(0.0, 2.8, (TEX_SIZE, TEX_SIZE, 1)).astype(np.float32)
    # Dark vertical water-drip / damp streaks descending from crown molding
    for sx in rng.integers(8, TEX_SIZE - 8, size=7):
        slen = float(rng.uniform(42.0, 155.0))
        sw = float(rng.uniform(2.5, 7.5))
        drip_w = np.exp(-(((xx_n - float(sx)) / sw) ** 2)) * np.clip(1.0 - yy_n / slen, 0.0, 1.0)
        arr *= (1.0 - drip_w[:, :, None] * float(rng.uniform(0.18, 0.34)))
    # Dark mold/grime creeping upward from baseboard
    mold_wave = 0.08 * np.sin(xx_n * 0.09 + float(seed)) + 0.05 * np.cos(xx_n * 0.21)
    mold_mask = np.clip(((yy + mold_wave) - 0.68) / 0.32, 0.0, 1.0) ** 1.6
    arr *= (1.0 - mold_mask[:, :, None] * 0.42)
    # Subtle room shadow gradient (darker near ceiling and floor)
    grad = np.clip(1.04 - np.abs(yy - 0.44) * 0.44, 0.72, 1.04)
    arr *= grad[:, :, None]
    s = pygame.surfarray.make_surface(np.swapaxes(np.clip(arr, 0, 255).astype(np.uint8), 0, 1))
    # Hairline plaster cracks
    for _ in range(3):
        cx_k = int(rng.integers(24, TEX_SIZE - 24))
        cy_k = int(rng.integers(22, TEX_SIZE - 48))
        pts_k = [(cx_k, cy_k)]
        for _seg in range(4):
            cx_k = max(8, min(TEX_SIZE - 8, cx_k + int(rng.integers(-12, 13))))
            cy_k = max(18, min(TEX_SIZE - 32, cy_k + int(rng.integers(10, 26))))
            pts_k.append((cx_k, cy_k))
        pygame.draw.lines(s, tuple(max(0, c - 46) for c in w_base), False, pts_k, 1)
    # Crisp double-stepped wooden crown molding at ceiling joint
    t_shadow = tuple(max(0, c - 36) for c in trim_col)
    t_mid = tuple(max(0, c - 18) for c in trim_col)
    t_soft = tuple(max(0, c - 10) for c in trim_col)
    pygame.draw.rect(s, trim_col, (0, 0, TEX_SIZE, 16))
    pygame.draw.line(s, t_soft, (0, 6), (TEX_SIZE, 6), 2)
    pygame.draw.line(s, t_mid, (0, 10), (TEX_SIZE, 10), 2)
    pygame.draw.line(s, t_shadow, (0, 16), (TEX_SIZE, 16), 3)
    # Crisp double-stepped wooden baseboard at floor joint
    pygame.draw.rect(s, trim_col, (0, TEX_SIZE - 28, TEX_SIZE, 28))
    pygame.draw.line(s, tuple(max(0, c - 42) for c in trim_col), (0, TEX_SIZE - 28), (TEX_SIZE, TEX_SIZE - 28), 3)
    pygame.draw.line(s, t_mid, (0, TEX_SIZE - 21), (TEX_SIZE, TEX_SIZE - 21), 2)
    pygame.draw.line(s, t_soft, (0, TEX_SIZE - 14), (TEX_SIZE, TEX_SIZE - 14), 1)
    pygame.draw.line(s, tuple(max(0, c - 26) for c in trim_col), (0, TEX_SIZE - 2), (TEX_SIZE, TEX_SIZE - 2), 2)
    return s


def _build_theme_walls(
    w_base: Tuple[int, int, int],
    w_stripe: Tuple[int, int, int],
    trim_col: Tuple[int, int, int],
    curtain_col: Tuple[int, int, int],
    wood_col: Tuple[int, int, int],
    door_col: Tuple[int, int, int],
    seed: int,
) -> np.ndarray:
    """Build 6 crisp 256x256 home room textures packed into a (7*TEX_SIZE, TEX_SIZE, 3) uint8 atlas."""
    dark_wood = tuple(max(0, c - 34) for c in wood_col)
    hi_wood = tuple(min(255, c + 28) for c in wood_col)
    curt_dark = tuple(max(0, c - 30) for c in curtain_col)
    curt_hi = tuple(min(255, c + 24) for c in curtain_col)
    door_dark = tuple(max(0, c - 30) for c in door_col)
    door_hi = tuple(min(255, c + 26) for c in door_col)

    # 1: Clean painted plaster / subtle striped wallpaper + crisp wall power outlet
    s1 = _draw_base_wall(w_base, w_stripe, trim_col, seed)
    pygame.draw.rect(s1, (238, 236, 230), (44, TEX_SIZE - 60, 16, 22), border_radius=2)
    pygame.draw.rect(s1, (168, 164, 158), (44, TEX_SIZE - 60, 16, 22), 2, border_radius=2)
    pygame.draw.circle(s1, (74, 72, 68), (52, TEX_SIZE - 53), 2)
    pygame.draw.circle(s1, (74, 72, 68), (52, TEX_SIZE - 45), 2)
    if seed == 373:
        # Bunker environmental storytelling: scratched dried-blood graffiti "DUNG CHOP" & claw streaks
        b_dark = (88, 16, 20)
        b_mid = (118, 22, 26)
        # Claw marks down left side
        for cx_c in (86, 98, 110):
            pygame.draw.lines(s1, b_dark, False, [(cx_c, 60), (cx_c + 5, 86), (cx_c + 3, 128), (cx_c + 7, 152)], 2)
        # Jagged scratched strokes spelling "DUNG" (row 1) & "CHOP" (row 2)
        glyphs = {
            "D": [[(0, 0), (0, 22), (10, 20), (13, 11), (10, 2), (0, 0)]],
            "U": [[(0, 0), (0, 19), (5, 22), (12, 19), (12, 0)]],
            "N": [[(0, 22), (0, 0), (12, 22), (12, 0)]],
            "G": [[(12, 3), (4, 0), (0, 6), (0, 17), (5, 22), (12, 19), (12, 12), (7, 12)]],
            "C": [[(12, 3), (4, 0), (0, 6), (0, 17), (4, 22), (12, 19)]],
            "H": [[(0, 0), (0, 22)], [(12, 0), (12, 22)], [(0, 11), (12, 11)]],
            "O": [[(4, 0), (0, 6), (0, 16), (4, 22), (10, 22), (13, 16), (13, 6), (10, 0), (4, 0)]],
            "P": [[(0, 22), (0, 0), (11, 2), (12, 9), (0, 12)]],
        }
        for word, gx0, gy0 in (("DUNG", 132, 82), ("CHOP", 136, 116)):
            for wi, ch in enumerate(word):
                ox_g = gx0 + wi * 20
                for stroke in glyphs[ch]:
                    pts_g = [(ox_g + px_g, gy0 + py_g) for px_g, py_g in stroke]
                    pygame.draw.lines(s1, b_dark, False, pts_g, 3)
                    pygame.draw.lines(s1, b_mid, False, pts_g, 1)
            # Faint blood drips beneath lettering
            for dx_d in (10, 38, 66):
                pygame.draw.line(s1, b_dark, (gx0 + dx_d, gy0 + 22), (gx0 + dx_d, gy0 + 38), 2)

    # 2: Night window with smooth moonlit sky gradient, glowing moon, stars & pleated fabric curtains
    s2 = _draw_base_wall(w_base, w_stripe, trim_col, seed + 11)
    # Soft curtain drop shadow
    pygame.draw.rect(s2, (max(0, w_base[0] - 28), max(0, w_base[1] - 28), max(0, w_base[2] - 26)), (32, 36, 192, 174))
    # Window outer frame
    pygame.draw.rect(s2, trim_col, (52, 44, 152, 124), border_radius=2)
    # Smooth stormy indigo moonlit sky + eerie pale moon behind wisps & faint rain streaks
    sky_x0, sky_y0, sky_w, sky_h = 62, 54, 132, 104
    sy_grid, sx_grid = np.mgrid[0:sky_h, 0:sky_w].astype(np.float32)
    frac = sy_grid / float(sky_h - 1)
    sky_arr = np.empty((sky_h, sky_w, 3), dtype=np.float32)
    sky_arr[:, :, 0] = 5.0 + 10.0 * frac
    sky_arr[:, :, 1] = 8.0 + 16.0 * frac
    sky_arr[:, :, 2] = 18.0 + 26.0 * frac
    # Ghostly pale moon at (160, 82) -> local (98, 28)
    md = np.hypot(sx_grid - 98.0, sy_grid - 28.0)
    m_halo = np.exp(-((md / 26.0) ** 2))[:, :, None] * 0.36
    sky_arr = sky_arr * (1.0 - m_halo) + np.array([104.0, 128.0, 158.0], dtype=np.float32) * m_halo
    m_disc = np.clip((11.5 - md) / 2.2, 0.0, 1.0)[:, :, None]
    sky_arr = sky_arr * (1.0 - m_disc) + np.array([204.0, 212.0, 198.0], dtype=np.float32) * m_disc
    # Stormy cloud wisps sweeping across the moon
    wisp = np.exp(-(((sy_grid - 31.0 - 4.0 * np.sin(sx_grid * 0.08)) / 7.5) ** 2)) * (0.42 + 0.25 * np.sin(sx_grid * 0.14))
    sky_arr *= (1.0 - np.clip(wisp, 0.0, 0.58)[:, :, None])
    sky_surf = pygame.surfarray.make_surface(np.swapaxes(np.clip(sky_arr, 0, 255).astype(np.uint8), 0, 1))
    # Faint diagonal rain streaks on glass
    for rx_s in range(10, sky_w - 4, 17):
        ry_s = (rx_s * 7) % (sky_h - 18)
        pygame.draw.line(sky_surf, (88, 108, 134), (rx_s, ry_s), (rx_s - 6, ry_s + 22), 1)
    s2.blit(sky_surf, (sky_x0, sky_y0))
    # 4-pane white wooden mullions + beveled window sill
    pygame.draw.rect(s2, trim_col, (124, 54, 8, 104))
    pygame.draw.rect(s2, trim_col, (62, 102, 132, 8))
    pygame.draw.line(s2, tuple(max(0, c - 30) for c in trim_col), (124, 54), (124, 158), 1)
    pygame.draw.line(s2, tuple(max(0, c - 30) for c in trim_col), (62, 109), (194, 109), 1)
    pygame.draw.rect(s2, trim_col, (40, 164, 176, 14), border_radius=3)
    pygame.draw.line(s2, tuple(max(0, c - 44) for c in trim_col), (40, 178), (216, 178), 3)
    # Curtain rod + brass finials
    pygame.draw.rect(s2, dark_wood, (20, 30, 216, 8), border_radius=3)
    pygame.draw.circle(s2, (208, 176, 98), (22, 34), 8)
    pygame.draw.circle(s2, (238, 212, 138), (20, 32), 3)
    pygame.draw.circle(s2, (208, 176, 98), (234, 34), 8)
    pygame.draw.circle(s2, (238, 212, 138), (232, 32), 3)
    # Softly shaded sinusoidal pleated fabric curtains
    for cx0, cw in ((26, 48), (182, 48)):
        c_arr = np.empty((184, cw, 3), dtype=np.float32)
        px_f = np.linspace(0.0, 4.0 * math.pi, cw, dtype=np.float32)[None, :]
        fold = 0.5 + 0.5 * np.sin(px_f)
        vy_f = np.linspace(0.0, 1.0, 184, dtype=np.float32)[:, None]
        shade_c = 0.78 + 0.34 * fold - 0.08 * vy_f
        for ch in range(3):
            c_arr[:, :, ch] = curtain_col[ch] * shade_c
        # Subtle woven linen grain
        c_surf = pygame.surfarray.make_surface(np.swapaxes(np.clip(c_arr, 0, 255).astype(np.uint8), 0, 1))
        s2.blit(c_surf, (cx0, 36))
        pygame.draw.rect(s2, curt_dark, (cx0, 36, cw, 184), 1, border_radius=2)
        pygame.draw.line(s2, curt_hi, (cx0 + 1, 37), (cx0 + cw - 2, 37), 1)

    # 3: Realistic Brushed Satin Stainless-Steel Apartment Elevator (AMBER-RED closed indicator)
    # 9: Same Outer Wall & Satin Stainless Architrave with EMERALD GREEN open indicator
    def _build_elev_front(is_open_frame: bool) -> pygame.Surface:
        es = _draw_base_wall(w_base, w_stripe, trim_col, seed + 23)
        # Subtle wall contact shadow framing the stainless architrave
        pygame.draw.rect(es, (max(0, w_base[0] - 48), max(0, w_base[1] - 48), max(0, w_base[2] - 46)), (24, 13, 208, 243))
        # Satin brushed stainless-steel outer architrave jambs [28..44], [212..228] & top transom [14..54]
        frame_arr = np.empty((242, 200, 3), dtype=np.float32)
        fy_f = np.arange(242, dtype=np.float32)[:, None]
        fx_f = np.arange(200, dtype=np.float32)[None, :]
        rng_f = np.random.default_rng(seed + 517)
        f_grain = rng_f.normal(0.0, 1.5, (242, 1)).astype(np.float32)
        f_base = 138.0 + 18.0 * np.sin((fx_f / 200.0) * math.pi) - 18.0 * (fy_f / 242.0) + f_grain
        frame_arr[:, :, 0] = f_base * 0.96
        frame_arr[:, :, 1] = f_base * 0.98
        frame_arr[:, :, 2] = f_base * 1.02
        es.blit(pygame.surfarray.make_surface(np.swapaxes(np.clip(frame_arr, 0, 255).astype(np.uint8), 0, 1)), (28, 14))
        # Crisp stainless bevel highlights & outer miter lines
        pygame.draw.line(es, (206, 212, 220), (28, 14), (227, 14), 2)
        pygame.draw.line(es, (192, 198, 206), (28, 15), (28, 255), 1)
        pygame.draw.line(es, (82, 88, 96), (227, 15), (227, 255), 2)
        pygame.draw.line(es, (96, 102, 110), (28, 14), (44, 52), 1)
        pygame.draw.line(es, (96, 102, 110), (227, 14), (212, 52), 1)
        # Soft recessed door-pocket inner shadow
        pygame.draw.rect(es, (32, 36, 40), (41, 52, 174, 204))
        pygame.draw.line(es, (18, 20, 24), (43, 54), (212, 54), 2)

        # Slim smoked-glass overhead LED floor indicator [86..170, 22..44] w/ brushed chrome bezel
        pygame.draw.rect(es, (176, 182, 190), (84, 20, 88, 26), border_radius=3)
        pygame.draw.rect(es, (14, 16, 20), (86, 22, 84, 22), border_radius=2)
        pygame.draw.line(es, (54, 58, 66), (88, 23), (168, 23), 1)
        if is_open_frame:
            led_glow = (48, 255, 152)
            pygame.draw.polygon(es, led_glow, [(100, 27), (114, 27), (107, 39)])
            pygame.draw.rect(es, led_glow, (124, 29, 32, 4), border_radius=2)
            pygame.draw.rect(es, led_glow, (124, 35, 32, 3), border_radius=1)
        else:
            led_glow = (255, 58, 48)
            pygame.draw.polygon(es, led_glow, [(100, 27), (114, 27), (107, 39)])
            pygame.draw.rect(es, led_glow, (124, 31, 32, 4), border_radius=2)

        # Hairline-brushed weathered stainless-steel double sliding doors [44..127) and [129..212)
        door_w = 83
        door_h = 194
        yy_d = np.arange(door_h, dtype=np.float32)[:, None]
        xx_d = np.arange(door_w, dtype=np.float32)[None, :]
        rng_m = np.random.default_rng(seed + 413)
        streak = rng_m.normal(0.0, 2.3, (door_h, 1)).astype(np.float32)
        for dx0, is_left in ((44, True), (129, False)):
            u_loc = xx_d / float(door_w - 1)
            v_loc = yy_d / float(door_h - 1)
            diag = np.exp(-(((u_loc * 0.72 + v_loc * 0.35 - (0.48 if is_left else 0.56)) / 0.24) ** 2)) * 22.0
            sheen = (
                124.0
                + diag
                + 12.0 * np.exp(-(((u_loc - (0.28 if is_left else 0.72)) / 0.22) ** 2))
                - 26.0 * v_loc
                + streak
            )
            panel = np.empty((door_h, door_w, 3), dtype=np.float32)
            panel[:, :, 0] = sheen * 0.94
            panel[:, :, 1] = sheen * 0.97
            panel[:, :, 2] = sheen * 1.03
            d_surf = pygame.surfarray.make_surface(np.swapaxes(np.clip(panel, 0, 255).astype(np.uint8), 0, 1))
            es.blit(d_surf, (dx0, 56))
            # Subtle vertical metallic chamfer on inner meeting edges & jamb edges
            in_x = dx0 + (door_w - 2 if is_left else 1)
            out_x = dx0 + (0 if is_left else door_w - 1)
            pygame.draw.line(es, (222, 228, 236), (in_x, 56), (in_x, 249), 1)
            pygame.draw.line(es, (96, 102, 110), (out_x, 56), (out_x, 249), 2)
            pygame.draw.line(es, (82, 88, 96), (dx0, 56), (dx0 + door_w - 1, 56), 1)
        # Tiny realistic emergency door keyway hole on upper left leaf
        pygame.draw.circle(es, (58, 62, 68), (58, 76), 2)
        pygame.draw.circle(es, (214, 220, 226), (57, 75), 1)

        # Ultra-thin dark rubber safety bumper strip between sliding doors
        pygame.draw.rect(es, (24, 26, 30), (127, 56, 2, 194))

        # Clean smooth brushed-aluminum floor sill track
        pygame.draw.rect(es, (162, 168, 176), (42, 250, 172, 6))
        pygame.draw.line(es, (214, 220, 226), (42, 250), (214, 250), 1)
        pygame.draw.line(es, (74, 80, 88), (42, 255), (214, 255), 1)

        # Slim chamfered brushed-steel hall call button station on right wall jamb [233..249, 128..168]
        pygame.draw.rect(es, (94, 100, 108), (232, 127, 18, 42), border_radius=2)
        pygame.draw.rect(es, (186, 192, 200), (233, 128, 16, 40), border_radius=2)
        btn_col = (54, 236, 142) if is_open_frame else (238, 94, 68)
        pygame.draw.circle(es, (226, 232, 238), (241, 140), 5)
        pygame.draw.circle(es, (68, 72, 78), (241, 140), 5, 1)
        pygame.draw.circle(es, (226, 232, 238), (241, 156), 5)
        pygame.draw.circle(es, btn_col, (241, 156), 4, 1)
        pygame.draw.polygon(es, (58, 62, 68), [(239, 141), (243, 141), (241, 138)])
        pygame.draw.polygon(es, btn_col, [(239, 155), (243, 155), (241, 158)])
        return es

    s3 = _build_elev_front(is_open_frame=False)
    s9 = _build_elev_front(is_open_frame=True)

    # 7: 3D Elevator Cabin Back Wall (warm wood/champagne paneling, cove light, framed safety mirror, handrail)
    def _build_elev_interior_base() -> pygame.Surface:
        cs = pygame.Surface((TEX_SIZE, TEX_SIZE))
        # Warm champagne/wood apartment elevator paneling
        c_arr = np.empty((TEX_SIZE, TEX_SIZE, 3), dtype=np.float32)
        yy_c = np.arange(TEX_SIZE, dtype=np.float32)[:, None]
        xx_c = np.arange(TEX_SIZE, dtype=np.float32)[None, :]
        grain_c = np.sin(xx_c * 0.38 + np.sin(yy_c * 0.04) * 1.8) * 5.0
        top_glow = np.exp(-((yy_c / 48.0) ** 2)) * 34.0
        c_arr[:, :, 0] = 136.0 + grain_c + top_glow
        c_arr[:, :, 1] = 104.0 + grain_c * 0.8 + top_glow * 0.92
        c_arr[:, :, 2] = 74.0 + grain_c * 0.6 + top_glow * 0.72
        cs = pygame.surfarray.make_surface(np.swapaxes(np.clip(c_arr, 0, 255).astype(np.uint8), 0, 1))
        # Brushed dark-steel vertical corner pilasters
        pygame.draw.rect(cs, (58, 62, 68), (0, 0, 16, TEX_SIZE))
        pygame.draw.rect(cs, (58, 62, 68), (TEX_SIZE - 16, 0, 16, TEX_SIZE))
        pygame.draw.line(cs, (108, 114, 122), (15, 0), (15, TEX_SIZE), 2)
        pygame.draw.line(cs, (108, 114, 122), (TEX_SIZE - 16, 0), (TEX_SIZE - 16, TEX_SIZE), 2)
        # Subtle panel seam lines
        pygame.draw.line(cs, (84, 62, 44), (128, 20), (128, 226), 1)
        # Top warm recessed cove light bar
        pygame.draw.rect(cs, (248, 238, 206), (16, 0, TEX_SIZE - 32, 14))
        pygame.draw.rect(cs, (198, 184, 146), (16, 14, TEX_SIZE - 32, 4))
        pygame.draw.line(cs, (62, 66, 72), (16, 18), (TEX_SIZE - 16, 18), 2)
        # Lower dark brushed-metal kickplate
        pygame.draw.rect(cs, (48, 52, 58), (0, 228, TEX_SIZE, 28))
        pygame.draw.line(cs, (118, 124, 132), (0, 228), (TEX_SIZE, 228), 2)
        pygame.draw.line(cs, (28, 32, 36), (0, 254), (TEX_SIZE, 254), 2)
        return cs

    def _draw_handrail(surf: pygame.Surface, x0: int, x1: int) -> None:
        pygame.draw.rect(surf, (42, 34, 28), (x0 + 6, 173, x1 - x0 - 12, 5), border_radius=2)
        for bx in (x0 + 22, x1 - 26):
            pygame.draw.rect(surf, (92, 98, 106), (bx, 160, 8, 16), border_radius=2)
        pygame.draw.rect(surf, (158, 166, 174), (x0, 162, x1 - x0, 11), border_radius=5)
        pygame.draw.line(surf, (232, 238, 244), (x0 + 4, 164), (x1 - 4, 164), 2)
        pygame.draw.line(surf, (88, 94, 102), (x0 + 4, 171), (x1 - 4, 171), 2)

    s7 = _build_elev_interior_base()
    # Framed elevator safety mirror [34..222, 44..154] w/ subtle cool-silver gradient & glass reflection streaks
    pygame.draw.rect(s7, (54, 58, 64), (30, 40, 196, 118), border_radius=3)
    mw, mh = 188, 110
    my_g, mx_g = np.mgrid[0:mh, 0:mw].astype(np.float32)
    mu = mx_g / float(mw - 1)
    mv = my_g / float(mh - 1)
    refl = np.exp(-(((mu * 0.85 + mv * 0.45 - 0.46) / 0.12) ** 2)) * 42.0
    refl += np.exp(-(((mu * 0.85 + mv * 0.45 - 0.72) / 0.05) ** 2)) * 28.0
    m_arr = np.empty((mh, mw, 3), dtype=np.float32)
    m_arr[:, :, 0] = 128.0 + 34.0 * (1.0 - mv) + refl
    m_arr[:, :, 1] = 138.0 + 36.0 * (1.0 - mv) + refl
    m_arr[:, :, 2] = 152.0 + 38.0 * (1.0 - mv) + refl
    s7.blit(pygame.surfarray.make_surface(np.swapaxes(np.clip(m_arr, 0, 255).astype(np.uint8), 0, 1)), (34, 44))
    pygame.draw.rect(s7, (176, 184, 192), (34, 44, mw, mh), 2)
    _draw_handrail(s7, 26, 230)

    # 8: 3D Elevator Cabin Side Wall (matching warm paneling + handrail + stainless 6..1 floor-button panel)
    s8 = _build_elev_interior_base()
    _draw_handrail(s8, 126, 234)
    # Stainless-steel floor-button control panel [42..114, 84..206] (clearly visible inside open doorway!)
    pygame.draw.rect(s8, (46, 50, 56), (42, 84, 72, 122), border_radius=5)
    pygame.draw.rect(s8, (172, 178, 186), (46, 88, 64, 114), border_radius=4)
    pygame.draw.rect(s8, (96, 102, 110), (46, 88, 64, 114), 2, border_radius=4)
    # 6 circular glowing floor buttons (6, 5, 4, 3, 2, 1) in 2 columns
    for bi, (bx, by) in enumerate(((64, 104), (92, 104), (64, 126), (92, 126), (64, 148), (92, 148))):
        lit_btn = (bi == 0)
        pygame.draw.circle(s8, (36, 40, 44), (bx, by), 8)
        pygame.draw.circle(s8, (252, 222, 126) if lit_btn else (228, 234, 240), (bx, by), 6)
        pygame.draw.circle(s8, (124, 118, 96) if lit_btn else (152, 158, 166), (bx, by), 6, 1)
    # Door open / close buttons
    pygame.draw.rect(s8, (54, 58, 64), (56, 164, 18, 14), border_radius=3)
    pygame.draw.rect(s8, (214, 220, 228), (59, 167, 12, 8), border_radius=2)
    pygame.draw.rect(s8, (54, 58, 64), (82, 164, 18, 14), border_radius=3)
    pygame.draw.rect(s8, (214, 220, 228), (85, 167, 12, 8), border_radius=2)
    # Red emergency alarm button
    pygame.draw.circle(s8, (38, 20, 22), (78, 189), 7)
    pygame.draw.circle(s8, (226, 56, 54), (78, 189), 5)

    # 4: Tall wooden bookshelf flush on floor packed with colorful books & potted houseplant
    s4 = _draw_base_wall(w_base, w_stripe, trim_col, seed + 37)
    pygame.draw.rect(s4, tuple(max(0, c - 34) for c in w_base), (32, 44, 196, 204))
    pygame.draw.rect(s4, wood_col, (40, 40, 176, 208), border_radius=4)
    pygame.draw.rect(s4, hi_wood, (34, 34, 188, 10), border_radius=2)
    pygame.draw.rect(s4, dark_wood, (52, 52, 152, 184))
    rng_b = np.random.default_rng(seed + 101)
    book_cols = [
        (162, 54, 52), (56, 92, 134), (66, 118, 78), (186, 144, 62),
        (124, 72, 128), (192, 184, 168), (82, 64, 56), (168, 94, 52),
    ]
    for sh_i, sy in enumerate((56, 102, 148, 194)):
        pygame.draw.rect(s4, wood_col, (48, sy + 36, 160, 8))
        pygame.draw.line(s4, hi_wood, (48, sy + 36), (208, sy + 36), 1)
        bx = 56
        while bx < 196:
            if sh_i == 0 and 148 <= bx <= 180:
                # Detailed terracotta potted green houseplant on top shelf
                pygame.draw.polygon(s4, (168, 94, 66), [(152, sy + 36), (180, sy + 36), (176, sy + 18), (156, sy + 18)])
                pygame.draw.rect(s4, (192, 112, 78), (153, sy + 15, 26, 5), border_radius=2)
                pygame.draw.circle(s4, (52, 108, 58), (166, sy + 9), 12)
                pygame.draw.circle(s4, (74, 138, 76), (158, sy + 6), 8)
                pygame.draw.circle(s4, (86, 154, 84), (174, sy + 8), 8)
                pygame.draw.circle(s4, (108, 176, 102), (166, sy + 2), 6)
                bx = 188
                continue
            bw = int(rng_b.integers(8, 17))
            if bx + bw > 200:
                break
            bh = int(rng_b.integers(24, 34))
            bc = book_cols[int(rng_b.integers(0, len(book_cols)))]
            bc_hi = tuple(min(255, c + 24) for c in bc)
            pygame.draw.rect(s4, bc, (bx, sy + 36 - bh, bw, bh), border_radius=1)
            pygame.draw.line(s4, bc_hi, (bx + 1, sy + 37 - bh), (bx + 1, sy + 35), 1)
            pygame.draw.line(s4, (232, 218, 182), (bx + 2, sy + 41 - bh), (bx + bw - 2, sy + 41 - bh), 2)
            pygame.draw.line(s4, (232, 218, 182), (bx + 2, sy + 31), (bx + bw - 2, sy + 31), 1)
            bx += bw + 2

    # 5: Moody dark gothic silhouette oil painting + dim amber wall sconce + worn switch
    s5 = _draw_base_wall(w_base, w_stripe, trim_col, seed + 53)
    s5_arr = _surf_to_rgb(s5)
    gy5, gx5 = np.mgrid[0:TEX_SIZE, 0:TEX_SIZE].astype(np.float32)
    h5 = np.exp(-((np.hypot(gx5 - 208.0, gy5 - 96.0) / 58.0) ** 2))[:, :, None] * 0.42
    s5_arr = s5_arr * (1.0 - h5) + np.array([232.0, 168.0, 74.0], dtype=np.float32) * h5
    s5 = pygame.surfarray.make_surface(np.swapaxes(np.clip(s5_arr, 0, 255).astype(np.uint8), 0, 1))
    pygame.draw.rect(s5, tuple(max(0, c - 34) for c in w_base), (40, 60, 124, 92))
    pygame.draw.rect(s5, dark_wood, (34, 54, 124, 92), border_radius=4)
    pygame.draw.rect(s5, (112, 86, 46), (38, 58, 116, 84), 2, border_radius=2)
    pygame.draw.rect(s5, (58, 52, 46), (42, 62, 108, 76))
    # Dark gothic oil painting: fog-shrouded corridor & eerie distant figure
    py_g, px_g = np.mgrid[0:64, 0:96].astype(np.float32)
    pf = py_g / 63.0
    p_arr = np.empty((64, 96, 3), dtype=np.float32)
    p_arr[:, :, 0] = 24.0 + 36.0 * np.exp(-(((px_g - 48.0) / 28.0) ** 2)) * np.exp(-(((py_g - 28.0) / 24.0) ** 2))
    p_arr[:, :, 1] = 20.0 + 22.0 * (1.0 - pf)
    p_arr[:, :, 2] = 22.0 + 20.0 * (1.0 - pf)
    p_surf = pygame.surfarray.make_surface(np.swapaxes(np.clip(p_arr, 0, 255).astype(np.uint8), 0, 1))
    s5.blit(p_surf, (48, 68))
    # Perspective hallway lines & tall lone silhouette inside painting
    pygame.draw.polygon(s5, (14, 12, 14), [(48, 68), (82, 86), (82, 114), (48, 132)])
    pygame.draw.polygon(s5, (14, 12, 14), [(144, 68), (110, 86), (110, 114), (144, 132)])
    pygame.draw.ellipse(s5, (8, 6, 8), (91, 88, 10, 12))
    pygame.draw.rect(s5, (8, 6, 8), (92, 99, 8, 20))
    pygame.draw.circle(s5, (192, 42, 42), (94, 93), 1)
    pygame.draw.circle(s5, (192, 42, 42), (98, 93), 1)
    # Wall sconce fixture (warm dim amber)
    pygame.draw.rect(s5, (118, 92, 46), (202, 108, 12, 24), border_radius=3)
    pygame.draw.polygon(s5, (242, 198, 122), [(190, 108), (226, 108), (218, 84), (198, 84)])
    pygame.draw.polygon(s5, (152, 118, 62), [(190, 108), (226, 108), (218, 84), (198, 84)], 1)
    # Aged light switch lower left
    pygame.draw.rect(s5, (148, 142, 132), (28, 144, 18, 26), border_radius=3)
    pygame.draw.rect(s5, (92, 88, 82), (28, 144, 18, 26), 1, border_radius=3)
    pygame.draw.rect(s5, (114, 108, 98), (34, 152, 6, 10), border_radius=1)

    # 6: Cracked antique wall clock stopped at 3:17 AM above wooden console table & dim amber lamp
    s6 = _draw_base_wall(w_base, w_stripe, trim_col, seed + 67)
    s6_arr = _surf_to_rgb(s6)
    h6 = np.exp(-((np.hypot(gx5 - 84.0, gy5 - 134.0) / 56.0) ** 2))[:, :, None] * 0.44
    s6_arr = s6_arr * (1.0 - h6) + np.array([236.0, 174.0, 78.0], dtype=np.float32) * h6
    s6 = pygame.surfarray.make_surface(np.swapaxes(np.clip(s6_arr, 0, 255).astype(np.uint8), 0, 1))
    pygame.draw.circle(s6, dark_wood, (128, 68), 32)
    pygame.draw.circle(s6, (128, 98, 54), (128, 68), 28, 2)
    pygame.draw.circle(s6, (172, 162, 142), (128, 68), 26)
    for ang_deg in range(0, 360, 30):
        ar = math.radians(ang_deg)
        tx_m = int(round(128 + math.cos(ar) * 20))
        ty_m = int(round(68 + math.sin(ar) * 20))
        pygame.draw.circle(s6, (34, 30, 26), (tx_m, ty_m), 2 if ang_deg % 90 == 0 else 1)
    # Hands permanently stopped at 3:17 AM!
    h_ang = math.radians((3.0 + 17.0 / 60.0) * 30.0 - 90.0)
    m_ang = math.radians(17.0 * 6.0 - 90.0)
    pygame.draw.line(s6, (22, 18, 16), (128, 68), (int(128 + math.cos(h_ang) * 14), int(68 + math.sin(h_ang) * 14)), 3)
    pygame.draw.line(s6, (22, 18, 16), (128, 68), (int(128 + math.cos(m_ang) * 21), int(68 + math.sin(m_ang) * 21)), 2)
    pygame.draw.circle(s6, (148, 32, 32), (128, 68), 3)
    # Hairline crack across clock glass
    pygame.draw.lines(s6, (48, 44, 40), False, [(112, 46), (124, 62), (132, 74), (146, 86)], 1)
    # Wooden hallway console table
    pygame.draw.rect(s6, hi_wood, (36, 164, 184, 12), border_radius=2)
    pygame.draw.rect(s6, wood_col, (44, 176, 168, 20))
    pygame.draw.line(s6, dark_wood, (128, 178), (128, 194), 2)
    pygame.draw.rect(s6, dark_wood, (48, 196, 12, 52))
    pygame.draw.rect(s6, dark_wood, (196, 196, 12, 52))
    pygame.draw.circle(s6, (146, 118, 62), (88, 186), 4)
    pygame.draw.circle(s6, (146, 118, 62), (168, 186), 4)
    # Dim amber bedside lamp + dusty ceramic vase
    pygame.draw.rect(s6, (116, 88, 46), (76, 144, 16, 20), border_radius=3)
    pygame.draw.polygon(s6, (242, 200, 126), [(60, 144), (108, 144), (98, 112), (70, 112)])
    pygame.draw.polygon(s6, (152, 120, 66), [(60, 144), (108, 144), (98, 112), (70, 112)], 1)
    pygame.draw.ellipse(s6, (56, 72, 82), (164, 136, 28, 30))
    pygame.draw.ellipse(s6, (82, 98, 108), (169, 141, 10, 12))
    pygame.draw.line(s6, (44, 64, 42), (178, 136), (171, 114), 3)
    pygame.draw.line(s6, (44, 64, 42), (178, 136), (186, 118), 3)
    pygame.draw.circle(s6, (52, 74, 46), (170, 113), 5)
    pygame.draw.circle(s6, (60, 82, 52), (186, 117), 4)

    # 10: Runic Ghost Portal Wall (solid in Real World, dissolves into cyan portal in Otherworld!)
    s10 = _draw_base_wall(
        (max(18, w_base[0] - 42), max(22, w_base[1] - 32), min(255, w_base[2] - 8)),
        (max(12, w_stripe[0] - 36), max(16, w_stripe[1] - 28), min(255, w_stripe[2] - 6)),
        (78, 128, 146),
        seed + 91,
    )
    # Recessed dark runic doorway frame + glowing cyan-violet cracks & Third-Eye diamond sigil
    pygame.draw.rect(s10, (16, 28, 42), (34, 24, 188, 220), border_radius=6)
    pygame.draw.rect(s10, (62, 188, 218), (34, 24, 188, 220), 3, border_radius=6)
    pygame.draw.rect(s10, (132, 92, 238), (44, 34, 168, 200), 1, border_radius=4)
    # Glowing fracture veins radiating outward
    for pts_c in (
        [(128, 72), (108, 46), (88, 26)],
        [(128, 72), (154, 48), (176, 26)],
        [(128, 178), (94, 206), (62, 238)],
        [(128, 178), (162, 202), (192, 238)],
        [(74, 126), (44, 118), (22, 108)],
        [(182, 126), (212, 134), (234, 146)],
    ):
        pygame.draw.lines(s10, (98, 238, 255), False, pts_c, 2)
    # Center glowing Third-Eye diamond sigil
    sig_pts = [(128, 76), (178, 126), (128, 176), (78, 126)]
    pygame.draw.polygon(s10, (32, 68, 92), sig_pts)
    pygame.draw.polygon(s10, (116, 248, 255), sig_pts, 3)
    pygame.draw.ellipse(s10, (18, 36, 54), (96, 108, 64, 36))
    pygame.draw.ellipse(s10, (158, 252, 255), (96, 108, 64, 36), 2)
    pygame.draw.circle(s10, (164, 96, 255), (128, 126), 12)
    pygame.draw.circle(s10, (242, 255, 255), (128, 126), 5)
    # Subtle side rune marks
    for ry_m in (58, 96, 156, 194):
        pygame.draw.line(s10, (92, 224, 248), (18, ry_m), (28, ry_m), 2)
        pygame.draw.line(s10, (92, 224, 248), (228, ry_m), (238, ry_m), 2)

    arrs = [_surf_to_rgb_u8(s) for s in (s1, s2, s3, s4, s5, s6, s7, s8, s9, s10)]
    atlas = np.empty((11 * TEX_SIZE, TEX_SIZE, 3), dtype=np.uint8)
    atlas[0:TEX_SIZE] = arrs[0]
    for i, a in enumerate(arrs, start=1):
        atlas[i * TEX_SIZE:(i + 1) * TEX_SIZE] = a
    return np.ascontiguousarray(atlas)


def _build_otherworld_walls(theme_walls: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Pre-bake eerie Otherworld wall atlas with hidden UV/blood horror graffiti revealed on Blink/Wink."""
    if not pygame.font.get_init():
        pygame.font.init()
    f_big = pygame.font.SysFont("consola,arial", 46, bold=True)
    f_med = pygame.font.SysFont("consola,arial", 28, bold=True)
    f_sm = pygame.font.SysFont("consola,arial", 22, bold=True)
    out: Dict[str, np.ndarray] = {}
    for theme, atlas in theme_walls.items():
        ow = atlas.astype(np.float32).copy()
        ow[:, :, 0] *= 0.74
        ow[:, :, 1] *= 0.92
        ow[:, :, 2] = np.minimum(255.0, ow[:, :, 2] * 1.12)
        ow_u8 = np.clip(ow, 0, 255).astype(np.uint8)

        def _edit_tile(idx: int, draw_fn) -> None:
            y0, y1 = idx * TEX_SIZE, (idx + 1) * TEX_SIZE
            surf = pygame.surfarray.make_surface(np.swapaxes(ow_u8[y0:y1], 0, 1)).convert_alpha()
            draw_fn(surf)
            ow_u8[y0:y1] = _surf_to_rgb_u8(surf)

        def _t1(s: pygame.Surface) -> None:
            t = f_big.render("03:17", True, (255, 62, 86))
            s.blit(t, (TEX_SIZE // 2 - t.get_width() // 2, 54))
            # Jagged 3-claw gouge streaks
            for dx_c in (-18, 0, 18):
                pygame.draw.line(s, (238, 48, 72), (110 + dx_c, 126), (146 + dx_c, 212), 4)
            # Weeping UV eye sketch
            pygame.draw.ellipse(s, (112, 248, 255), (174, 24, 58, 26), 2)
            pygame.draw.circle(s, (112, 248, 255), (203, 37), 6)
            pygame.draw.line(s, (255, 68, 92), (203, 50), (203, 76), 2)

        def _t2(s: pygame.Surface) -> None:
            # Crimson handprint smudges on window glass
            for hx, hy in ((94, 96), (156, 118)):
                pygame.draw.circle(s, (218, 38, 52), (hx, hy), 10)
                for fx_o, fy_o in ((-8, -14), (-3, -17), (3, -17), (8, -13), (12, -4)):
                    pygame.draw.line(s, (226, 44, 58), (hx + fx_o // 2, hy - 4), (hx + fx_o, hy + fy_o), 3)
            t = f_sm.render("DUNG CHOP", True, (116, 248, 255))
            s.blit(t, (TEX_SIZE // 2 - t.get_width() // 2, 188))

        def _t4(s: pygame.Surface) -> None:
            t = f_med.render("NHAY 1 MAT", True, (112, 248, 255))
            s.blit(t, (TEX_SIZE // 2 - t.get_width() // 2, 12))
            pygame.draw.line(s, (112, 248, 255), (56, 86), (200, 86), 2)
            pygame.draw.line(s, (168, 96, 255), (56, 174), (200, 174), 2)

        def _t5(s: pygame.Surface) -> None:
            # Two glowing crimson eyes staring out of the dark gothic painting frame
            pygame.draw.circle(s, (255, 42, 54), (86, 98), 7)
            pygame.draw.circle(s, (255, 224, 212), (86, 98), 2)
            pygame.draw.circle(s, (255, 42, 54), (118, 98), 7)
            pygame.draw.circle(s, (255, 224, 212), (118, 98), 2)
            t = f_med.render("SAU LUNG!", True, (255, 68, 86))
            s.blit(t, (TEX_SIZE // 2 - t.get_width() // 2, 176))

        def _t6(s: pygame.Surface) -> None:
            for dx_d in (-12, 0, 14):
                pygame.draw.line(s, (226, 36, 52), (128 + dx_d, 68), (128 + dx_d, 108 + abs(dx_d) * 2), 3)
            t = f_sm.render("XUYEN TUONG", True, (112, 248, 255))
            s.blit(t, (TEX_SIZE // 2 - t.get_width() // 2, 206))

        _edit_tile(1, _t1)
        _edit_tile(2, _t2)
        _edit_tile(4, _t4)
        _edit_tile(5, _t5)
        _edit_tile(6, _t6)
        out[theme] = np.ascontiguousarray(ow_u8)
    return out


def _build_all_theme_walls() -> Dict[str, np.ndarray]:
    """Build 3 eerie 3:17 AM abandoned containment hotel themes."""
    return {
        "containment": _build_theme_walls(
            w_base=(116, 108, 94), w_stripe=(104, 96, 84), trim_col=(142, 136, 124),
            curtain_col=(72, 28, 30), wood_col=(74, 48, 30), door_col=(62, 38, 24), seed=173,
        ),
        "lab": _build_theme_walls(
            w_base=(84, 98, 104), w_stripe=(74, 88, 94), trim_col=(128, 134, 136),
            curtain_col=(32, 46, 68), wood_col=(62, 48, 38), door_col=(52, 40, 32), seed=273,
        ),
        "bunker": _build_theme_walls(
            w_base=(98, 82, 78), w_stripe=(86, 70, 66), trim_col=(120, 110, 102),
            curtain_col=(68, 22, 26), wood_col=(58, 36, 26), door_col=(48, 28, 22), seed=373,
        ),
    }


def _build_floor_ceil_textures() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build dark aged 256x256 hardwood floors, stained ceilings & worn 512x512 rugs."""
    rng = np.random.default_rng(731)
    yy, xx = np.mgrid[0:TEX_SIZE, 0:TEX_SIZE]
    yy_f = yy.astype(np.float32)
    xx_f = xx.astype(np.float32)
    ry, rx = np.mgrid[0:RUG_SIZE, 0:RUG_SIZE].astype(np.float32)
    floors: Dict[str, np.ndarray] = {}
    ceils: Dict[str, np.ndarray] = {}
    rugs: Dict[str, np.ndarray] = {}

    palettes = {
        "containment": ((84, 58, 38), (70, 48, 30), (74, 70, 64), (196, 174, 132), (82, 26, 28), (138, 112, 68)),
        "lab": ((72, 56, 44), (60, 46, 36), (64, 72, 76), (174, 194, 206), (30, 44, 68), (122, 134, 146)),
        "bunker": ((66, 42, 28), (54, 34, 22), (68, 58, 56), (186, 132, 98), (74, 22, 24), (132, 98, 60)),
    }
    for theme, (wood_a, wood_b, c_base, light_rgb, rug_main, rug_gold) in palettes.items():
        # Hardwood plank floorboards (staggered planks with soft organic wood grain & anti-aliased seams)
        plank_h = 64
        row_id = yy // plank_h
        x_shift = (row_id % 2) * 128
        plank_id = ((xx + x_shift) // 256) + row_id * 3
        alt = (plank_id % 2) == 0
        fl = np.empty((TEX_SIZE, TEX_SIZE, 3), dtype=np.float32)
        for ch in range(3):
            fl[:, :, ch] = np.where(alt, wood_a[ch], wood_b[ch])
        # Subtle smooth wood grain waves
        grain = np.sin(yy_f * 0.34 + np.sin(xx_f * 0.042 + row_id * 1.7) * 2.1) * 5.2
        fl += grain[:, :, None] + rng.normal(0.0, 1.3, (TEX_SIZE, TEX_SIZE, 1)).astype(np.float32)
        # Soft anti-aliased plank groove seams (no harsh 1px black speckles at distance!)
        seam_y = np.minimum(yy % plank_h, plank_h - (yy % plank_h)).astype(np.float32)
        seam_x = np.minimum((xx + x_shift) % 256, 256 - ((xx + x_shift) % 256)).astype(np.float32)
        gy_s = np.clip(seam_y / 3.0, 0.0, 1.0)
        gx_s = np.clip(seam_x / 3.0, 0.0, 1.0)
        seam_mul = 0.72 + 0.28 * np.minimum(gy_s, gx_s)
        fl *= seam_mul[:, :, None]
        fl_u8 = np.clip(fl, 0, 255).astype(np.uint8)
        floors[theme] = np.ascontiguousarray(cv2.GaussianBlur(fl_u8, (3, 3), 0.55))

        # Smooth painted drywall ceiling + anti-aliased frosted glass dome lamp w/ soft satin brass bezel
        cl = np.full((TEX_SIZE, TEX_SIZE, 3), c_base, dtype=np.float32)
        cl += rng.normal(0.0, 0.85, (TEX_SIZE, TEX_SIZE, 1)).astype(np.float32)
        dist_l = np.hypot((xx_f - 128.0) / 104.0, (yy_f - 128.0) / 104.0)
        halo = (np.clip(1.0 - dist_l * 0.80, 0.0, 1.0) ** 1.6)[:, :, None] * 0.36
        cl = cl * (1.0 - halo) + np.array(light_rgb, dtype=np.float32) * halo
        # Smooth frosted dome glow
        dome_w = np.clip((0.25 - dist_l) / 0.038, 0.0, 1.0)[:, :, None]
        dome_bright = (0.94 + 0.08 * np.clip(1.0 - dist_l / 0.25, 0.0, 1.0))[:, :, None]
        cl = cl * (1.0 - dome_w) + np.clip(np.array(light_rgb, dtype=np.float32) * dome_bright, 0, 255) * dome_w
        # Smooth soft satin-brass bezel ring (never breaks into dotted fragments!)
        rim_w = (np.exp(-((dist_l - 0.265) / 0.032) ** 2) * 0.58)[:, :, None]
        cl = cl * (1.0 - rim_w) + np.array([156.0, 142.0, 120.0], dtype=np.float32) * rim_w
        cl_u8 = np.clip(cl, 0, 255).astype(np.uint8)
        ceils[theme] = np.ascontiguousarray(cv2.GaussianBlur(cl_u8, (3, 3), 0.6))

        # Ultra-crisp 512x512 ornate woven residential center rug
        rs = pygame.Surface((RUG_SIZE, RUG_SIZE))
        rug_dark = tuple(max(0, c - 26) for c in rug_main)
        rug_gold_soft = tuple(max(0, c - 28) for c in rug_gold)
        rs.fill(rug_main)
        # Layered classic borders
        pygame.draw.rect(rs, rug_gold, (22, 22, RUG_SIZE - 44, RUG_SIZE - 44), 14)
        pygame.draw.rect(rs, rug_dark, (50, 50, RUG_SIZE - 100, RUG_SIZE - 100))
        pygame.draw.rect(rs, rug_gold_soft, (60, 60, RUG_SIZE - 120, RUG_SIZE - 120), 6)
        pygame.draw.rect(rs, rug_main, (80, 80, RUG_SIZE - 160, RUG_SIZE - 160))
        pygame.draw.rect(rs, rug_gold, (84, 84, RUG_SIZE - 168, RUG_SIZE - 168), 4)
        # Subtle corner diamond accents
        for cpx, cpy in ((116, 116), (RUG_SIZE - 116, 116), (116, RUG_SIZE - 116), (RUG_SIZE - 116, RUG_SIZE - 116)):
            pygame.draw.polygon(rs, rug_gold_soft, [(cpx, cpy - 18), (cpx + 18, cpy), (cpx, cpy + 18), (cpx - 18, cpy)], 4)
            pygame.draw.circle(rs, rug_gold, (cpx, cpy), 5)
        # Central diamond medallion & rosette
        c_mid = RUG_SIZE // 2
        pygame.draw.polygon(rs, rug_gold, [(c_mid, c_mid - 116), (c_mid + 116, c_mid), (c_mid, c_mid + 116), (c_mid - 116, c_mid)], 10)
        pygame.draw.polygon(rs, rug_dark, [(c_mid, c_mid - 88), (c_mid + 88, c_mid), (c_mid, c_mid + 88), (c_mid - 88, c_mid)])
        pygame.draw.polygon(rs, rug_gold_soft, [(c_mid, c_mid - 64), (c_mid + 64, c_mid), (c_mid, c_mid + 64), (c_mid - 64, c_mid)], 6)
        pygame.draw.circle(rs, rug_gold, (c_mid, c_mid), 30, 6)
        pygame.draw.circle(rs, rug_gold_soft, (c_mid, c_mid), 12)
        # Subtle woven fiber cross-hatch texture
        weave = (np.sin(rx * 0.95) * np.cos(ry * 0.95) * 3.2)[:, :, None]
        r_arr = _surf_to_rgb(rs) + weave + rng.normal(0.0, 2.0, (RUG_SIZE, RUG_SIZE, 1)).astype(np.float32)
        r_u8 = np.clip(r_arr, 0, 255).astype(np.uint8)
        rugs[theme] = np.ascontiguousarray(cv2.GaussianBlur(r_u8, (3, 3), 0.55))

    return floors, ceils, rugs


_POSE_EYES_UV: Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...] = (
    # ((left_eye_u, left_eye_v), (right_eye_u, right_eye_v)) matching ix=90+head_dx, iy=44+head_dy
    ((75.0 / 180.0, 42.0 / 280.0), (99.0 / 180.0, 45.0 / 280.0)),    # pose 0: looming idle (head -4, 0)
    ((84.0 / 180.0, 44.0 / 280.0), (108.0 / 180.0, 47.0 / 280.0)),   # pose 1: stride left forward (+5, +2)
    ((74.0 / 180.0, 44.0 / 280.0), (98.0 / 180.0, 47.0 / 280.0)),    # pose 2: stride right forward (-5, +2)
    ((81.0 / 180.0, 53.0 / 280.0), (105.0 / 180.0, 56.0 / 280.0)),   # pose 3: low hunched prowl (+2, +11)
    ((79.0 / 180.0, 47.0 / 280.0), (103.0 / 180.0, 50.0 / 280.0)),   # pose 4: neck-snap reach (0, +5)
    ((93.0 / 180.0, 40.0 / 280.0), (117.0 / 180.0, 43.0 / 280.0)),   # pose 5: psychic head-twist (+14, -2)
)


def _build_scp173_sprite(pose_idx: int, shadow: bool = False) -> pygame.Surface:
    """Create a sculpted, grounded, menacing SCP-173 concrete horror statue sprite (6 poses)."""
    w, h = 180, 280
    rng = np.random.default_rng((2730 if shadow else 1730) + pose_idx * 97)
    arr = np.zeros((h, w, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ox = w * 0.5
    p = pose_idx % 6

    # Grounded pose presets: (head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes)
    if p == 0:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = -4.0, 0.0, -0.08, 0.0, -0.03, 12, False
    elif p == 1:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = 5.0, 2.0, 0.08, 2.0, 0.04, 12, False
    elif p == 2:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = -5.0, 2.0, -0.08, 2.0, -0.04, 12, False
    elif p == 3:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = 2.0, 11.0, 0.16, 10.0, 0.06, 13, False
    elif p == 4:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = 0.0, 5.0, 0.04, 6.0, 0.02, 16, True
    else:
        head_dx, head_dy, head_tilt, body_drop, torso_tilt, mouth_ry, flare_eyes = 14.0, -2.0, 0.28, 3.0, 0.08, 17, True

    def _blob(cx: float, cy: float, rx: float, ry: float, base_rgb=(176, 166, 150), tilt: float = 0.0) -> np.ndarray:
        ct, st = math.cos(tilt), math.sin(tilt)
        dx = xx - cx
        dy = yy - cy
        lx = (dx * ct + dy * st) / max(1.0, rx)
        ly = (-dx * st + dy * ct) / max(1.0, ry)
        r2 = lx * lx + ly * ly
        mask = r2 <= 1.0
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        lit = np.clip(0.32 + 0.58 * nz - 0.28 * lx - 0.22 * ly, 0.14, 1.08)
        for c in range(3):
            arr[:, :, c] = np.where(mask, base_rgb[c] * lit, arr[:, :, c])
        arr[:, :, 3] = np.where(mask, 255.0, arr[:, :, 3])
        return mask

    def _limb(x1: float, y1: float, x2: float, y2: float, r1: float, r2: float, base_rgb=(162, 152, 138)) -> None:
        vx, vy = x2 - x1, y2 - y1
        ln2 = max(1.0, vx * vx + vy * vy)
        t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / ln2, 0.0, 1.0)
        px = x1 + vx * t
        py = y1 + vy * t
        rad = r1 + (r2 - r1) * t
        d = np.hypot(xx - px, yy - py)
        mask = d <= rad
        nz = np.sqrt(np.clip(1.0 - (d / np.maximum(1.0, rad)) ** 2, 0.0, 1.0))
        side = (xx - px) / np.maximum(1.0, rad)
        lit = np.clip(0.28 + 0.62 * nz - 0.28 * side, 0.14, 1.05)
        for c in range(3):
            arr[:, :, c] = np.where(mask, base_rgb[c] * lit, arr[:, :, c])
        arr[:, :, 3] = np.where(mask, 255.0, arr[:, :, 3])

    bd = body_drop
    # Heavy grounded concrete legs with real depth stride (foreground brighter/lower, trailing darker/higher)
    if p == 0:
        _limb(ox - 18, 156, ox - 22, 250, 16, 13, (152, 142, 130))
        _limb(ox + 18, 156, ox + 20, 244, 15, 12, (134, 124, 112))
        _blob(ox - 26, 254, 18, 9, (128, 118, 108))
        _blob(ox + 24, 248, 16, 8, (112, 102, 92))
    elif p == 1:
        # Left leg forward, right leg trailing behind
        _limb(ox + 18, 156 + bd, ox + 28, 240, 14, 11, (124, 114, 104))
        _blob(ox + 32, 244, 15, 8, (104, 96, 86))
        _limb(ox - 18, 156 + bd, ox - 24, 254, 17, 14, (158, 148, 136))
        _blob(ox - 28, 258, 19, 9, (132, 122, 112))
    elif p == 2:
        # Right leg forward, left leg trailing behind
        _limb(ox - 18, 156 + bd, ox - 28, 240, 14, 11, (124, 114, 104))
        _blob(ox - 32, 244, 15, 8, (104, 96, 86))
        _limb(ox + 18, 156 + bd, ox + 24, 254, 17, 14, (158, 148, 136))
        _blob(ox + 28, 258, 19, 9, (132, 122, 112))
    elif p == 3:
        _limb(ox - 18, 156 + bd, ox - 30, 250, 16, 13, (148, 138, 126))
        _limb(ox + 18, 156 + bd, ox + 30, 250, 16, 13, (148, 138, 126))
        _blob(ox - 34, 254, 18, 9, (122, 112, 102))
        _blob(ox + 34, 254, 18, 9, (122, 112, 102))
    elif p == 4:
        _limb(ox - 18, 156 + bd, ox - 32, 252, 17, 13, (152, 142, 130))
        _limb(ox + 18, 156 + bd, ox + 32, 252, 17, 13, (152, 142, 130))
        _blob(ox - 36, 256, 19, 9, (126, 116, 106))
        _blob(ox + 36, 256, 19, 9, (126, 116, 106))
    else:
        _limb(ox - 18, 156 + bd, ox - 26, 250, 16, 13, (146, 136, 124))
        _limb(ox + 18, 156 + bd, ox + 26, 250, 16, 13, (146, 136, 124))
        _blob(ox - 30, 254, 18, 9, (120, 110, 100))
        _blob(ox + 30, 254, 18, 9, (120, 110, 100))

    # Hunched bulbous twisted concrete torso & pelvis
    _blob(ox, 152 + bd, 28, 22, (138, 128, 116))
    _blob(ox + head_dx * 0.22, 114 + bd, 34, 46, (166, 156, 140), tilt=torso_tilt)
    _blob(ox + head_dx * 0.32, 86 + bd, 30, 18, (152, 140, 126))

    # Grounded menacing arms (all chest/waist/throat level — zero cheerleader arms above head!)
    if p == 0:
        # Looming idle: heavy arms hung bent at waist/chest level
        _limb(ox - 28, 96, ox - 48, 124, 11, 8, (152, 142, 128))
        _limb(ox - 48, 124, ox - 40, 162, 8, 6, (144, 134, 120))
        _limb(ox + 28, 96, ox + 50, 118, 11, 8, (152, 142, 128))
        _limb(ox + 50, 118, ox + 38, 154, 8, 6, (144, 134, 120))
        hands = [(ox - 40, 162, 1.0), (ox + 38, 154, 1.0)]
    elif p == 1:
        # Predator stride left forward: right claw reaching forward/inward at chest-neck, left back low
        _limb(ox - 28, 96 + bd, ox - 48, 122 + bd, 10, 7, (134, 124, 112))
        _limb(ox - 48, 122 + bd, ox - 52, 162 + bd, 7, 5, (124, 114, 102))
        _limb(ox + 28, 96 + bd, ox + 50, 108 + bd, 12, 9, (162, 152, 138))
        _limb(ox + 50, 108 + bd, ox + 26, 126 + bd, 9, 7, (154, 144, 130))
        hands = [(ox - 52, 162 + bd, 1.0), (ox + 26, 126 + bd, 0.8)]
    elif p == 2:
        # Predator stride right forward: mirror of pose 1
        _limb(ox + 28, 96 + bd, ox + 48, 122 + bd, 10, 7, (134, 124, 112))
        _limb(ox + 48, 122 + bd, ox + 52, 162 + bd, 7, 5, (124, 114, 102))
        _limb(ox - 28, 96 + bd, ox - 50, 108 + bd, 12, 9, (162, 152, 138))
        _limb(ox - 50, 108 + bd, ox - 26, 126 + bd, 9, 7, (154, 144, 130))
        hands = [(ox + 52, 162 + bd, 1.0), (ox - 26, 126 + bd, 0.8)]
    elif p == 3:
        # Low hunched prowl: both arms slung forward-low like a stalking predator
        _limb(ox - 28, 98 + bd, ox - 56, 124 + bd, 11, 8, (152, 142, 128))
        _limb(ox - 56, 124 + bd, ox - 40, 166 + bd, 8, 6, (144, 134, 120))
        _limb(ox + 28, 98 + bd, ox + 56, 124 + bd, 11, 8, (152, 142, 128))
        _limb(ox + 56, 124 + bd, ox + 40, 166 + bd, 8, 6, (144, 134, 120))
        hands = [(ox - 40, 166 + bd, 1.0), (ox + 40, 166 + bd, 1.0)]
    elif p == 4:
        # Neck-snap reach / lunge: BOTH forearms curling straight inward toward viewer's throat!
        _limb(ox - 28, 96 + bd, ox - 54, 102 + bd, 12, 9, (162, 152, 138))
        _limb(ox - 54, 102 + bd, ox - 26, 92 + bd, 9, 7, (154, 144, 130))
        _limb(ox + 28, 96 + bd, ox + 54, 102 + bd, 12, 9, (162, 152, 138))
        _limb(ox + 54, 102 + bd, ox + 26, 92 + bd, 9, 7, (154, 144, 130))
        hands = [(ox - 26, 92 + bd, -0.7), (ox + 26, 92 + bd, -0.7)]
    else:
        # Psychic dread / head-twist coil: rigid twisted arms at elbow/chest height
        _limb(ox - 28, 94 + bd, ox - 62, 102 + bd, 11, 8, (154, 144, 130))
        _limb(ox - 62, 102 + bd, ox - 54, 146 + bd, 8, 6, (146, 136, 122))
        _limb(ox + 28, 94 + bd, ox + 62, 102 + bd, 11, 8, (154, 144, 130))
        _limb(ox + 62, 102 + bd, ox + 54, 146 + bd, 8, 6, (146, 136, 122))
        hands = [(ox - 54, 146 + bd, 1.0), (ox + 54, 146 + bd, 1.0)]

    # Thick short concrete neck
    _limb(ox + head_dx * 0.4, 78 + bd, ox + head_dx * 0.85, 58 + bd * 0.5, 14, 12, (132, 122, 110))

    # Oversized tilted sculpted peanut-skull head
    hx = ox + head_dx
    hy = 44.0 + head_dy
    _blob(hx, hy, 31, 37, (178, 168, 152), tilt=head_tilt)
    _blob(hx - 2, hy + 18, 24, 18, (162, 152, 138))

    # Heavy pitted concrete grit & dark moisture grime across entire opaque silhouette
    alpha_mask = arr[:, :, 3] > 0
    grit = rng.normal(0.0, 12.5, (h, w))
    grime = np.clip((yy - 110.0) / 170.0, 0.0, 0.42) * 85.0
    for c in range(3):
        arr[:, :, c] = np.where(alpha_mask, np.clip(arr[:, :, c] + grit - grime * (0.85 if c < 2 else 1.0), 8, 235), 0)

    rgba = np.clip(arr, 0, 255).astype(np.uint8)
    s = pygame.image.frombuffer(rgba.tobytes(), (w, h), "RGBA").convert_alpha()

    # Soft dark contact shadow under feet
    sh = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.ellipse(sh, (0, 0, 0, 155), (ox - 54, h - 28, 108, 22))
    sh.blit(s, (0, 0))
    s = sh

    dark = (22, 16, 16, 245)
    dried_blood = (108, 16, 18, 230)
    fresh_blood = (148, 22, 24, 210)
    rust = (88, 42, 24, 200)

    # Exposed jagged structural cracks & rusted rebar along chest
    pygame.draw.lines(s, dark, False, [(ox - 12, 86 + bd), (ox - 2, 110 + bd), (ox - 10, 136 + bd), (ox + 4, 158 + bd)], 3)
    pygame.draw.lines(s, rust, False, [(ox + 10, 90 + bd), (ox + 18, 116 + bd), (ox + 8, 144 + bd)], 2)
    pygame.draw.line(s, dried_blood, (ox + 14, 96 + bd), (ox + 11, 162 + bd), 4)
    pygame.draw.line(s, fresh_blood, (ox - 16, 104 + bd), (ox - 18, 152 + bd), 2)
    pygame.draw.line(s, (38, 18, 18, 220), (ox - 20, 102 + bd), (ox + 18, 138 + bd), 2)
    pygame.draw.line(s, (98, 20, 20, 220), (ox + 16, 98 + bd), (ox - 16, 142 + bd), 2)

    # Blood-stained elongated claws
    for cx, cy, dy_dir in hands:
        for fx in (-7, -2, 3, 8):
            pygame.draw.line(s, dark, (cx, cy), (cx + fx, cy + 16 * dy_dir), 3)
            pygame.draw.line(s, dried_blood, (cx + fx * 0.5, cy + 8 * dy_dir), (cx + fx, cy + 18 * dy_dir), 2)

    # Deep abyssal weeping eye sockets & gaping jagged jaw
    ix, iy = int(hx), int(hy)
    pygame.draw.line(s, (42, 14, 16, 230), (ix - 22, iy - 19), (ix + 18, iy - 12), 4)
    pygame.draw.ellipse(s, (10, 6, 8, 255), (ix - 19, iy - 13, 15, 22))
    pygame.draw.ellipse(s, (10, 6, 8, 255), (ix + 5, iy - 10, 15, 23))
    eye_col = (255, 48, 52, 255) if (shadow or flare_eyes) else (220, 196, 186, 255)
    eye_r = 4 if (shadow or flare_eyes) else 2
    pygame.draw.circle(s, eye_col, (ix - 11, iy - 2), eye_r)
    pygame.draw.circle(s, eye_col, (ix + 13, iy + 1), eye_r)
    pygame.draw.line(s, dried_blood, (ix - 12, iy + 8), (ix - 14, iy + 34), 4)
    pygame.draw.line(s, fresh_blood, (ix - 12, iy + 8), (ix - 11, iy + 26), 2)
    pygame.draw.line(s, dried_blood, (ix + 12, iy + 11), (ix + 14, iy + 36), 4)
    pygame.draw.line(s, fresh_blood, (ix + 12, iy + 11), (ix + 10, iy + 28), 2)
    m_h = mouth_ry * 2
    pygame.draw.ellipse(s, (12, 6, 8, 255), (ix - 11, iy + 11, 22, m_h))
    pygame.draw.ellipse(s, (68, 16, 18, 210), (ix - 12, iy + 10, 24, m_h + 2), 2)
    if shadow:
        tint = pygame.Surface((w, h), pygame.SRCALPHA)
        tint.fill((78, 58, 92, 255))
        s.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        pygame.draw.circle(s, (255, 58, 62, 255), (ix - 11, iy - 2), 4)
        pygame.draw.circle(s, (255, 58, 62, 255), (ix + 13, iy + 1), 4)
    return s


def _build_terminal_sprite(state: str) -> pygame.Surface:
    """Create 4 distinct sculpted 3D mission props + emerald relay pillar."""
    w, h = 88, 128
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    if state == "zone":
        # Radiant emerald hologram relay pillar for Tầng 1 Phase 2
        pygame.draw.ellipse(s, (84, 245, 158, 56), (4, 6, 80, 116))
        pygame.draw.ellipse(s, (96, 222, 214, 108), (10, 90, 68, 24), 3)
        pygame.draw.ellipse(s, (104, 236, 162, 185), (18, 96, 52, 14), 2)
        pygame.draw.rect(s, (86, 242, 178, 78), (28, 16, 32, 86), border_radius=8)
        pygame.draw.rect(s, (160, 255, 216, 220), (38, 12, 12, 94), border_radius=5)
        for ry in (28, 48, 68, 86):
            pygame.draw.ellipse(s, (190, 255, 228, 210), (20, ry, 48, 10), 2)
        pygame.draw.circle(s, (226, 255, 242, 255), (44, 14), 9)
        return s

    if state == "active":
        # Hộp Cầu Dao Công Nghiệp: yellow-black hazard stripe, side lever handle, copper coils & amber beacon
        pygame.draw.ellipse(s, (0, 0, 0, 130), (12, 108, 64, 14))
        pygame.draw.ellipse(s, (255, 198, 72, 62), (4, 8, 80, 104))
        pygame.draw.polygon(s, (28, 30, 32), [(16, 114), (72, 114), (64, 96), (24, 96)])
        # Weathered steel breaker cabinet
        pygame.draw.rect(s, (48, 52, 56), (20, 32, 48, 70), border_radius=5)
        pygame.draw.rect(s, (132, 136, 140), (20, 32, 48, 70), 2, border_radius=5)
        # Diagonal yellow-black hazard stripe across top header
        pygame.draw.rect(s, (238, 186, 48), (22, 34, 44, 12), border_radius=2)
        for hx in (22, 34, 46, 58):
            pygame.draw.polygon(s, (24, 24, 24), [(hx, 46), (hx + 6, 46), (hx + 10, 34), (hx + 4, 34)])
        # Exposed copper coils inside recessed bay
        pygame.draw.rect(s, (20, 22, 24), (26, 50, 34, 32), border_radius=3)
        for cx_c in (32, 42, 52):
            pygame.draw.rect(s, (196, 118, 56), (cx_c, 54, 6, 24), border_radius=2)
            pygame.draw.line(s, (255, 224, 126), (cx_c + 1, 56), (cx_c + 5, 56), 2)
        # Heavy mechanical pull-lever handle on right side
        pygame.draw.rect(s, (168, 174, 180), (68, 56, 8, 8))
        pygame.draw.line(s, (198, 204, 210), (74, 60), (80, 42), 4)
        pygame.draw.circle(s, (238, 62, 54), (80, 40), 6)
        # Amber warning lamp on top
        pygame.draw.rect(s, (62, 66, 70), (38, 24, 12, 8))
        pygame.draw.circle(s, (255, 204, 72), (44, 18), 9)
        pygame.draw.circle(s, (255, 248, 210), (44, 18), 4)
        return s

    if state == "cyan":
        # Máy Radio Cầu Cứu: glowing cyan oscilloscope sine wave, dials, speaker slats, tall whip antenna
        pygame.draw.ellipse(s, (0, 0, 0, 126), (12, 108, 64, 14))
        pygame.draw.ellipse(s, (72, 232, 224, 68), (4, 10, 80, 102))
        pygame.draw.polygon(s, (22, 30, 36), [(16, 114), (72, 114), (66, 98), (22, 98)])
        # Tall whip antenna with pulsing cyan tip
        pygame.draw.line(s, (148, 168, 176), (58, 42), (66, 6), 3)
        pygame.draw.circle(s, (112, 252, 246), (66, 6), 6)
        pygame.draw.circle(s, (255, 255, 255), (66, 6), 3)
        # Rugged transceiver box
        pygame.draw.rect(s, (28, 44, 52), (18, 38, 52, 64), border_radius=6)
        pygame.draw.rect(s, (96, 222, 214), (18, 38, 52, 64), 2, border_radius=6)
        # Glowing oscilloscope screen with sine waveform
        pygame.draw.rect(s, (10, 28, 34), (24, 44, 40, 22), border_radius=3)
        pygame.draw.rect(s, (96, 222, 214), (24, 44, 40, 22), 1, border_radius=3)
        pts_w = [(26 + i * 3, 55 + int(math.sin(i * 0.9) * 6)) for i in range(13)]
        pygame.draw.lines(s, (162, 255, 248), False, pts_w, 2)
        # Speaker grille slats + tuning dials
        for sy_s in (74, 80, 86, 92):
            pygame.draw.line(s, (18, 28, 32), (24, sy_s), (46, sy_s), 2)
        pygame.draw.circle(s, (142, 232, 226), (56, 76), 5)
        pygame.draw.circle(s, (142, 232, 226), (56, 90), 5)
        pygame.draw.circle(s, (20, 32, 38), (56, 76), 2)
        pygame.draw.circle(s, (20, 32, 38), (56, 90), 2)
        return s

    if state == "fuse":
        # Cầu chì thủy tinh công nghiệp phát sáng hổ phách
        pygame.draw.ellipse(s, (0, 0, 0, 120), (16, 108, 56, 14))
        pygame.draw.ellipse(s, (255, 198, 72, 66), (8, 12, 72, 98))
        pygame.draw.polygon(s, (34, 30, 26), [(22, 112), (66, 112), (58, 94), (30, 94)])
        pygame.draw.rect(s, (56, 52, 46), (28, 36, 32, 62), border_radius=6)
        pygame.draw.rect(s, (238, 188, 76), (28, 36, 32, 62), 2, border_radius=6)
        # Glass cartridge & glowing filament
        pygame.draw.rect(s, (28, 20, 12), (34, 46, 20, 42), border_radius=5)
        pygame.draw.rect(s, (255, 212, 92), (37, 49, 14, 36), border_radius=4)
        pygame.draw.rect(s, (255, 250, 214), (42, 52, 4, 30), border_radius=2)
        pygame.draw.rect(s, (168, 174, 182), (33, 44, 22, 6), border_radius=2)
        pygame.draw.rect(s, (168, 174, 182), (33, 84, 22, 6), border_radius=2)
        pygame.draw.circle(s, (255, 218, 106), (44, 18), 9)
        pygame.draw.circle(s, (255, 255, 240), (44, 18), 4)
        return s

    if state == "fuse_panel":
        # Tủ điện trung tâm lắp 3 cầu chì
        pygame.draw.ellipse(s, (0, 0, 0, 138), (10, 108, 68, 16))
        pygame.draw.ellipse(s, (255, 184, 62, 74), (2, 4, 84, 110))
        pygame.draw.rect(s, (36, 40, 46), (14, 22, 60, 90), border_radius=6)
        pygame.draw.rect(s, (242, 182, 68), (14, 22, 60, 90), 2, border_radius=6)
        pygame.draw.rect(s, (18, 22, 26), (22, 34, 44, 52), border_radius=4)
        # 3 fuse slot bays
        for slot_x in (26, 40, 54):
            pygame.draw.rect(s, (56, 44, 24), (slot_x, 42, 8, 36), border_radius=2)
            pygame.draw.rect(s, (255, 206, 86), (slot_x + 1, 44, 6, 32), 1, border_radius=2)
        pygame.draw.rect(s, (242, 182, 68), (22, 92, 44, 6), border_radius=2)
        pygame.draw.circle(s, (255, 204, 78), (44, 13), 10)
        pygame.draw.circle(s, (255, 252, 228), (44, 13), 4)
        return s

    if state == "phantom":
        # Bảng quét võng mạc ảo ảnh mờ — hiện rõ khi chớp mắt!
        pygame.draw.ellipse(s, (164, 118, 255, 42), (8, 12, 72, 98))
        pygame.draw.rect(s, (52, 38, 78, 155), (24, 30, 40, 70), border_radius=8)
        pygame.draw.rect(s, (148, 212, 255, 175), (24, 30, 40, 70), 2, border_radius=8)
        pygame.draw.circle(s, (148, 212, 255, 165), (44, 54), 14, 2)
        pygame.draw.circle(s, (218, 148, 255, 190), (44, 54), 6, 1)
        pygame.draw.line(s, (186, 228, 255, 155), (26, 54), (62, 54), 1)
        pygame.draw.circle(s, (182, 232, 255, 175), (44, 16), 7)
        return s

    if state == "pickup_battery":
        pygame.draw.ellipse(s, (104, 242, 156, 84), (16, 40, 56, 58))
        pygame.draw.rect(s, (34, 48, 38), (28, 52, 32, 42), border_radius=5)
        pygame.draw.rect(s, (112, 248, 164), (28, 52, 32, 42), 2, border_radius=5)
        pygame.draw.rect(s, (164, 178, 170), (36, 46, 16, 6), border_radius=2)
        pygame.draw.polygon(s, (248, 238, 118), [(46, 58), (37, 74), (44, 74), (41, 88), (51, 70), (44, 70)])
        return s

    if state == "pickup_flash":
        pygame.draw.ellipse(s, (96, 238, 255, 88), (16, 40, 56, 58))
        pygame.draw.rect(s, (24, 42, 52), (26, 54, 36, 38), border_radius=6)
        pygame.draw.rect(s, (112, 248, 255), (26, 54, 36, 38), 2, border_radius=6)
        pygame.draw.circle(s, (224, 252, 255), (44, 73), 10)
        pygame.draw.circle(s, (96, 224, 255), (44, 73), 10, 2)
        pygame.draw.circle(s, (255, 255, 255), (44, 73), 4)
        return s

    if state == "pickup_adrenaline":
        pygame.draw.ellipse(s, (84, 245, 162, 82), (18, 38, 52, 60))
        pygame.draw.rect(s, (28, 52, 44), (34, 46, 20, 46), border_radius=8)
        pygame.draw.rect(s, (104, 248, 174), (34, 46, 20, 46), 2, border_radius=8)
        pygame.draw.rect(s, (162, 255, 208), (38, 58, 12, 26), border_radius=4)
        pygame.draw.line(s, (220, 236, 228), (44, 36), (44, 46), 3)
        return s

    if state == "retina":
        # Trạm Quét Võng Mạc: dark-violet optical biometric tower with iris lens & crosshair rings
        pygame.draw.ellipse(s, (0, 0, 0, 126), (14, 108, 60, 14))
        pygame.draw.ellipse(s, (198, 92, 255, 74), (4, 8, 80, 104))
        pygame.draw.polygon(s, (26, 20, 34), [(18, 114), (70, 114), (60, 96), (28, 96)])
        pygame.draw.rect(s, (44, 28, 62), (24, 30, 40, 70), border_radius=8)
        pygame.draw.rect(s, (214, 118, 255), (24, 30, 40, 70), 2, border_radius=8)
        # Optical lens housing with concentric biometric rings
        pygame.draw.circle(s, (22, 10, 34), (44, 54), 16)
        pygame.draw.circle(s, (218, 122, 255), (44, 54), 16, 2)
        pygame.draw.circle(s, (242, 178, 255), (44, 54), 10, 1)
        pygame.draw.circle(s, (255, 104, 232), (44, 54), 5)
        pygame.draw.circle(s, (255, 255, 255), (44, 54), 2)
        pygame.draw.line(s, (238, 172, 255), (26, 54), (36, 54), 1)
        pygame.draw.line(s, (238, 172, 255), (52, 54), (62, 54), 1)
        pygame.draw.rect(s, (214, 118, 255), (34, 82, 20, 5), border_radius=2)
        pygame.draw.rect(s, (72, 56, 88), (40, 18, 8, 12))
        pygame.draw.circle(s, (236, 162, 255), (44, 15), 9)
        pygame.draw.circle(s, (255, 255, 255), (44, 15), 4)
        return s

    if state == "reactor":
        # Hộp Khóa Khẩn Cấp Báo Động Đỏ: cracked glass box, crimson valve wheel & strobe dome
        pygame.draw.ellipse(s, (0, 0, 0, 132), (12, 108, 64, 14))
        pygame.draw.ellipse(s, (255, 62, 48, 72), (4, 8, 80, 104))
        pygame.draw.polygon(s, (30, 18, 18), [(16, 114), (72, 114), (64, 96), (24, 96)])
        pygame.draw.rect(s, (62, 24, 24), (20, 32, 48, 70), border_radius=5)
        pygame.draw.rect(s, (242, 72, 60), (20, 32, 48, 70), 2, border_radius=5)
        # Cracked glass viewport revealing crimson valve wheel
        pygame.draw.rect(s, (26, 8, 10), (26, 40, 36, 44), border_radius=3)
        pygame.draw.circle(s, (224, 48, 46), (44, 62), 13, 3)
        pygame.draw.line(s, (224, 48, 46), (32, 62), (56, 62), 3)
        pygame.draw.line(s, (224, 48, 46), (44, 50), (44, 74), 3)
        pygame.draw.circle(s, (255, 178, 112), (44, 62), 4)
        # Glass crack lines
        pygame.draw.lines(s, (212, 220, 228), False, [(28, 44), (38, 56), (46, 54), (58, 72)], 1)
        pygame.draw.line(s, (212, 220, 228), (38, 56), (34, 74), 1)
        # Top crimson rotating strobe dome
        pygame.draw.rect(s, (56, 52, 54), (36, 24, 16, 8))
        pygame.draw.circle(s, (255, 62, 52), (44, 18), 10)
        pygame.draw.circle(s, (255, 224, 182), (44, 18), 4)
        return s

    if state == "done":
        glow = (104, 236, 162, 54)
        halo = (120, 248, 176, 92)
        body = (34, 48, 44)
        trim = (104, 236, 162)
        core = (164, 255, 204)
        screen_bg = (14, 40, 30)
    else:
        glow = (90, 104, 114, 24)
        halo = (108, 122, 132, 34)
        body = (34, 38, 44)
        trim = (86, 98, 108)
        core = (112, 124, 134)
        screen_bg = (20, 24, 28)

    pygame.draw.ellipse(s, (0, 0, 0, 120), (14, 108, 60, 14))
    pygame.draw.ellipse(s, glow, (4, 8, 80, 104))
    pygame.draw.circle(s, halo, (44, 42), 28)
    pygame.draw.polygon(s, (26, 30, 34), [(18, 114), (70, 114), (62, 96), (26, 96)])
    pygame.draw.rect(s, body, (24, 34, 40, 68), border_radius=6)
    pygame.draw.rect(s, trim, (24, 34, 40, 68), 2, border_radius=6)
    pygame.draw.rect(s, screen_bg, (30, 42, 28, 26), border_radius=4)
    pygame.draw.rect(s, trim, (30, 42, 28, 26), 1, border_radius=4)
    pygame.draw.rect(s, core, (34, 48, 20, 4), border_radius=2)
    pygame.draw.rect(s, core, (34, 56, 20 if state == "done" else 12, 4), border_radius=2)
    pygame.draw.rect(s, (24, 28, 32), (32, 76, 24, 18), border_radius=3)
    pygame.draw.rect(s, trim, (38, 80, 12, 10), border_radius=2)
    pygame.draw.rect(s, (66, 74, 82), (40, 20, 8, 16))
    pygame.draw.circle(s, core, (44, 18), 9)
    pygame.draw.circle(s, trim, (44, 18), 4)
    return s


def _build_exit_beacon_sprite() -> pygame.Surface:
    s = pygame.Surface((96, 128), pygame.SRCALPHA)
    pygame.draw.ellipse(s, (104, 236, 162, 65), (4, 8, 88, 112))
    pygame.draw.rect(s, (18, 108, 66, 225), (14, 16, 68, 26), border_radius=5)
    pygame.draw.rect(s, (124, 250, 182), (14, 16, 68, 26), 2, border_radius=5)
    return s


def _make_radial_glow(size: int, rgb: Tuple[int, int, int], strength: float = 0.65) -> pygame.Surface:
    """Pre-render a soft radial glow blob for fast BLEND_RGB_ADD light blooms."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) * 0.5
    r = np.hypot(xx - c, yy - c) / max(1.0, c)
    falloff = np.exp(-(r * r) * 4.2) * np.clip(1.0 - r, 0.0, 1.0) ** 0.5 * strength
    arr = np.empty((size, size, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(falloff * rgb[0], 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(falloff * rgb[1], 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(falloff * rgb[2], 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(np.swapaxes(arr, 0, 1)).convert()


def _load_hq_sprites() -> Tuple[
    Optional[List[pygame.Surface]],
    Optional[List[pygame.Surface]],
    Optional[pygame.Surface],
    Optional[Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...]],
]:
    """Load high-detail generated monster sprites & jumpscare art if present."""
    try:
        ms: List[pygame.Surface] = []
        ss: List[pygame.Surface] = []
        for i in range(6):
            mp = SPRITE_DIR / f"monster_{i}.png"
            sp = SPRITE_DIR / f"monster_shadow_{i}.png"
            if not mp.exists() or not sp.exists():
                return None, None, None, None
            ms.append(pygame.image.load(io.BytesIO(mp.read_bytes()), mp.name).convert_alpha())
            ss.append(pygame.image.load(io.BytesIO(sp.read_bytes()), sp.name).convert_alpha())
        jp = SPRITE_DIR / "jumpscare_face.png"
        js_img: Optional[pygame.Surface] = None
        if jp.exists():
            js_raw = pygame.image.load(io.BytesIO(jp.read_bytes()), jp.name).convert()
            if js_raw.get_size() != (SCREEN_W, SCREEN_H):
                js_raw = pygame.transform.smoothscale(js_raw, (SCREEN_W, SCREEN_H))
            js_img = js_raw
        ep = SPRITE_DIR / "pose_eyes.json"
        eyes_uv: Optional[Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...]] = None
        if ep.exists():
            raw = json.loads(ep.read_text(encoding="utf-8"))
            if isinstance(raw, list) and len(raw) == 6:
                eyes_uv = tuple(
                    ((float(p[0][0]), float(p[0][1])), (float(p[1][0]), float(p[1][1])))
                    for p in raw
                )
        return ms, ss, js_img, eyes_uv
    except Exception:
        return None, None, None, None


_STALKER_W, _STALKER_H = 220, 340


def _draw_tapered_limb(
    surf: pygame.Surface,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    r1: float,
    r2: float,
    core_col: Tuple[int, int, int],
    dark_col: Tuple[int, int, int],
    hi_col: Tuple[int, int, int],
) -> None:
    """Draw a sculpted 3D capsule bone segment with outline, core & offset specular ridge."""
    dx, dy = x2 - x1, y2 - y1
    ln = max(1e-4, math.hypot(dx, dy))
    nx, ny = -dy / ln, dx / ln
    # Outer charcoal contour/shadow
    pts_o = [
        (x1 + nx * (r1 + 1.8), y1 + ny * (r1 + 1.8)),
        (x2 + nx * (r2 + 1.8), y2 + ny * (r2 + 1.8)),
        (x2 - nx * (r2 + 1.8), y2 - ny * (r2 + 1.8)),
        (x1 - nx * (r1 + 1.8), y1 - ny * (r1 + 1.8)),
    ]
    pygame.draw.polygon(surf, dark_col, pts_o)
    pygame.draw.circle(surf, dark_col, (int(x1), int(y1)), max(2, int(r1 + 1.5)))
    pygame.draw.circle(surf, dark_col, (int(x2), int(y2)), max(2, int(r2 + 1.5)))
    # Main cracked bone-concrete body
    pts_c = [
        (x1 + nx * r1, y1 + ny * r1),
        (x2 + nx * r2, y2 + ny * r2),
        (x2 - nx * r2, y2 - ny * r2),
        (x1 - nx * r1, y1 - ny * r1),
    ]
    pygame.draw.polygon(surf, core_col, pts_c)
    pygame.draw.circle(surf, core_col, (int(x1), int(y1)), max(2, int(r1)))
    pygame.draw.circle(surf, core_col, (int(x2), int(y2)), max(2, int(r2)))
    # Offset specular ridge on left/top edge for sculptural 3D volume
    pygame.draw.line(
        surf, hi_col,
        (int(x1 + nx * r1 * 0.42), int(y1 + ny * r1 * 0.42)),
        (int(x2 + nx * r2 * 0.42), int(y2 + ny * r2 * 0.42)),
        max(1, int(min(r1, r2) * 0.42)),
    )


def _render_hollow_stalker(
    stride_phase: float = 0.0,
    hunch: float = 0.14,
    reach: float = 0.18,
    head_tilt: float = -0.10,
    jaw_open: float = 0.16,
    twitch: float = 0.0,
    is_shadow: bool = False,
    now: float = 0.0,
    out_surf: Optional[pygame.Surface] = None,
) -> Tuple[pygame.Surface, Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Render 'The Hollow Stalker' — tall, gaunt, articulated 60 FPS horror predator."""
    w, h = _STALKER_W, _STALKER_H
    s = out_surf if out_surf is not None else pygame.Surface((w, h), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))

    if is_shadow:
        bone_fg = (128, 114, 138)
        bone_bg = (84, 72, 94)
        bone_hi = (178, 162, 192)
        outline = (18, 12, 22)
        tendril = (26, 14, 34, 185)
        blood = (138, 20, 42, 228)
        rust = (92, 34, 48)
    else:
        bone_fg = (176, 166, 152)
        bone_bg = (118, 110, 100)
        bone_hi = (224, 214, 198)
        outline = (24, 18, 18)
        tendril = (20, 14, 18, 185)
        blood = (132, 20, 24, 232)
        rust = (98, 44, 26)

    cx = w * 0.5 + twitch * 5.0
    foot_base_y = 322.0
    # Contact shadow anchored beneath stalking feet
    pygame.draw.ellipse(s, (0, 0, 0, 158), (int(cx - 56), int(foot_base_y - 8), 112, 22))

    # Continuous walk cycle: lead leg forward/lower/brighter, trailing leg back/higher/darker
    s_l = math.sin(stride_phase)
    s_r = math.sin(stride_phase + math.pi)
    hip_y = 198.0 + hunch * 26.0 + abs(s_l) * 3.0
    hip_x = cx + s_l * 4.5
    shoulder_x = hip_x + head_tilt * 8.0 + math.sin(stride_phase) * 3.5
    shoulder_y = hip_y - (78.0 - hunch * 22.0)

    def _draw_leg(side: float, phase_s: float) -> None:
        is_fg = phase_s >= 0.0
        b_col = bone_fg if is_fg else bone_bg
        hi_c = bone_hi if is_fg else bone_fg
        h_px = hip_x + side * 14.0
        knee_x = h_px + side * (8.0 + hunch * 11.0) + phase_s * 5.0
        knee_y = hip_y + 56.0 - hunch * 12.0 - max(0.0, phase_s) * 9.0
        ankle_x = h_px + side * (12.0 + hunch * 10.0) - phase_s * 3.5
        ankle_y = foot_base_y - max(0.0, -phase_s) * 18.0 - (1.0 - max(0.0, phase_s)) * 3.0
        r_scale = 1.08 if is_fg else 0.90
        _draw_tapered_limb(s, h_px, hip_y, knee_x, knee_y, 10.5 * r_scale, 7.8 * r_scale, b_col, outline, hi_c)
        _draw_tapered_limb(s, knee_x, knee_y, ankle_x, ankle_y, 7.6 * r_scale, 5.2 * r_scale, b_col, outline, hi_c)
        # Elongated skeletal foot & crooked toes
        pygame.draw.ellipse(s, outline, (int(ankle_x - 10 * r_scale), int(ankle_y - 4), int(22 * r_scale), 11))
        pygame.draw.ellipse(s, b_col, (int(ankle_x - 8 * r_scale), int(ankle_y - 2), int(18 * r_scale), 8))

    # Draw trailing leg first, then foreground leg for true perspective depth
    if s_l >= s_r:
        _draw_leg(1.0, s_r)
        _draw_leg(-1.0, s_l)
    else:
        _draw_leg(-1.0, s_l)
        _draw_leg(1.0, s_r)

    # Trailing dark shadow tendrils curling from hunched ribs/shoulders
    for ti, (tx_off, ty_off, amp_t, dir_t) in enumerate((
        (-22, 6, 16, -1), (22, 8, 16, 1), (-16, 36, 12, -1), (16, 38, 12, 1), (0, 22, 10, 1)
    )):
        pts_t = []
        for k in range(5):
            tk = k / 4.0
            wave = math.sin(now * 3.2 + ti * 1.4 + tk * 3.4) * (4.0 + 7.0 * tk)
            pts_t.append((
                shoulder_x + tx_off + dir_t * amp_t * tk + wave,
                shoulder_y + ty_off + tk * (54.0 + (ti % 2) * 18.0),
            ))
        pygame.draw.lines(s, tendril, False, pts_t, max(2, int(5 - ti * 0.4)))

    def _draw_arm(side: float, reach_amt: float, phase_s: float) -> None:
        is_fg = reach_amt > 0.55 or phase_s > 0.0
        b_col = bone_fg if is_fg else bone_bg
        hi_c = bone_hi if is_fg else bone_fg
        sh_x = shoulder_x + side * (25.0 + reach_amt * 3.0)
        sh_y = shoulder_y + 4.0
        # Unnaturally long drooping arms that swing out & curl forward toward the viewer's throat when reaching
        el_x = sh_x + side * (24.0 + 18.0 * reach_amt)
        el_y = sh_y + 46.0 - 44.0 * reach_amt + phase_s * 7.0
        ha_x = el_x + side * (6.0 - 38.0 * reach_amt)
        ha_y = el_y + 52.0 - 58.0 * reach_amt + phase_s * 8.0
        r_s = 1.0 + 0.25 * reach_amt
        _draw_tapered_limb(s, sh_x, sh_y, el_x, el_y, 7.2 * r_s, 5.2 * r_s, b_col, outline, hi_c)
        _draw_tapered_limb(s, el_x, el_y, ha_x, ha_y, 5.2 * r_s, 4.0 * r_s, b_col, outline, hi_c)
        # Palm + 4 gnarled elongated dripping claws
        pygame.draw.circle(s, outline, (int(ha_x), int(ha_y)), max(4, int(6.2 * r_s)))
        pygame.draw.circle(s, b_col, (int(ha_x), int(ha_y)), max(3, int(4.6 * r_s)))
        for fi, fa in enumerate((-0.75, -0.25, 0.25, 0.72)):
            ang_f = (math.pi * 0.5 + fa * 0.8) * (1.0 - reach_amt) + (math.atan2(ha_y - el_y, ha_x - el_x) + fa * 0.65) * reach_amt
            cl_len = (16.0 + 8.0 * reach_amt) * (0.85 if fi in (0, 3) else 1.05)
            fx_e = ha_x + math.cos(ang_f) * cl_len
            fy_e = ha_y + math.sin(ang_f) * cl_len
            pygame.draw.line(s, outline, (int(ha_x), int(ha_y)), (int(fx_e), int(fy_e)), max(2, int(3.0 * r_s)))
            pygame.draw.line(s, b_col, (int(ha_x), int(ha_y)), (int(fx_e), int(fy_e)), max(1, int(1.6 * r_s)))
            if fi in (1, 2):
                pygame.draw.line(s, blood, (int((ha_x + fx_e) * 0.5), int((ha_y + fy_e) * 0.5)), (int(fx_e), int(fy_e + 2)), 2)

    # Arms (recessed behind torso when idle, foreground reaching when lunging!)
    r_l = max(0.0, min(1.0, reach + s_r * 0.14))
    r_r = max(0.0, min(1.0, reach + s_l * 0.14))
    if reach < 0.62:
        _draw_arm(-1.0, r_l, s_r)
        _draw_arm(1.0, r_r, s_l)

    # Narrow gaunt skeletal torso with exposed dark rib cavity & rusted rebar
    _draw_tapered_limb(s, hip_x, hip_y + 4.0, shoulder_x, shoulder_y + 8.0, 14.0, 21.0, bone_bg, outline, bone_fg)
    # Dark hollowed ribcage slit
    rib_pts = [
        (shoulder_x - 16, shoulder_y + 10),
        (shoulder_x + 16, shoulder_y + 10),
        (hip_x + 10, hip_y - 6),
        (hip_x - 10, hip_y - 6),
    ]
    pygame.draw.polygon(s, outline, rib_pts)
    for ri in range(4):
        rf = (ri + 0.5) / 4.2
        ry = shoulder_y + 16.0 + rf * (hip_y - shoulder_y - 26.0)
        rw = 16.0 - rf * 6.0
        rx_c = shoulder_x + (hip_x - shoulder_x) * rf
        pygame.draw.arc(s, bone_fg, pygame.Rect(int(rx_c - rw), int(ry - 5), int(rw * 2), 11), 0.15, math.pi - 0.15, 3)
    # Exposed rusted iron rebar crossing chest cavity + dried blood streaks
    pygame.draw.line(s, rust, (int(shoulder_x - 3), int(shoulder_y + 8)), (int(hip_x + 2), int(hip_y - 4)), 3)
    pygame.draw.line(s, rust, (int(shoulder_x + 7), int(shoulder_y + 14)), (int(shoulder_x - 9), int(shoulder_y + 38)), 2)
    pygame.draw.line(s, blood, (int(shoulder_x - 12), int(shoulder_y + 12)), (int(hip_x - 8), int(hip_y + 2)), 2)
    # Crooked collarbones
    _draw_tapered_limb(s, shoulder_x, shoulder_y + 6, shoulder_x - 27, shoulder_y + 4, 4.5, 5.5, bone_fg, outline, bone_hi)
    _draw_tapered_limb(s, shoulder_x, shoulder_y + 6, shoulder_x + 27, shoulder_y + 4, 4.5, 5.5, bone_fg, outline, bone_hi)

    if reach >= 0.62:
        _draw_arm(-1.0, r_l, s_r)
        _draw_arm(1.0, r_r, s_l)

    # Crooked strained concrete-bone neck
    neck_x = shoulder_x + math.sin(head_tilt) * 16.0
    neck_y = shoulder_y - (26.0 - hunch * 10.0)
    _draw_tapered_limb(s, shoulder_x, shoulder_y + 4, neck_x, neck_y + 8, 8.5, 7.0, bone_bg, outline, bone_fg)

    # Articulated Cracked Porcelain-Concrete Skull rotated by `head_tilt`
    hx = neck_x + math.sin(head_tilt) * 10.0
    hy = neck_y - 16.0 + hunch * 6.0
    ct, st = math.cos(head_tilt), math.sin(head_tilt)

    def _rot(lx: float, ly: float) -> Tuple[float, float]:
        return (hx + lx * ct - ly * st, hy + lx * st + ly * ct)

    # Cranium polygon (tall eerie oval/peanut skull)
    cranium_pts = []
    for k in range(16):
        a = k * (math.tau / 16.0)
        rx_k = 24.5 if math.sin(a) < 0 else 19.5
        ry_k = 29.0
        cranium_pts.append(_rot(math.cos(a) * rx_k, math.sin(a) * ry_k))
    pygame.draw.polygon(s, outline, cranium_pts)
    inner_pts = []
    for k in range(16):
        a = k * (math.tau / 16.0)
        rx_k = 22.0 if math.sin(a) < 0 else 17.5
        ry_k = 26.5
        inner_pts.append(_rot(math.cos(a) * rx_k, math.sin(a) * ry_k))
    pygame.draw.polygon(s, bone_fg, inner_pts)
    # Lit forehead highlight
    hl_p = _rot(-7.0, -14.0)
    pygame.draw.circle(s, bone_hi, (int(hl_p[0]), int(hl_p[1])), 9)

    # Unhinging split jaw driven live by `jaw_open` (exposes dark screaming throat & jagged teeth!)
    jaw_drop = 6.0 + jaw_open * 24.0
    m_pts = [_rot(-10.0, 10.0), _rot(10.0, 10.0), _rot(9.0, 14.0 + jaw_drop), _rot(-9.0, 14.0 + jaw_drop)]
    pygame.draw.polygon(s, (10, 4, 6), m_pts)
    # Lower jaw bone rim hanging down
    j_pts = [_rot(-12.5, 13.0 + jaw_drop), _rot(12.5, 13.0 + jaw_drop), _rot(9.0, 21.0 + jaw_drop), _rot(-9.0, 21.0 + jaw_drop)]
    pygame.draw.polygon(s, outline, j_pts)
    pygame.draw.polygon(s, bone_bg, [_rot(-10.0, 14.0 + jaw_drop), _rot(10.0, 14.0 + jaw_drop), _rot(7.5, 19.5 + jaw_drop), _rot(-7.5, 19.5 + jaw_drop)])
    # Tiny jagged upper & lower teeth
    for tx in (-6.5, -2.2, 2.2, 6.5):
        t_u0, t_u1 = _rot(tx, 10.0), _rot(tx, 14.5)
        pygame.draw.line(s, bone_hi, t_u0, t_u1, 2)
        if jaw_open > 0.25:
            t_d0, t_d1 = _rot(tx, 13.5 + jaw_drop), _rot(tx, 9.5 + jaw_drop)
            pygame.draw.line(s, bone_fg, t_d0, t_d1, 2)

    # Skull cracks & vertical dried-blood weeping streaks
    c1 = [_rot(-10, -24), _rot(-4, -13), _rot(-9, -2)]
    c2 = [_rot(11, -20), _rot(6, -11), _rot(14, -4)]
    pygame.draw.lines(s, outline, False, c1, 2)
    pygame.draw.lines(s, outline, False, c2, 1)

    # Deep hollow pitch-black weeping eye sockets (exact UV returned for dynamic glow!)
    el = _rot(-9.5, -3.5)
    er = _rot(9.5, -3.5)
    pygame.draw.line(s, blood, el, _rot(-11.0, 18.0 + jaw_open * 6.0), 3)
    pygame.draw.line(s, blood, er, _rot(11.0, 19.0 + jaw_open * 6.0), 3)
    for ep in (el, er):
        pygame.draw.circle(s, (8, 4, 6), (int(ep[0]), int(ep[1])), 8)
    # Dark narrow nasal cavity
    n_pts = [_rot(0.0, 2.0), _rot(-3.2, 7.5), _rot(3.2, 7.5)]
    pygame.draw.polygon(s, (16, 10, 12), n_pts)

    eyes_uv = ((el[0] / float(w), el[1] / float(h)), (er[0] / float(w), er[1] / float(h)))
    return s, eyes_uv


# ── 10-Bone Photorealistic Skeletal Cutout Rig (Spine2D-style FK) ─────────────
_RIG_OUT_W, _RIG_OUT_H = 310, 400
_RIG_OX = 25.0
_RIG_HIP_ROOT = (128.0, 198.0)
_RIG_NECK = (125.5, 68.0)
_RIG_L_SHOULDER = (94.0, 98.0)
_RIG_L_ELBOW = (80.0, 178.0)
_RIG_R_SHOULDER = (163.0, 98.0)
_RIG_R_ELBOW = (181.0, 178.0)
_RIG_L_HIP = (110.0, 206.0)
_RIG_L_KNEE = (105.0, 290.0)
_RIG_R_HIP = (146.0, 206.0)
_RIG_R_KNEE = (151.0, 290.0)
# Pose-0 eye offsets relative to NECK (from pose_eyes.json: L=(111,46), R=(125,41))
_RIG_EYE_L_OFF = (-14.5, -22.0)
_RIG_EYE_R_OFF = (-0.5, -27.0)

_RigPart = Tuple[pygame.Surface, Tuple[float, float]]


def _sstep(a: Any, b: Any, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / np.maximum(1e-6, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _cap_union(
    base_w: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
) -> np.ndarray:
    dist = np.hypot(gx - cx, gy - cy)
    return np.maximum(base_w, 1.0 - _sstep(r_inner, r_outer, dist))


def _build_stalker_rig_parts(base_surf: pygame.Surface) -> Dict[str, _RigPart]:
    """Segment 260x400 photorealistic Hollow Stalker sprite into 10 feathered RGBA bone parts."""
    sw, sh = base_surf.get_size()
    raw = pygame.image.tostring(base_surf, "RGBA")
    src = np.frombuffer(raw, dtype=np.uint8).reshape(sh, sw, 4).copy()
    gy, gx = np.mgrid[0:sh, 0:sw].astype(np.float32)

    # Strip baked floor contact shadow cleanly beneath feet
    shadow_mask = (gy >= 384) | ((gy >= 371) & (gx < 142)) | ((gy >= 373) & (src[:, :, 3] < 165))
    src[shadow_mask, 3] = 0
    base_a = src[:, :, 3].astype(np.float32)

    def _extract(weight: np.ndarray, pivot: Tuple[float, float], roi: Tuple[int, int, int, int]) -> _RigPart:
        x0, y0, x1, y1 = roi
        w_roi = np.zeros_like(base_a)
        w_roi[y0:y1, x0:x1] = np.clip(weight[y0:y1, x0:x1], 0.0, 1.0)
        new_a = np.clip(np.round(base_a * w_roi), 0.0, 255.0).astype(np.uint8)
        ys, xs = np.nonzero(new_a > 2)
        if len(xs) == 0:
            raise ValueError(f"Empty rig part for pivot {pivot}")
        cx0 = max(0, int(xs.min()) - 2)
        cy0 = max(0, int(ys.min()) - 2)
        cx1 = min(sw, int(xs.max()) + 3)
        cy1 = min(sh, int(ys.max()) + 3)
        crop = src[cy0:cy1, cx0:cx1].copy()
        crop[:, :, 3] = new_a[cy0:cy1, cx0:cx1]
        # Zero RGB where alpha==0 so bilinear rotation never bleeds dark fringes
        crop[crop[:, :, 3] == 0, :3] = 0
        surf = pygame.image.frombuffer(crop.tobytes(), (cx1 - cx0, cy1 - cy0), "RGBA").copy()
        return surf, (pivot[0] - float(cx0), pivot[1] - float(cy0))

    # 1. Torso & pelvis (exact transparent armpit gaps: left x=97..100, right x=159..162)
    t_left_edge = np.clip(np.where(gy < 120.0, 91.0 + (gy - 82.0) * (8.5 / 38.0), 99.5), 91.0, 99.5)
    t_right_edge = np.clip(np.where(gy < 120.0, 167.0 - (gy - 82.0) * (8.0 / 38.0), 159.0), 159.0, 167.0)
    w_torso = (
        _sstep(62.0, 72.0, gy)
        * (1.0 - _sstep(204.0, 218.0, gy))
        * _sstep(t_left_edge - 1.5, t_left_edge + 1.5, gx)
        * (1.0 - _sstep(t_right_edge - 1.5, t_right_edge + 1.5, gx))
    )
    w_torso = _cap_union(w_torso, gx, gy, _RIG_NECK[0], _RIG_NECK[1], 6.0, 11.0)
    w_torso = _cap_union(w_torso, gx, gy, _RIG_L_SHOULDER[0], _RIG_L_SHOULDER[1], 11.0, 17.0)
    w_torso = _cap_union(w_torso, gx, gy, _RIG_R_SHOULDER[0], _RIG_R_SHOULDER[1], 11.0, 17.0)
    w_torso = _cap_union(w_torso, gx, gy, _RIG_L_HIP[0], _RIG_L_HIP[1], 9.0, 14.0)
    w_torso = _cap_union(w_torso, gx, gy, _RIG_R_HIP[0], _RIG_R_HIP[1], 9.0, 14.0)

    # 2. Head & skull
    w_head = 1.0 - _sstep(66.0, 76.0, gy)
    w_head = _cap_union(w_head, gx, gy, _RIG_NECK[0], _RIG_NECK[1], 7.0, 12.0)

    # 3. Left upper arm (shoulder -> elbow; strictly clear of ribcage below y=122)
    w_lu_x = np.where(gy <= 122.0, 1.0 - _sstep(96.0, 103.0, gx), 1.0 - _sstep(96.5, 99.0, gx))
    w_l_uarm = w_lu_x * _sstep(82.0, 92.0, gy) * (1.0 - _sstep(176.0, 186.0, gy))
    w_l_uarm = _cap_union(w_l_uarm, gx, gy, _RIG_L_SHOULDER[0], _RIG_L_SHOULDER[1], 12.0, 18.0)
    w_l_uarm = _cap_union(w_l_uarm, gx, gy, _RIG_L_ELBOW[0], _RIG_L_ELBOW[1], 6.0, 11.0)

    # 4. Left forearm + claw hand
    w_l_farm = _sstep(170.0, 180.0, gy) * (1.0 - _sstep(91.0, 95.0, gx))
    w_l_farm = _cap_union(w_l_farm, gx, gy, _RIG_L_ELBOW[0], _RIG_L_ELBOW[1], 6.0, 11.0)

    # 5. Right upper arm (shoulder -> elbow; strictly clear of ribcage below y=122)
    w_ru_x = np.where(gy <= 122.0, _sstep(155.0, 162.0, gx), _sstep(160.0, 162.5, gx))
    w_r_uarm = w_ru_x * _sstep(82.0, 92.0, gy) * (1.0 - _sstep(176.0, 186.0, gy))
    w_r_uarm = _cap_union(w_r_uarm, gx, gy, _RIG_R_SHOULDER[0], _RIG_R_SHOULDER[1], 12.0, 18.0)
    w_r_uarm = _cap_union(w_r_uarm, gx, gy, _RIG_R_ELBOW[0], _RIG_R_ELBOW[1], 6.0, 11.0)

    # 6. Right forearm + claw hand
    w_r_farm = _sstep(170.0, 180.0, gy) * _sstep(164.0, 168.0, gx)
    w_r_farm = _cap_union(w_r_farm, gx, gy, _RIG_R_ELBOW[0], _RIG_R_ELBOW[1], 6.0, 11.0)

    # 7. Left thigh
    w_l_thigh = (
        _sstep(196.0, 208.0, gy)
        * (1.0 - _sstep(288.0, 298.0, gy))
        * (1.0 - _sstep(123.0, 129.0, gx))
    )
    w_l_thigh = _cap_union(w_l_thigh, gx, gy, _RIG_L_HIP[0], _RIG_L_HIP[1], 10.0, 16.0)
    w_l_thigh = _cap_union(w_l_thigh, gx, gy, _RIG_L_KNEE[0], _RIG_L_KNEE[1], 7.0, 12.0)

    # 8. Left shin + foot
    w_l_shin = _sstep(282.0, 292.0, gy)
    w_l_shin = _cap_union(w_l_shin, gx, gy, _RIG_L_KNEE[0], _RIG_L_KNEE[1], 7.0, 12.0)

    # 9. Right thigh
    w_r_thigh = (
        _sstep(196.0, 208.0, gy)
        * (1.0 - _sstep(288.0, 298.0, gy))
        * _sstep(128.0, 134.0, gx)
    )
    w_r_thigh = _cap_union(w_r_thigh, gx, gy, _RIG_R_HIP[0], _RIG_R_HIP[1], 10.0, 16.0)
    w_r_thigh = _cap_union(w_r_thigh, gx, gy, _RIG_R_KNEE[0], _RIG_R_KNEE[1], 7.0, 12.0)

    # 10. Right shin + foot
    w_r_shin = _sstep(282.0, 292.0, gy)
    w_r_shin = _cap_union(w_r_shin, gx, gy, _RIG_R_KNEE[0], _RIG_R_KNEE[1], 7.0, 12.0)

    return {
        "torso": _extract(w_torso, _RIG_HIP_ROOT, (86, 60, 174, 222)),
        "head": _extract(w_head, _RIG_NECK, (92, 0, 150, 80)),
        "l_uarm": _extract(w_l_uarm, _RIG_L_SHOULDER, (60, 80, 108, 192)),
        "l_farm": _extract(w_l_farm, _RIG_L_ELBOW, (55, 166, 96, 266)),
        "r_uarm": _extract(w_r_uarm, _RIG_R_SHOULDER, (152, 80, 200, 192)),
        "r_farm": _extract(w_r_farm, _RIG_R_ELBOW, (162, 166, 205, 266)),
        "l_thigh": _extract(w_l_thigh, _RIG_L_HIP, (92, 192, 132, 304)),
        "l_shin": _extract(w_l_shin, _RIG_L_KNEE, (78, 276, 130, 375)),
        "r_thigh": _extract(w_r_thigh, _RIG_R_HIP, (126, 192, 164, 304)),
        "r_shin": _extract(w_r_shin, _RIG_R_KNEE, (128, 276, 178, 386)),
    }


def _rot_vec(dx: float, dy: float, ang_deg: float) -> Tuple[float, float]:
    rad = math.radians(ang_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (dx * c + dy * s, -dx * s + dy * c)


def _blit_rig_part(
    dst: pygame.Surface,
    part: _RigPart,
    world_xy: Tuple[float, float],
    ang_deg: float,
    sx: float = 1.0,
    sy: float = 1.0,
    shade: float = 1.0,
) -> None:
    surf, (px, py) = part
    sw, sh = surf.get_size()
    if abs(sx - 1.0) > 0.008 or abs(sy - 1.0) > 0.008:
        sw2 = max(2, int(round(sw * sx)))
        sh2 = max(2, int(round(sh * sy)))
        s_use = pygame.transform.smoothscale(surf, (sw2, sh2))
        px2 = px * (sw2 / float(sw))
        py2 = py * (sh2 / float(sh))
    else:
        s_use, sw2, sh2, px2, py2 = surf, sw, sh, px, py
    if abs(ang_deg) > 0.15:
        rot = pygame.transform.rotozoom(s_use, ang_deg, 1.0)
    else:
        rot = s_use.copy() if shade < 0.99 else s_use
    if shade < 0.99:
        c = max(60, min(255, int(round(255.0 * shade))))
        rot.fill((c, c, c, 255), special_flags=pygame.BLEND_RGBA_MULT)
    rw, rh = rot.get_size()
    rx, ry = _rot_vec(px2 - sw2 * 0.5, py2 - sh2 * 0.5, ang_deg)
    dst.blit(rot, (int(round(world_xy[0] - rw * 0.5 - rx)), int(round(world_xy[1] - rh * 0.5 - ry))))


def _render_rigged_stalker(
    parts: Dict[str, _RigPart],
    stride_phase: float,
    hunch: float,
    reach: float,
    head_tilt: float,
    twitch: float,
    move_blend: float,
    lunge_flash: float,
    out_surf: pygame.Surface,
) -> Tuple[pygame.Surface, Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Render 60 FPS Spine2D-style Forward Kinematics animation from 10 crisp RGBA bone parts."""
    out_surf.fill((0, 0, 0, 0))

    mb = max(0.0, min(1.0, move_blend))
    l_sw = math.sin(stride_phase) * mb
    r_sw = -l_sw
    l_lift = max(0.0, math.cos(stride_phase)) * mb
    r_lift = max(0.0, -math.cos(stride_phase)) * mb
    reach_c = max(0.0, min(1.0, reach + lunge_flash * 0.35))
    hunch_c = max(0.0, min(1.0, hunch))

    # Pelvis root & torso posture
    hip_x = _RIG_HIP_ROOT[0] + _RIG_OX - l_sw * 5.5
    hip_y = _RIG_HIP_ROOT[1] - abs(l_sw) * 5.5 + hunch_c * 11.0
    torso_ang = l_sw * 4.5
    torso_sx = 1.0 + 0.035 * hunch_c
    torso_sy = 1.0 - 0.055 * hunch_c

    # Grounded dynamic contact shadow ellipse beneath animated stance
    sh_w = 88 + int(abs(l_sw) * 14)
    sh_rect_outer = pygame.Rect(int(hip_x - sh_w * 0.5), 370, sh_w, 16)
    sh_rect_inner = pygame.Rect(int(hip_x - sh_w * 0.34), 373, int(sh_w * 0.68), 10)
    pygame.draw.ellipse(out_surf, (6, 4, 6, 72), sh_rect_outer)
    pygame.draw.ellipse(out_surf, (4, 2, 4, 118), sh_rect_inner)

    # Legs (2-bone thigh + shin/foot with perspective depth & knee-tuck lift)
    l_ho_x, l_ho_y = _rot_vec((_RIG_L_HIP[0] - _RIG_HIP_ROOT[0]) * torso_sx, (_RIG_L_HIP[1] - _RIG_HIP_ROOT[1]) * torso_sy, torso_ang)
    r_ho_x, r_ho_y = _rot_vec((_RIG_R_HIP[0] - _RIG_HIP_ROOT[0]) * torso_sx, (_RIG_R_HIP[1] - _RIG_HIP_ROOT[1]) * torso_sy, torso_ang)

    def _draw_leg(is_left: bool) -> None:
        side = -1.0 if is_left else 1.0
        sw = l_sw if is_left else r_sw
        lift = l_lift if is_left else r_lift
        wx = hip_x + (l_ho_x if is_left else r_ho_x)
        wy = hip_y + (l_ho_y if is_left else r_ho_y) - lift * 5.0
        d_sc = 1.0 + 0.075 * sw
        t_sx = d_sc
        t_sy = d_sc * (1.0 - 0.17 * lift)
        t_ang = side * (4.5 * lift + 3.0 * max(0.0, sw)) - sw * 2.5
        k_ox = (_RIG_L_KNEE[0] - _RIG_L_HIP[0]) if is_left else (_RIG_R_KNEE[0] - _RIG_R_HIP[0])
        k_oy = (_RIG_L_KNEE[1] - _RIG_L_HIP[1]) if is_left else (_RIG_R_KNEE[1] - _RIG_R_HIP[1])
        kx_d, ky_d = _rot_vec(k_ox * t_sx, k_oy * t_sy, t_ang)
        s_sx = d_sc
        s_sy = d_sc * (1.0 - 0.08 * lift)
        s_ang = t_ang - side * (7.5 * lift)
        shade = 0.84 + 0.16 * max(0.0, min(1.0, (sw + 1.0) * 0.5))
        t_key = "l_thigh" if is_left else "r_thigh"
        s_key = "l_shin" if is_left else "r_shin"
        _blit_rig_part(out_surf, parts[t_key], (wx, wy), t_ang, t_sx, t_sy, shade)
        _blit_rig_part(out_surf, parts[s_key], (wx + kx_d, wy + ky_d), s_ang, s_sx, s_sy, shade)

    # Arms (counter-phase swing + dramatic predatory lunge reach)
    l_so_x, l_so_y = _rot_vec(-34.0 * torso_sx, -100.0 * torso_sy, torso_ang)
    r_so_x, r_so_y = _rot_vec(35.0 * torso_sx, -100.0 * torso_sy, torso_ang)
    a_l = -l_sw
    a_r = -r_sw

    def _draw_arm(is_left: bool) -> None:
        a_side = a_l if is_left else a_r
        wx = hip_x + (l_so_x if is_left else r_so_x)
        wy = hip_y + (l_so_y if is_left else r_so_y)
        if is_left:
            u_ang = torso_ang - 26.0 * reach_c - 10.0 * max(0.0, a_l) + 6.0 * max(0.0, -a_l)
            f_ang = u_ang + 24.0 * reach_c + 14.0 * max(0.0, a_l)
            el_ox, el_oy = -14.0, 80.0
            u_key, f_key = "l_uarm", "l_farm"
        else:
            u_ang = torso_ang + 26.0 * reach_c + 10.0 * max(0.0, a_r) - 6.0 * max(0.0, -a_r)
            f_ang = u_ang - 24.0 * reach_c - 14.0 * max(0.0, a_r)
            el_ox, el_oy = 18.0, 80.0
            u_key, f_key = "r_uarm", "r_farm"
        u_sc = 1.0 + 0.07 * a_side + 0.08 * reach_c
        f_sc = 1.0 + 0.11 * a_side + 0.20 * reach_c
        ex_d, ey_d = _rot_vec(el_ox * u_sc, el_oy * u_sc, u_ang)
        shade = 0.85 + 0.15 * max(0.0, min(1.0, (a_side + 1.0) * 0.5 + reach_c * 0.4))
        _blit_rig_part(out_surf, parts[u_key], (wx, wy), u_ang, u_sc, u_sc, shade)
        _blit_rig_part(out_surf, parts[f_key], (wx + ex_d, wy + ey_d), f_ang, f_sc, f_sc, shade)

    # Head & neck
    n_ox, n_oy = _rot_vec(-2.5 * torso_sx, -130.0 * torso_sy, torso_ang)
    neck_x = hip_x + n_ox + (twitch * 2.5 if abs(twitch) > 0.02 else 0.0)
    neck_y = hip_y + n_oy
    head_ang = max(-42.0, min(42.0, torso_ang - head_tilt * 24.0 - twitch * 14.0))
    h_sc = 1.0 + 0.05 * reach_c

    # Back-to-front depth-sorted draw order
    l_leg_back = (l_sw < 0.0)
    _draw_leg(l_leg_back)
    arms_on_top = (reach_c >= 0.45)
    if not arms_on_top:
        if a_l < 0.0:
            _draw_arm(True)
        if a_r < 0.0:
            _draw_arm(False)
    _blit_rig_part(out_surf, parts["torso"], (hip_x, hip_y), torso_ang, torso_sx, torso_sy, 1.0)
    _draw_leg(not l_leg_back)
    _blit_rig_part(out_surf, parts["head"], (neck_x, neck_y), head_ang, h_sc, h_sc, 1.0)
    if arms_on_top:
        _draw_arm(True)
        _draw_arm(False)
    else:
        if a_l >= 0.0:
            _draw_arm(True)
        if a_r >= 0.0:
            _draw_arm(False)

    # Exact transformed eye-socket UVs locked to head bone
    elx, ely = _rot_vec(_RIG_EYE_L_OFF[0] * h_sc, _RIG_EYE_L_OFF[1] * h_sc, head_ang)
    erx, ery = _rot_vec(_RIG_EYE_R_OFF[0] * h_sc, _RIG_EYE_R_OFF[1] * h_sc, head_ang)
    eyes_uv = (
        ((neck_x + elx) / float(_RIG_OUT_W), (neck_y + ely) / float(_RIG_OUT_H)),
        ((neck_x + erx) / float(_RIG_OUT_W), (neck_y + ery) / float(_RIG_OUT_H)),
    )
    return out_surf, eyes_uv


class Raycaster3D:
    """Renders real-time 3D textured maze + Z-buffered articulated Hollow Stalker & props."""

    def __init__(self) -> None:
        self.theme_walls = _build_all_theme_walls()
        self.otherworld_walls = _build_otherworld_walls(self.theme_walls)
        self.floor_tex, self.ceil_tex, self.rug_tex = _build_floor_ceil_textures()
        # Load AAA photorealistic 6-pose PBR Hollow Stalker sprites FIRST (fallback to procedural if absent)
        hq_m, hq_s, hq_js, hq_eyes = _load_hq_sprites()
        self._rig_parts_normal: Optional[Dict[str, _RigPart]] = None
        self._rig_parts_shadow: Optional[Dict[str, _RigPart]] = None
        if hq_m is not None and hq_s is not None:
            self.monster_sprites = hq_m
            self.shadow_sprites = hq_s
            self.using_hq_sprites = True
            self.pose_eyes_uv = hq_eyes if hq_eyes is not None else tuple(
                ((0.43, 0.12), (0.50, 0.11)) for _ in range(6)
            )
            self._rig_parts_normal = _build_stalker_rig_parts(hq_m[0])
            self._rig_parts_shadow = _build_stalker_rig_parts(hq_s[0])
        else:
            pose_presets = (
                (0.0, 0.14, 0.18, -0.10, 0.16, 0.0),
                (1.1, 0.30, 0.45, 0.12, 0.28, 0.0),
                (4.2, 0.30, 0.45, -0.12, 0.28, 0.0),
                (2.2, 0.68, 0.56, 0.18, 0.45, 0.0),
                (0.8, 0.72, 1.00, 0.04, 0.96, 0.0),
                (0.0, 0.38, 0.42, 0.72, 0.85, 0.4),
            )
            self.monster_sprites = []
            self.shadow_sprites = []
            stalk_eyes = []
            for sp, hu, re, ht, jo, tw in pose_presets:
                ms, eu = _render_hollow_stalker(sp, hu, re, ht, jo, tw, is_shadow=False, now=0.0)
                ss, _ = _render_hollow_stalker(sp, hu, re, ht, jo, tw, is_shadow=True, now=0.0)
                self.monster_sprites.append(ms)
                self.shadow_sprites.append(ss)
                stalk_eyes.append(eu)
            self.using_hq_sprites = False
            self.pose_eyes_uv = tuple(stalk_eyes)
        if hq_js is not None:
            self.jumpscare_img = hq_js
        else:
            fb = pygame.Surface((SCREEN_W, SCREEN_H))
            fb.fill((6, 4, 6))
            sc_fb = pygame.transform.smoothscale(self.monster_sprites[4], (580, 900))
            fb.blit(sc_fb, (SCREEN_W // 2 - 290, -20))
            self.jumpscare_img = fb.convert()
        self._stalker_cache: Dict[int, Tuple[tuple, pygame.Surface, Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
        self._stalker_frozen_pose: Dict[int, Tuple[int, int, float]] = {}
        self._js_stalker_surf = pygame.Surface((_STALKER_W, _STALKER_H), pygame.SRCALPHA)
        if not pygame.font.get_init():
            pygame.font.init()
        self._echo_font = pygame.font.SysFont("consola,arial", 13, bold=True)

        self.terminal_sprites = {
            "active": _build_terminal_sprite("active"),
            "cyan": _build_terminal_sprite("cyan"),
            "retina": _build_terminal_sprite("retina"),
            "reactor": _build_terminal_sprite("reactor"),
            "zone": _build_terminal_sprite("zone"),
            "locked": _build_terminal_sprite("locked"),
            "done": _build_terminal_sprite("done"),
            "fuse": _build_terminal_sprite("fuse"),
            "fuse_panel": _build_terminal_sprite("fuse_panel"),
            "phantom": _build_terminal_sprite("phantom"),
            "pickup_battery": _build_terminal_sprite("pickup_battery"),
            "pickup_flash": _build_terminal_sprite("pickup_flash"),
            "pickup_adrenaline": _build_terminal_sprite("pickup_adrenaline"),
        }
        self.exit_sprite = _build_exit_beacon_sprite()
        self._glow_surfs: Dict[str, pygame.Surface] = {
            "active": _make_radial_glow(160, (255, 198, 72), 0.58),
            "fuse": _make_radial_glow(160, (255, 208, 86), 0.64),
            "fuse_panel": _make_radial_glow(180, (255, 186, 68), 0.72),
            "phantom": _make_radial_glow(150, (164, 198, 255), 0.44),
            "cyan": _make_radial_glow(160, (72, 232, 224), 0.62),
            "retina": _make_radial_glow(160, (206, 98, 255), 0.68),
            "reactor": _make_radial_glow(160, (255, 86, 52), 0.66),
            "zone": _make_radial_glow(160, (84, 245, 158), 0.68),
            "pickup_battery": _make_radial_glow(120, (112, 248, 164), 0.58),
            "pickup_flash": _make_radial_glow(120, (108, 246, 255), 0.64),
            "pickup_adrenaline": _make_radial_glow(120, (96, 248, 178), 0.58),
            "exit": _make_radial_glow(160, (64, 248, 152), 0.56),
            "crimson": _make_radial_glow(160, (220, 32, 40), 0.52),
        }
        self._blackout_surf = pygame.Surface((SCREEN_W, SCREEN_H))
        self._blackout_surf.fill((2, 2, 4))
        self._flash_surf = pygame.Surface((SCREEN_W, SCREEN_H))
        self._flash_surf.fill((236, 242, 255))
        # Precompute camera-plane X offsets in [-1, 1] and reusable frame buffers
        self._cam_x = np.linspace(-1.0, 1.0, RAY_W, dtype=np.float32)
        self._plane_scale = math.tan(FOV * 0.5)
        self._col_x = np.arange(RAY_W, dtype=np.float32)[None, :]
        self._yy_full = np.arange(RAY_H, dtype=np.float32)[:, None]
        self._buf = np.empty((RAY_H, RAY_W, 3), dtype=np.uint8)
        self._ray_surf = pygame.Surface((RAY_W, RAY_H))
        self._grid_cache: Dict[int, np.ndarray] = {}
        self._pos_z = float(0.5 * RAY_H)
        # Precomputed flashlight normalized screen coordinates (1/4 res + bilinear resize = 4x faster!)
        self._fl_ax = (np.linspace(-1.0, 1.0, RAY_W // 4, dtype=np.float32)[None, :]) * 1.45
        self._fl_ay = np.linspace(-1.0, 1.0, RAY_H // 4, dtype=np.float32)[:, None]
        self._fl_ax_full = np.linspace(-1.45, 1.45, RAY_W, dtype=np.float32)[None, :]
        self._fl_cache_key: Optional[Tuple[int, int]] = None
        self._fl_beam_cache: Optional[np.ndarray] = None
        self._l_rgb_u8 = np.empty((RAY_H, RAY_W, 3), dtype=np.uint8)
        # Pre-seeded drifting atmospheric dust motes (x, y, vx, vy, size, phase)
        rng_d = np.random.default_rng(317)
        self._dust: List[Tuple[float, float, float, float, int, float]] = [
            (
                float(rng_d.uniform(0.0, 1.0)),
                float(rng_d.uniform(0.0, 1.0)),
                float(rng_d.uniform(-0.012, 0.012)),
                float(rng_d.uniform(-0.018, -0.004)),
                int(rng_d.integers(1, 3)),
                float(rng_d.uniform(0.0, math.tau)),
            )
            for _ in range(38)
        ]
        self._fx_surf = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)

    def _get_grid_arr(self, level: LevelMap) -> np.ndarray:
        key = id(level.grid)
        arr = self._grid_cache.get(key)
        if arr is None:
            arr = np.asarray(level.grid, dtype=np.int32)
            self._grid_cache[key] = arr
        return arr

    def reload_sprites(self) -> bool:
        """Hot-reload high-detail sprites from assets/sprites if generated after init."""
        hq_m, hq_s, hq_js, hq_eyes = _load_hq_sprites()
        if hq_m is not None and hq_s is not None:
            self.monster_sprites = hq_m
            self.shadow_sprites = hq_s
            self.using_hq_sprites = True
            self._rig_parts_normal = _build_stalker_rig_parts(hq_m[0])
            self._rig_parts_shadow = _build_stalker_rig_parts(hq_s[0])
            self._stalker_cache.clear()
            if hq_js is not None:
                self.jumpscare_img = hq_js
            if hq_eyes is not None:
                self.pose_eyes_uv = hq_eyes
            return True
        return False

    def render_jumpscare_stalker(self, zp: float, now: float) -> pygame.Surface:
        """Render the 60 FPS lunging Hollow Stalker with unhinging jaw & violent neck snap."""
        tilt = math.sin(now * 28.0) * 0.22 + (0.28 * zp)
        jaw = min(1.0, 0.55 + 0.45 * zp)
        reach = 0.85 + 0.15 * math.sin(now * 36.0)
        spr, _eu = _render_hollow_stalker(
            stride_phase=now * 9.0,
            hunch=0.72,
            reach=reach,
            head_tilt=tilt,
            jaw_open=jaw,
            twitch=math.sin(now * 62.0) * 1.4,
            is_shadow=False,
            now=now,
            out_surf=self._js_stalker_surf,
        )
        return spr

    def _get_monster_sprite(
        self,
        m: Monster173,
        now: float,
    ) -> Tuple[pygame.Surface, Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Return cached 60 FPS 10-bone skeletal FK photorealistic Hollow Stalker sprite & eye UVs."""
        is_sh = (m.variant == 1)
        mid = id(m)
        if self._rig_parts_normal is not None and self._rig_parts_shadow is not None:
            rig_parts = self._rig_parts_shadow if is_sh else self._rig_parts_normal
            key = (
                round(m.stride_phase, 2),
                round(m.hunch, 2),
                round(m.reach, 2),
                round(m.head_tilt, 2),
                round(m.twitch_val, 2),
                round(m.move_blend, 2),
                round(m.lunge_flash, 2),
                is_sh,
            )
            cached = self._stalker_cache.get(mid)
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]

            out_s = cached[1] if cached is not None else pygame.Surface((_RIG_OUT_W, _RIG_OUT_H), pygame.SRCALPHA)
            spr, eyes_uv = _render_rigged_stalker(
                rig_parts,
                m.stride_phase,
                m.hunch,
                m.reach,
                m.head_tilt,
                m.twitch_val,
                m.move_blend,
                m.lunge_flash,
                out_s,
            )
            self._stalker_cache[mid] = (key, spr, eyes_uv)
            return spr, eyes_uv

        # Fallback to procedural articulated Stalker if HQ sprites are absent
        tw_q = round(m.twitch_val, 1)
        t_q = int(now * 6.0) if (m.move_blend > 0.05 or m.jolt_charge > 0.55) else 0
        key = (
            round(m.stride_phase, 1),
            round(m.hunch, 2),
            round(m.reach, 2),
            round(m.head_tilt, 2),
            round(m.jaw_open, 2),
            tw_q,
            is_sh,
            t_q,
        )
        cached = self._stalker_cache.get(mid)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        out_s = cached[1] if cached is not None else pygame.Surface((_STALKER_W, _STALKER_H), pygame.SRCALPHA)
        spr, eyes_uv = _render_hollow_stalker(
            stride_phase=m.stride_phase,
            hunch=m.hunch,
            reach=m.reach,
            head_tilt=m.head_tilt,
            jaw_open=m.jaw_open,
            twitch=m.twitch_val,
            is_shadow=is_sh,
            now=now,
            out_surf=out_s,
        )
        self._stalker_cache[mid] = (key, spr, eyes_uv)
        return spr, eyes_uv

    def render(
        self,
        screen: pygame.Surface,
        level: LevelMap,
        px: float,
        py: float,
        p_angle: float,
        exit_open: bool,
        monsters: List[Monster173],
        objectives_render: List[Tuple[float, float, str, float]],
        now: float,
        bob_px: float = 0.0,
        blackout_alpha: float = 0.0,
        shake_x: int = 0,
        exit_open_anim: float = 1.0,
        fl_ox: float = 0.0,
        fl_oy: float = 0.0,
        flicker: float = 0.0,
        shock_flash: float = 0.0,
        alarm_pulse: float = 0.0,
        fear_level: float = 0.0,
        bodycam: bool = True,
        particles: Sequence[Tuple[float, float, float, Tuple[int, int, int], float]] = (),
        retina_scan_prog: float = 0.0,
        flash_boost: float = 0.0,
        flash_dim: float = 0.0,
        echo_alpha: float = 0.0,
        flashlight_scale: float = 1.0,
        pickups_render: Sequence[Tuple[float, float, str, bool]] = (),
        battery_level: float = 1.0,
        wink_alpha: float = 0.0,
        blast_ring_t: float = 0.0,
    ) -> None:
        other_w = max(0.0, min(1.0, max(echo_alpha, wink_alpha)))
        ghost_open = (other_w >= 0.18)
        grid_arr = self._get_grid_arr(level)
        gh, gw = grid_arr.shape
        mid_x = gw // 2
        dir_x = math.cos(p_angle)
        dir_y = math.sin(p_angle)
        plane_x = -dir_y * self._plane_scale
        plane_y = dir_x * self._plane_scale

        if level.theme == "lab":
            fog_col_u16 = np.array([5, 8, 11], dtype=np.uint16)
        elif level.theme == "bunker":
            fog_col_u16 = np.array([10, 5, 6], dtype=np.uint16)
        else:
            fog_col_u16 = np.array([7, 7, 9], dtype=np.uint16)

        buf = self._buf
        mid_h = int(RAY_H * 0.5 + bob_px * 0.5)
        mid_h = max(24, min(RAY_H - 24, mid_h))

        fl_tex = self.floor_tex.get(level.theme, self.floor_tex["containment"])
        rg_tex = self.rug_tex.get(level.theme, self.rug_tex["containment"])
        cl_tex = self.ceil_tex.get(level.theme, self.ceil_tex["containment"])
        wall_atlas = (self.otherworld_walls if ghost_open else self.theme_walls).get(
            level.theme,
            self.otherworld_walls["containment"] if ghost_open else self.theme_walls["containment"],
        )

        # 1. Vectorized DDA raycast FIRST so we know exact wall bounds & skip hidden horizon rows
        rdx = dir_x + plane_x * self._cam_x
        rdy = dir_y + plane_y * self._cam_x
        map_x = np.full(RAY_W, int(math.floor(px)), dtype=np.int32)
        map_y = np.full(RAY_W, int(math.floor(py)), dtype=np.int32)
        ddx = np.where(np.abs(rdx) > 1e-6, np.abs(1.0 / np.where(np.abs(rdx) > 1e-6, rdx, 1.0)), 1e30).astype(np.float32)
        ddy = np.where(np.abs(rdy) > 1e-6, np.abs(1.0 / np.where(np.abs(rdy) > 1e-6, rdy, 1.0)), 1e30).astype(np.float32)
        neg_x = rdx < 0.0
        neg_y = rdy < 0.0
        step_x = np.where(neg_x, -1, 1).astype(np.int32)
        step_y = np.where(neg_y, -1, 1).astype(np.int32)
        sdx = np.where(neg_x, (px - map_x) * ddx, (map_x + 1.0 - px) * ddx).astype(np.float32)
        sdy = np.where(neg_y, (py - map_y) * ddy, (map_y + 1.0 - py) * ddy).astype(np.float32)

        tile = np.ones(RAY_W, dtype=np.int32)
        side = np.zeros(RAY_W, dtype=np.int32)
        active = np.ones(RAY_W, dtype=bool)
        in_elev = (map_x == mid_x) & (map_y == 0)
        door_hit = np.zeros(RAY_W, dtype=bool)
        door_perp = np.full(RAY_W, 1e9, dtype=np.float32)
        door_u = np.zeros(RAY_W, dtype=np.float32)
        portal_hit = np.zeros(RAY_W, dtype=bool)
        portal_perp = np.full(RAY_W, 1e9, dtype=np.float32)
        portal_u = np.zeros(RAY_W, dtype=np.float32)

        for _ in range(28):
            if not active.any():
                break
            prev_in_elev = in_elev.copy()
            go_x = active & (sdx < sdy)
            go_y = active & (~go_x)
            sdx = np.where(go_x, sdx + ddx, sdx)
            map_x = np.where(go_x, map_x + step_x, map_x)
            side = np.where(go_x, 0, side)
            sdy = np.where(go_y, sdy + ddy, sdy)
            map_y = np.where(go_y, map_y + step_y, map_y)
            side = np.where(go_y, 1, side)

            # Real 3D recessed elevator cabin interior walls (back=7, left/right side=8)
            elev_back = active & prev_in_elev & (map_y < 0)
            if elev_back.any():
                tile[elev_back] = 7
                active[elev_back] = False
            elev_side = active & prev_in_elev & (map_y == 0) & ((map_x == mid_x - 1) | (map_x == mid_x + 1))
            if elev_side.any():
                tile[elev_side] = 8
                active[elev_side] = False

            oob = active & ((map_x < 0) | (map_y < 0) | (map_x >= gw) | (map_y >= gh))
            if oob.any():
                tile[oob] = 1
                active[oob] = False
            if not active.any():
                break

            cx_g = np.clip(map_x, 0, gw - 1)
            cy_g = np.clip(map_y, 0, gh - 1)
            t_val = grid_arr[cy_g, cx_g]
            hit = active & (t_val != 0)
            if exit_open:
                enter_elev = active & (t_val == 3) & (~prev_in_elev)
                if enter_elev.any():
                    front_plane = enter_elev & (side == 1)
                    if front_plane.any():
                        dp = np.maximum(0.15, sdy[front_plane] - ddy[front_plane]).astype(np.float32)
                        du = px + dp * rdx[front_plane]
                        door_hit[front_plane] = True
                        door_perp[front_plane] = dp
                        door_u[front_plane] = du - np.floor(du)
                    in_elev |= enter_elev
                hit &= (t_val != 3)
            if ghost_open:
                hit_p = active & (t_val == 10)
                if hit_p.any():
                    new_p = hit_p & (~portal_hit)
                    if new_p.any():
                        pp = np.maximum(0.15, np.where(side[new_p] == 0, sdx[new_p] - ddx[new_p], sdy[new_p] - ddy[new_p])).astype(np.float32)
                        pu = np.where(side[new_p] == 0, py + pp * rdy[new_p], px + pp * rdx[new_p])
                        portal_hit[new_p] = True
                        portal_perp[new_p] = pp
                        portal_u[new_p] = pu - np.floor(pu)
                    hit &= (t_val != 10)
            in_elev &= (map_x == mid_x) & (map_y == 0)
            if hit.any():
                tile[hit] = t_val[hit]
                active[hit] = False

        perp = np.maximum(0.15, np.where(side == 0, sdx - ddx, sdy - ddy)).astype(np.float32)
        z_buf = perp

        line_h_f = (float(RAY_H) / perp).astype(np.float32)
        y_top = (mid_h - line_h_f * 0.5).astype(np.float32)
        y_bot = (mid_h + line_h_f * 0.5).astype(np.float32)

        # Ray direction grid helpers for floor/ceiling bilinear cv2.remap
        rdx_l = dir_x - plane_x
        rdy_l = dir_y - plane_y
        step_dx = (2.0 * plane_x) / float(RAY_W)
        step_dy = (2.0 * plane_y) / float(RAY_W)
        dx_row = (rdx_l + step_dx * self._col_x).astype(np.float32)
        dy_row = (rdy_l + step_dy * self._col_x).astype(np.float32)
        room_cx = gw * 0.5
        room_cy = gh * 0.5
        rug_hw = max(2.2, (gw - 2) * 0.28)
        rug_hh = max(2.2, (gh - 2) * 0.28)

        # 2. Floorcasting (hardwood planks + 512x512 woven center rug with anti-aliased edge!)
        f_rows = RAY_H - mid_h
        f_start = max(0, min(f_rows, int(math.floor(float(y_bot.min()))) - mid_h - 1))
        if f_start < f_rows:
            p_f = np.maximum(0.5, np.arange(f_start, f_rows, dtype=np.float32) + 0.5)[:, None]
            row_dist = self._pos_z / p_f
            fx = px + row_dist * dx_row
            fy = py + row_dist * dy_row
            m1 = ((fx - np.floor(fx)) * TEX_SIZE).astype(np.float32)
            m2 = ((fy - np.floor(fy)) * TEX_SIZE).astype(np.float32)
            sf = cv2.remap(fl_tex, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            # Smooth anti-aliased rug border & subtle grounded drop shadow on hardwood planks
            edge_m = np.minimum(rug_hw - np.abs(fx - room_cx), rug_hh - np.abs(fy - room_cy))
            rug_rows = np.any(edge_m > -0.05, axis=1)
            if rug_rows.any():
                r_idx = np.nonzero(rug_rows)[0]
                r0, r1 = int(r_idx[0]), int(r_idx[-1]) + 1
                em_sub = edge_m[r0:r1]
                # Soft contact shadow just outside rug edge
                sh_mask = (em_sub > -0.05) & (em_sub < 0.0)
                if sh_mask.any():
                    sh_mul = (0.76 + 0.24 * np.clip(-em_sub[sh_mask] / 0.05, 0.0, 1.0))[:, None]
                    sf[r0:r1][sh_mask] = (sf[r0:r1][sh_mask].astype(np.float32) * sh_mul).astype(np.uint8)
                rm1 = ((fx[r0:r1] - (room_cx - rug_hw)) * (RUG_SIZE / (2.0 * rug_hw))).astype(np.float32)
                rm2 = ((fy[r0:r1] - (room_cy - rug_hh)) * (RUG_SIZE / (2.0 * rug_hh))).astype(np.float32)
                sr = cv2.remap(rg_tex, rm1, rm2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                full_r = em_sub >= 0.06
                if full_r.any():
                    np.copyto(sf[r0:r1], sr, where=full_r[:, :, None])
                aa_r = (em_sub >= 0.0) & (~full_r)
                if aa_r.any():
                    alpha_r = (np.clip(em_sub[aa_r] / 0.06, 0.0, 1.0) * 256.0).astype(np.uint16)[:, None]
                    dst_aa = sf[r0:r1][aa_r].astype(np.uint16)
                    src_aa = sr[aa_r].astype(np.uint16)
                    sf[r0:r1][aa_r] = ((src_aa * alpha_r + dst_aa * (256 - alpha_r)) >> 8).astype(np.uint8)

            # Polished dark-charcoal granite elevator floor + smooth brushed-aluminum sill (zero shimmer!)
            if exit_open:
                in_elev_f = (fy < 1.0) & (fx >= float(mid_x)) & (fx <= float(mid_x + 1))
                if in_elev_f.any():
                    ef_x = fx[in_elev_f] - float(mid_x)
                    ef_y = fy[in_elev_f]
                    tile_seam = (np.abs((ef_x * 2.0) - np.round(ef_x * 2.0)) < 0.025) | (
                        np.abs((ef_y * 2.0) - np.round(ef_y * 2.0)) < 0.025
                    )
                    ef_col = np.empty((ef_x.size, 3), dtype=np.uint8)
                    ef_col[:, 0] = np.where(tile_seam, 46, 68)
                    ef_col[:, 1] = np.where(tile_seam, 48, 70)
                    ef_col[:, 2] = np.where(tile_seam, 52, 74)
                    sill_edge = (ef_y >= 0.89) & (ef_y < 0.91)
                    if sill_edge.any():
                        ef_col[sill_edge] = (92, 98, 106)
                    sill_m = ef_y >= 0.91
                    if sill_m.any():
                        ef_col[sill_m] = (156, 162, 170)
                    sf[in_elev_f] = ef_col

            fog_f = np.clip((row_dist - 1.6) / 9.8, 0.0, 0.90)
            dim_f = max(0.18, 1.0 - blackout_alpha * 0.85)
            wf_fog = np.clip(fog_f * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
            wf_tex = np.clip((1.0 - fog_f) * dim_f * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
            wf_add = wf_fog * fog_col_u16
            lit_f = (sf.astype(np.uint16) * wf_tex + wf_add) >> 8
            buf[mid_h + f_start:, :] = np.minimum(lit_f, 255).astype(np.uint8)

        # 3. Ceilingcasting (smooth drywall + anti-aliased frosted dome lamps)
        c_end = max(0, min(mid_h, int(math.ceil(float(y_top.max()))) + 1))
        if c_end > 0:
            p_c = np.maximum(0.5, (mid_h - np.arange(c_end, dtype=np.float32) - 0.5))[:, None]
            row_dist_c = self._pos_z / p_c
            cx = (px + row_dist_c * dx_row) * 0.42
            cy = (py + row_dist_c * dy_row) * 0.42
            cm1 = ((cx - np.floor(cx)) * TEX_SIZE).astype(np.float32)
            cm2 = ((cy - np.floor(cy)) * TEX_SIZE).astype(np.float32)
            sc = cv2.remap(cl_tex, cm1, cm2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            # Warm glowing backlit frosted ceiling panel inside the open 3D elevator cabin
            if exit_open:
                cx_w = px + row_dist_c * dx_row
                cy_w = py + row_dist_c * dy_row
                in_elev_c = (cy_w < 1.0) & (cx_w >= float(mid_x)) & (cx_w <= float(mid_x + 1))
                if in_elev_c.any():
                    ec_x = cx_w[in_elev_c] - float(mid_x)
                    ec_y = cy_w[in_elev_c]
                    panel_m = (ec_x >= 0.15) & (ec_x <= 0.85) & (ec_y >= 0.15) & (ec_y <= 0.85)
                    ec_col = np.empty((ec_x.size, 3), dtype=np.uint8)
                    ec_col[:, 0] = np.where(panel_m, 248, 86)
                    ec_col[:, 1] = np.where(panel_m, 242, 92)
                    ec_col[:, 2] = np.where(panel_m, 224, 98)
                    sc[in_elev_c] = ec_col
            fog_c = np.clip((row_dist_c - 1.6) / 9.8, 0.0, 0.90)
            dim_c = max(0.16, 1.0 - blackout_alpha * 0.86)
            wc_fog = np.clip(fog_c * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
            wc_tex = np.clip((1.0 - fog_c) * dim_c * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
            wc_add = wc_fog * fog_col_u16
            lit_c = (sc.astype(np.uint16) * wc_tex + wc_add) >> 8
            buf[:c_end, :] = np.minimum(lit_c, 255).astype(np.uint8)

        # 4. Bilinear Wall Casting + Analytical Sub-Pixel Edge Anti-Aliasing
        wall_x = np.where(side == 0, py + perp * rdy, px + perp * rdx)
        wall_x = wall_x - np.floor(wall_x)
        u_tex = np.clip(wall_x * (TEX_SIZE - 1.0), 0.5, TEX_SIZE - 1.5).astype(np.float32)
        tile_clamped = np.where((tile >= 1) & (tile <= 10), tile, 1).astype(np.float32)

        min_y = max(0, int(math.floor(float(y_top.min()))))
        max_y = min(RAY_H, int(math.ceil(float(y_bot.max()))))
        if max_y > min_y:
            wh = max_y - min_y
            yy = self._yy_full[min_y:max_y]
            lh_safe = np.maximum(1.0, line_h_f)[None, :]
            v_norm = (yy - y_top[None, :]) / lh_safe
            v_tex = np.clip(v_norm * (TEX_SIZE - 1.0), 0.5, TEX_SIZE - 1.5)
            wm_x = np.broadcast_to(u_tex[None, :], (wh, RAY_W)).astype(np.float32)
            wm_y = (tile_clamped[None, :] * TEX_SIZE + v_tex).astype(np.float32)
            sw = cv2.remap(wall_atlas, wm_x, wm_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            # Vertical AO (subtle crown molding & floor contact shadow) + N/S shade + fog
            ao = np.where(
                v_norm < 0.07,
                0.86 + (np.clip(v_norm, 0.0, 0.07) / 0.07) * 0.14,
                np.where(v_norm > 0.90, 1.0 - (np.clip(v_norm - 0.90, 0.0, 0.10) / 0.10) * 0.22, 1.0),
            ).astype(np.float32)
            is_cabin_w = (tile == 7) | (tile == 8)
            shade = np.where(is_cabin_w, 1.55, np.where(side == 1, 0.88, 1.0)).astype(np.float32)
            fog_w = np.clip((perp - 1.6) / 9.8, 0.0, 0.90).astype(np.float32)
            fog_w = np.where(is_cabin_w, fog_w * 0.22, fog_w).astype(np.float32)
            dim_w = max(0.18, 1.0 - blackout_alpha * 0.85)
            col_mul = (shade * dim_w * (1.0 - fog_w))[None, :]
            w_tex = np.clip(ao * col_mul * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
            w_add = (np.clip(fog_w * 256.0, 0.0, 256.0).astype(np.uint16)[None, :, None]) * fog_col_u16
            lit_w = np.minimum((sw.astype(np.uint16) * w_tex + w_add) >> 8, 255).astype(np.uint8)

            # Analytical vertical sub-pixel coverage eliminates staircase edges on top/bottom of walls
            cov = np.clip(np.minimum(yy + 1.0 - y_top[None, :], y_bot[None, :] - yy), 0.0, 1.0)
            sub = buf[min_y:max_y]
            full_mask = cov >= 0.999
            if full_mask.any():
                np.copyto(sub, lit_w, where=full_mask[:, :, None])
            edge_mask = (cov > 0.001) & (~full_mask)
            if edge_mask.any():
                c_u16 = (cov[edge_mask] * 256.0).astype(np.uint16)[:, None]
                src_e = lit_w[edge_mask].astype(np.uint16)
                dst_e = sub[edge_mask].astype(np.uint16)
                sub[edge_mask] = ((src_e * c_u16 + dst_e * (256 - c_u16)) >> 8).astype(np.uint8)

        # Pass B: Composite Elevator Portal Frame (Green LED) + Sliding Steel Doors over open cabin
        if exit_open and door_hit.any():
            open_frac = max(0.0, min(1.0, float(exit_open_anim)))
            u_left = 44.0 / 256.0
            u_right = 212.0 / 256.0
            v_head = 56.0 / 256.0
            gap_half = 0.308 * open_frac
            d_cols = np.nonzero(door_hit)[0]
            dp_d = door_perp[d_cols]
            lh_d = (float(RAY_H) / dp_d).astype(np.float32)
            yt_d = (mid_h - lh_d * 0.5).astype(np.float32)
            yb_d = (mid_h + lh_d * 0.5).astype(np.float32)
            d_min_y = max(0, int(math.floor(float(yt_d.min()))))
            d_max_y = min(RAY_H, int(math.ceil(float(yb_d.max()))))
            if d_max_y > d_min_y:
                yy_d = self._yy_full[d_min_y:d_max_y]
                v_d = (yy_d - yt_d[None, :]) / np.maximum(1.0, lh_d)[None, :]
                u_d = door_u[d_cols][None, :]
                is_frame = (u_d < u_left) | (u_d > u_right) | (v_d < v_head)
                is_ldoor = (~is_frame) & (u_d < 0.50 - gap_half)
                is_rdoor = (~is_frame) & (u_d > 0.50 + gap_half)
                solid_d = is_frame | is_ldoor | is_rdoor
                if solid_d.any():
                    u_src = np.where(
                        is_frame, u_d,
                        np.where(
                            is_ldoor, np.clip(u_d + gap_half, u_left, 0.498),
                            np.clip(u_d - gap_half, 0.502, u_right),
                        ),
                    )
                    tile_d = np.where(is_frame, 9.0, 3.0).astype(np.float32)
                    wm_x_d = np.clip(u_src * (TEX_SIZE - 1.0), 0.5, TEX_SIZE - 1.5).astype(np.float32)
                    wm_y_d = (tile_d * TEX_SIZE + np.clip(v_d * (TEX_SIZE - 1.0), 0.5, TEX_SIZE - 1.5)).astype(np.float32)
                    sd = cv2.remap(wall_atlas, wm_x_d, wm_y_d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    ao_d = np.where(
                        v_d < 0.07,
                        0.86 + (np.clip(v_d, 0.0, 0.07) / 0.07) * 0.14,
                        np.where(v_d > 0.90, 1.0 - (np.clip(v_d - 0.90, 0.0, 0.10) / 0.10) * 0.22, 1.0),
                    ).astype(np.float32)
                    fog_d = np.clip((dp_d - 1.6) / 9.8, 0.0, 0.88).astype(np.float32)
                    dim_w = max(0.18, 1.0 - blackout_alpha * 0.85)
                    col_mul_d = (0.88 * dim_w * (1.0 - fog_d))[None, :]
                    w_tex_d = np.clip(ao_d * col_mul_d * 256.0, 0.0, 256.0).astype(np.uint16)[:, :, None]
                    w_add_d = (np.clip(fog_d * 256.0, 0.0, 256.0).astype(np.uint16)[None, :, None]) * fog_col_u16
                    lit_d = np.minimum((sd.astype(np.uint16) * w_tex_d + w_add_d) >> 8, 255).astype(np.uint8)

                    cov_d = np.clip(np.minimum(yy_d + 1.0 - yt_d[None, :], yb_d[None, :] - yy_d), 0.0, 1.0)
                    sub_d = buf[d_min_y:d_max_y, d_cols]
                    full_d = solid_d & (cov_d >= 0.999)
                    if full_d.any():
                        np.copyto(sub_d, lit_d, where=full_d[:, :, None])
                    edge_d = solid_d & (cov_d > 0.001) & (~full_d)
                    if edge_d.any():
                        cd_u16 = (cov_d[edge_d] * 256.0).astype(np.uint16)[:, None]
                        src_ed = lit_d[edge_d].astype(np.uint16)
                        dst_ed = sub_d[edge_d].astype(np.uint16)
                        sub_d[edge_d] = ((src_ed * cd_u16 + dst_ed * (256 - cd_u16)) >> 8).astype(np.uint8)
                    buf[d_min_y:d_max_y, d_cols] = sub_d

        # Pass C: Translucent Rippling Cyan-Violet Ghost Portal Curtain when Otherworld/Wink open
        if ghost_open and portal_hit.any():
            p_cols = np.nonzero(portal_hit)[0]
            pp_p = portal_perp[p_cols]
            lh_p = (float(RAY_H) / pp_p).astype(np.float32)
            yt_p = (mid_h - lh_p * 0.5).astype(np.float32)
            yb_p = (mid_h + lh_p * 0.5).astype(np.float32)
            p_min_y = max(0, int(math.floor(float(yt_p.min()))))
            p_max_y = min(RAY_H, int(math.ceil(float(yb_p.max()))))
            if p_max_y > p_min_y:
                yy_p = self._yy_full[p_min_y:p_max_y]
                v_p = (yy_p - yt_p[None, :]) / np.maximum(1.0, lh_p)[None, :]
                u_p = portal_u[p_cols][None, :]
                in_p = (v_p >= 0.0) & (v_p <= 1.0)
                if in_p.any():
                    edge_p = (u_p < 0.08) | (u_p > 0.92) | (v_p < 0.06) | (v_p > 0.94)
                    wave_p = 0.5 + 0.5 * np.sin(v_p * 26.0 - now * 9.0 + u_p * 14.0)
                    p_rgb = np.empty((p_max_y - p_min_y, len(p_cols), 3), dtype=np.float32)
                    p_rgb[:, :, 0] = np.where(edge_p, 118.0, 56.0 + 78.0 * wave_p)
                    p_rgb[:, :, 1] = np.where(edge_p, 248.0, 178.0 + 56.0 * (1.0 - wave_p))
                    p_rgb[:, :, 2] = 255.0
                    alpha_p = np.where(edge_p, 0.78, 0.28 + 0.16 * wave_p) * other_w
                    sub_p = buf[p_min_y:p_max_y, p_cols]
                    a_u16 = np.clip(alpha_p[in_p] * 256.0, 0.0, 256.0).astype(np.uint16)[:, None]
                    src_ep = p_rgb[in_p].astype(np.uint16)
                    dst_ep = sub_p[in_p].astype(np.uint16)
                    sub_p[in_p] = ((src_ep * a_u16 + dst_ep * (256 - a_u16)) >> 8).astype(np.uint8)
                    buf[p_min_y:p_max_y, p_cols] = sub_p

        # Fast vectorized Tactical Flashlight (1/4-res cached radial cone + battery scaling)
        bat_mul = 0.48 + 0.52 * max(0.0, min(1.0, battery_level))
        if battery_level < 0.28 and math.sin(now * 34.0) > 0.72:
            bat_mul *= 0.68
        fl_strength = max(
            0.08,
            ((1.0 - flicker * 0.78) * (1.0 - blackout_alpha * 0.92) * (1.0 - flash_dim * 0.58)
            + flash_boost * 1.15) * (1.0 + (flashlight_scale - 1.0) * 0.55) * bat_mul,
        )
        amb = max(0.04, 0.24 * (1.0 - blackout_alpha * 0.95) * (1.0 - flicker * 0.45))
        fl_key = (int(round(fl_ox * 40.0)), int(round(fl_oy * 40.0)), int(round(flashlight_scale * 20.0)))
        if fl_key != self._fl_cache_key or self._fl_beam_cache is None:
            ax_d = self._fl_ax - fl_ox
            ay_d = self._fl_ay - fl_oy
            inv_sc2 = 1.0 / max(0.5, flashlight_scale * flashlight_scale)
            r2 = (ax_d * ax_d + ay_d * ay_d) * inv_sc2
            beam_lo = np.exp(r2 * -3.1) * 1.38 + np.exp(r2 * -0.72) * 0.44
            self._fl_beam_cache = cv2.resize(beam_lo, (RAY_W, RAY_H), interpolation=cv2.INTER_LINEAR)
            self._fl_cache_key = fl_key
        l_base = amb + self._fl_beam_cache * fl_strength + shock_flash * 0.40
        r_tint = 128.0 * (1.00 + (0.08 if level.theme == "bunker" else 0.0)) * (1.0 - 0.42 * other_w)
        g_tint = 128.0 * (1.02 if level.theme != "bunker" else 0.92) * (1.0 + 0.08 * other_w)
        b_tint = 128.0 * (1.06 if level.theme == "lab" else (1.02 if level.theme == "containment" else 0.90)) * (1.0 + 0.42 * other_w)
        l_u8 = self._l_rgb_u8
        sweep_ax = math.sin(now * 2.6) * 1.35
        if blackout_alpha > 0.35:
            # Rotating crimson emergency searchlight sweeping through blackout darkness!
            sweep_col = np.exp(-(((self._fl_ax_full - sweep_ax) / 0.28) ** 2))
            l_u8[:, :, 0] = np.clip(l_base * r_tint + alarm_pulse * 44.0 + sweep_col * (blackout_alpha * 115.0), 0.0, 255.0).astype(np.uint8)
            l_u8[:, :, 1] = np.clip(l_base * g_tint + sweep_col * (blackout_alpha * 18.0), 0.0, 255.0).astype(np.uint8)
            l_u8[:, :, 2] = np.clip(l_base * b_tint + sweep_col * (blackout_alpha * 18.0), 0.0, 255.0).astype(np.uint8)
        else:
            l_u8[:, :, 0] = np.clip(l_base * r_tint + alarm_pulse * 44.0, 0.0, 255.0).astype(np.uint8)
            l_u8[:, :, 1] = np.clip(l_base * g_tint, 0.0, 255.0).astype(np.uint8)
            l_u8[:, :, 2] = np.clip(l_base * b_tint, 0.0, 255.0).astype(np.uint8)
        cv2.multiply(buf, l_u8, dst=buf, scale=1.0 / 128.0)

        # Fast vectorized Chromatic Aberration (RGB split) on shock or high fear
        shift_px = int(min(10, shock_flash * 9.0 + max(0.0, fear_level - 0.45) * 4.5))
        if shift_px >= 1:
            r_tmp = buf[:, :-shift_px, 0].copy()
            buf[:, shift_px:, 0] = r_tmp
            b_tmp = buf[:, shift_px:, 2].copy()
            buf[:, :-shift_px, 2] = b_tmp

        # Smooth-upscale 640x360 buffer to crisp 1280x720 (exact 2x ratio; 3D shake via render_angle)
        pygame.surfarray.blit_array(self._ray_surf, np.swapaxes(buf, 0, 1))
        pygame.transform.smoothscale(self._ray_surf, (SCREEN_W, SCREEN_H), screen)

        # Prepare Z-sorted 3D billboard sprites (60 FPS Articulated Hollow Stalker, Mission Props)
        sprites: List[Tuple[float, float, float, pygame.Surface, float, float, str, float, Optional[Monster173], Optional[Tuple[Tuple[float, float], Tuple[float, float]]]]] = []
        for m in monsters:
            mspr, m_eyes = self._get_monster_sprite(m, now)
            m_hs = 1.08 + 0.045 * m.lunge_flash + 0.014 * m.move_blend
            m_lift = (m.jolt_charge - 0.65) * 0.035 if m.jolt_charge > 0.65 else 0.0
            sprites.append((m.dist, m.x, m.y, mspr, m_hs, m_lift, "monster", 0.0, m, m_eyes))
        pulse = math.sin(now * 4.5) * 0.03
        for ox, oy, state_kind, prog in objectives_render:
            spr = self.terminal_sprites.get(state_kind, self.terminal_sprites["active"])
            lift = (0.04 + pulse) if state_kind in ("zone", "fuse") else 0.04
            hs = 0.86 if state_kind == "fuse_panel" else (0.82 if state_kind == "zone" else 0.68)
            sprites.append((math.hypot(ox - px, oy - py), ox, oy, spr, hs, lift, state_kind, prog, None, None))
        for pkx, pky, pkind, pk_rev in pickups_render:
            sp_key = f"pickup_{pkind}"
            spr = self.terminal_sprites.get(sp_key)
            if spr is None:
                continue
            pk_d = math.hypot(pkx - px, pky - py)
            pk_alpha_tag = 1.0 if (pk_rev or echo_alpha > 0.02 or pk_d < 2.4) else 0.24
            sprites.append((pk_d, pkx, pky, spr, 0.56, 0.14 + pulse * 0.9, sp_key, pk_alpha_tag, None, None))
        sprites.sort(key=lambda sp: sp[0], reverse=True)

        inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y)
        col_px = SCREEN_W / RAY_W
        mid_screen_y = int(SCREEN_H * 0.5 + bob_px)
        dark_eyes: List[Tuple[int, int, int]] = []
        blackout_snapshots: List[Tuple[pygame.Surface, int, int]] = []
        fl_cx = SCREEN_W * (0.5 + fl_ox / 2.9)
        fl_cy = SCREEN_H * (0.5 + fl_oy / 2.0)
        sweep_px = SCREEN_W * (0.5 + sweep_ax / 2.9)

        # Subtle emerald beacon bloom at open elevator doorway
        if exit_open:
            edx, edy = level.exit_pos[0] - px, level.exit_pos[1] - py
            etx = inv_det * (dir_y * edx - dir_x * edy)
            ety = inv_det * (-plane_y * edx + plane_x * edy)
            if ety > 0.4:
                ecx = int((SCREEN_W * 0.5) * (1.0 + etx / ety))
                gs = max(48, min(320, int(190.0 / ety)))
                g_ex = pygame.transform.smoothscale(self._glow_surfs["exit"], (gs, gs))
                screen.blit(g_ex, (ecx - gs // 2, mid_screen_y - gs // 2), special_flags=pygame.BLEND_RGB_ADD)

        for _d, sx, sy, spr, height_scale, y_lift, kind, prog, mon_ref, mon_eyes in sprites:
            dx = sx - px
            dy = sy - py
            trans_x = inv_det * (dir_y * dx - dir_x * dy)
            trans_y = inv_det * (-plane_y * dx + plane_x * dy)
            if kind != "monster":
                if trans_y <= 0.26:
                    continue
            elif trans_y <= 0.18:
                continue
            screen_cx = int((SCREEN_W * 0.5) * (1.0 + trans_x / trans_y))
            spr_h = int(abs(SCREEN_H / trans_y) * height_scale)
            if spr_h <= 6:
                continue
            max_h = int(SCREEN_H * (1.35 if kind != "monster" else 1.95))
            if spr_h > max_h:
                spr_h = max_h
            spr_w = max(4, int(spr_h * (spr.get_width() / max(1, spr.get_height()))))
            if kind == "monster" and mon_ref is not None:
                # Keep planted feet rock-solid (no sinusoidal foot-slide); vibrate only on Psychic Jolt!
                mon_dx = 0
                if mon_ref.jolt_charge > 0.55:
                    mon_dx += int(math.sin(now * 58.0 + mon_ref.variant) * min(6.0, (mon_ref.jolt_charge - 0.55) * 14.0))
                if mon_ref.jolt_flash > 0.0:
                    mon_dx += int(math.sin(now * 72.0) * 5.0 * mon_ref.jolt_flash)
                screen_cx += mon_dx
            top_y = mid_screen_y - spr_h // 2 + int((y_lift * SCREEN_H) / trans_y)
            left_x = screen_cx - spr_w // 2
            if left_x >= SCREEN_W or left_x + spr_w <= 0:
                continue

            if kind != "monster" or spr_h <= 560:
                scaled = pygame.transform.smoothscale(spr, (spr_w, spr_h))
            else:
                scaled = pygame.transform.scale(spr, (spr_w, spr_h))

            # Smoothly fade non-monster consoles out when walking right through them (zero pop-in/out!)
            close_alpha = 255
            if kind != "monster" and trans_y < 0.62:
                close_alpha = int(255 * max(0.0, min(1.0, (trans_y - 0.26) / 0.36)))
                if close_alpha < 8:
                    continue

            if kind == "monster":
                if mon_ref is not None and mon_ref.flash_stun_timer > 0.0:
                    # Bright cold white-cyan flash-stun glare
                    scaled.fill((230, 252, 255, 255), special_flags=pygame.BLEND_RGBA_MULT)
                elif blackout_alpha > 0.35:
                    red_hit = math.exp(-(((screen_cx - sweep_px) / (SCREEN_W * 0.16)) ** 2))
                    if red_hit > 0.12:
                        snap_s = scaled.copy()
                        snap_s.fill(
                            (int(255 * min(1.0, 0.25 + red_hit * 0.95)), int(48 * red_hit), int(52 * red_hit), 255),
                            special_flags=pygame.BLEND_RGBA_MULT,
                        )
                        blackout_snapshots.append((snap_s, left_x, top_y))
                    scaled.fill((28, 10, 12, 255), special_flags=pygame.BLEND_RGBA_MULT)
                else:
                    # Real-time flashlight cone shading on monster sprite!
                    ang_d2 = ((screen_cx - fl_cx) / (SCREEN_W * 0.26)) ** 2 + ((mid_screen_y - fl_cy) / (SCREEN_H * 0.40)) ** 2
                    beam_hit = math.exp(-ang_d2 * 1.35) * fl_strength
                    dist_lit = max(0.20, 1.0 - max(0.0, (trans_y - 1.4) / 10.5))
                    mon_lit = max(0.18, min(1.0, (0.24 + 0.98 * beam_hit) * dist_lit + shock_flash * 0.45))
                    dim_r = int(255 * min(1.0, mon_lit * (1.0 + alarm_pulse * 0.25)))
                    dim_g = int(255 * min(1.0, mon_lit * (0.98 if beam_hit > 0.2 else 0.90)))
                    dim_b = int(255 * min(1.0, mon_lit * (1.02 if beam_hit > 0.2 else 0.94)))
                    scaled.fill((dim_r, dim_g, dim_b, 255), special_flags=pygame.BLEND_RGBA_MULT)
            else:
                fog_s = max(0.0, min(0.55, (trans_y - 2.4) / 12.0))
                pk_a = int(close_alpha * (prog if kind.startswith("pickup_") else 1.0))
                if fog_s > 0.05 or pk_a < 255:
                    dim = int(255 * (1.0 - fog_s)) if fog_s > 0.05 else 255
                    scaled.fill((dim, dim, dim, pk_a), special_flags=pygame.BLEND_RGBA_MULT)

            # Column-slice Z-buffer clipping so walls strictly occlude monster/stations!
            r_start = max(0, int(left_x / col_px))
            r_end = min(RAY_W, int((left_x + spr_w) / col_px) + 1)
            span_start = None
            any_visible = False
            for rc in range(r_start, r_end + 1):
                visible = (rc < r_end) and (trans_y < float(z_buf[rc]))
                if visible and span_start is None:
                    span_start = rc
                elif (not visible) and span_start is not None:
                    x0 = max(0, int(span_start * col_px))
                    x1 = min(SCREEN_W, int(rc * col_px))
                    src_x0 = max(0, x0 - left_x)
                    src_w = min(spr_w - src_x0, x1 - x0)
                    if src_w > 0:
                        screen.blit(scaled, (max(x0, left_x), top_y), area=pygame.Rect(src_x0, 0, src_w, spr_h))
                        any_visible = True
                    span_start = None

            if not any_visible:
                continue

            # Colored additive light bloom around active mission consoles & revealed pickups
            if kind in ("active", "cyan", "retina", "reactor", "zone", "fuse", "fuse_panel", "phantom", "pickup_battery", "pickup_flash", "pickup_adrenaline") and blackout_alpha < 0.7:
                if kind.startswith("pickup_") and prog < 0.5:
                    pass
                else:
                    glow_base = self._glow_surfs.get(kind)
                    if glow_base is not None:
                        pulse_s = 1.0 + 0.14 * math.sin(now * 4.2 + sx * 1.3)
                        gsz = max(44, min(260, int(spr_w * 1.95 * pulse_s)))
                        g_img = pygame.transform.smoothscale(glow_base, (gsz, gsz))
                        screen.blit(g_img, (screen_cx - gsz // 2, top_y + int(spr_h * 0.34) - gsz // 2), special_flags=pygame.BLEND_RGB_ADD)

            # Floating progress bar above active mission station
            if kind in ("active", "cyan", "retina", "reactor", "zone", "fuse", "fuse_panel") and prog > 0.01:
                bw = max(48, min(120, int(spr_w * 0.9)))
                bh = 8
                bx = max(8, min(SCREEN_W - bw - 8, screen_cx - bw // 2))
                by = max(12, top_y - 14)
                pcol = (
                    (96, 222, 214) if kind == "cyan"
                    else ((214, 118, 255) if kind == "retina"
                          else ((242, 108, 68) if kind == "reactor"
                                else ((104, 236, 162) if kind == "zone" else (240, 192, 86))))
                )
                pygame.draw.rect(screen, (12, 16, 20), (bx - 2, by - 2, bw + 4, bh + 4), border_radius=4)
                pygame.draw.rect(screen, pcol, (bx, by, int(bw * min(1.0, prog)), bh), border_radius=3)

            # Dynamic monster eye glow, Stare-Burn UV lock-on reticle, flash-stun bar & jolt bar
            if kind == "monster" and mon_ref is not None and mon_ref.in_fov and mon_ref.los_clear:
                (lu, lv), (ru, rv) = mon_eyes if mon_eyes is not None else self.pose_eyes_uv[mon_ref.pose_idx % len(self.pose_eyes_uv)]
                el_x, el_y = left_x + int(spr_w * lu), top_y + int(spr_h * lv)
                er_x, er_y = left_x + int(spr_w * ru), top_y + int(spr_h * rv)
                head_x, head_y = (el_x + er_x) // 2, (el_y + er_y) // 2

                # Contracting cyan-white UV Stare-Burn lock-on reticle + crackling 3D psychic tether arcs!
                if mon_ref.stare_burn > 0.05 and blackout_alpha < 0.35:
                    sb = min(1.0, mon_ref.stare_burn)
                    rad_uv = max(18, int(spr_w * (0.42 - 0.18 * sb)))
                    col_uv = (int(120 + 135 * sb), 248, 255)
                    pygame.draw.circle(screen, col_uv, (head_x, head_y), rad_uv, 2)
                    arc_rect = pygame.Rect(head_x - rad_uv - 6, head_y - rad_uv - 6, (rad_uv + 6) * 2, (rad_uv + 6) * 2)
                    spin = now * (3.5 + sb * 7.0)
                    pygame.draw.arc(screen, (255, 255, 255), arc_rect, spin, spin + math.tau * sb, 3)
                    # 3 crackling UV psychic tether arcs converging from screen edges onto head
                    for ti_b, (bx0, by0) in enumerate(((120, SCREEN_H - 18), (SCREEN_W - 120, SCREEN_H - 18), (SCREEN_W // 2, SCREEN_H - 10))):
                        jit = math.sin(now * 44.0 + ti_b * 2.1) * (10.0 + 14.0 * sb)
                        mx_b = int((bx0 + head_x) * 0.5 + jit)
                        my_b = int((by0 + head_y) * 0.5 - 24.0 + math.cos(now * 38.0 + ti_b) * 12.0)
                        pygame.draw.lines(screen, col_uv, False, [(bx0, by0), (mx_b, my_b), (head_x, head_y)], 2)

                # Pulsing cyan/crimson WINK-PARRY COUNTER RING when jolt_charge >= 0.50!
                if mon_ref.jolt_charge >= 0.50 and blackout_alpha < 0.35:
                    pr_pulse = 0.5 + 0.5 * math.sin(now * 24.0)
                    pr_r = max(24, int(spr_w * (0.48 + 0.12 * pr_pulse)))
                    pr_col = (118, 252, 255) if pr_pulse > 0.5 else (255, 76, 86)
                    pygame.draw.circle(screen, pr_col, (head_x, head_y), pr_r, 3)
                    p_txt = self._echo_font.render("NHÁY 1 MẮT [X] — PHẢN ĐÒN!", True, (172, 255, 255))
                    screen.blit(p_txt, (head_x - p_txt.get_width() // 2, max(10, head_y - pr_r - 22)))

                if mon_ref.flash_stun_timer > 0.0:
                    sw_bar = max(48, min(108, spr_w))
                    sx_bar = max(8, min(SCREEN_W - sw_bar - 8, screen_cx - sw_bar // 2))
                    sy_bar = max(8, top_y - 18)
                    pygame.draw.rect(screen, (8, 22, 26), (sx_bar - 1, sy_bar - 1, sw_bar + 2, 7), border_radius=3)
                    pygame.draw.rect(screen, (118, 248, 255), (sx_bar, sy_bar, int(sw_bar * min(1.0, mon_ref.flash_stun_timer / 2.2)), 5), border_radius=2)
                elif mon_ref.jolt_charge > 0.25 or mon_ref.jolt_flash > 0.05:
                    jw = max(44, min(100, spr_w))
                    jx = max(8, min(SCREEN_W - jw - 8, screen_cx - jw // 2))
                    jy = max(8, top_y - 12)
                    pygame.draw.rect(screen, (20, 10, 12), (jx - 1, jy - 1, jw + 2, 6), border_radius=3)
                    if mon_ref.jolt_flash > 0.05:
                        fw = int(jw * min(1.0, mon_ref.jolt_flash))
                        fc = (255, int(120 + 135 * mon_ref.jolt_flash), int(80 + 160 * mon_ref.jolt_flash))
                        pygame.draw.rect(screen, fc, (jx, jy, fw, 4), border_radius=2)
                    else:
                        if mon_ref.jolt_charge > 0.78:
                            pulse_j = 0.5 + 0.5 * math.sin(now * 28.0)
                            jc = (255, int(92 + 120 * pulse_j), int(58 + 110 * pulse_j))
                        else:
                            jc = (255, 86, 62)
                        pygame.draw.rect(screen, jc, (jx, jy, int(jw * min(1.0, mon_ref.jolt_charge)), 4), border_radius=2)
                eye_rad = max(2, min(6 if mon_ref.enraged else 4, int(spr_w * (0.028 if mon_ref.enraged else 0.018))))
                if blackout_alpha > 0.35:
                    dark_eyes.append((el_x, el_y, eye_rad))
                    dark_eyes.append((er_x, er_y, eye_rad))
                else:
                    glow_i = max(
                        0.95 if mon_ref.enraged else 0.0,
                        0.85 if (not mon_ref.is_seen) else 0.0,
                        (mon_ref.jolt_charge - 0.45) / 0.55 if mon_ref.jolt_charge > 0.45 else 0.0,
                        mon_ref.lunge_flash,
                    )
                    if glow_i > 0.14:
                        eg_c = (int(min(255, 195 + 60 * glow_i)), int(22 + 30 * min(1.0, glow_i)), 28)
                        pygame.draw.circle(screen, eg_c, (el_x, el_y), eye_rad)
                        pygame.draw.circle(screen, eg_c, (er_x, er_y), eye_rad)
                        if mon_ref.enraged:
                            pygame.draw.circle(screen, (255, 224, 212), (el_x, el_y), max(1, eye_rad // 2))
                            pygame.draw.circle(screen, (255, 224, 212), (er_x, er_y), max(1, eye_rad // 2))

        # Atmospheric dust motes + Otherworld ash + sparks + retina laser + Echo/Wink X-Ray + Blast Ring
        xray_a = max(echo_alpha, wink_alpha)
        has_fx = (blackout_alpha < 0.72 and bodycam) or bool(particles) or (retina_scan_prog > 0.01) or (xray_a > 0.02) or (blast_ring_t > 0.0)
        if has_fx:
            fx = self._fx_surf
            fx.fill((0, 0, 0, 0))
            if blackout_alpha < 0.72 and bodycam:
                for dx_n, dy_n, vx_d, vy_d, dsz, ph_d in self._dust:
                    u_m = (dx_n + vx_d * now + math.sin(now * 0.7 + ph_d) * 0.012) % 1.0
                    v_m = (dy_n + vy_d * now) % 1.0
                    mx_p = int(u_m * SCREEN_W)
                    my_p = int(v_m * SCREEN_H)
                    d_ax = (u_m * 2.0 - 1.0) * 1.45 - fl_ox
                    d_ay = (v_m * 2.0 - 1.0) - fl_oy
                    b_in = math.exp(-(d_ax * d_ax + d_ay * d_ay) * 2.4) * fl_strength
                    a_m = int(min(115.0, (12.0 + 98.0 * b_in) * (0.65 + 0.35 * math.sin(now * 3.1 + ph_d))))
                    if a_m > 10:
                        d_col = (118, 246, 255, min(180, a_m + 45)) if other_w > 0.15 else (226, 232, 236, a_m)
                        pygame.draw.circle(fx, d_col, (mx_p, my_p), dsz + (1 if other_w > 0.35 else 0))
            for p_x, p_y, p_life, p_col, p_rad in particles:
                a_p = int(max(0.0, min(1.0, p_life)) * 235)
                if a_p > 8:
                    pygame.draw.circle(fx, (p_col[0], p_col[1], p_col[2], a_p), (int(p_x), int(p_y)), max(1, int(p_rad)))
            if retina_scan_prog > 0.01:
                sy_las = int(SCREEN_H * ((now * 1.8) % 1.0))
                pygame.draw.rect(fx, (214, 92, 255, 62), (0, max(0, sy_las - 10), SCREEN_W, 20))
                pygame.draw.line(fx, (242, 182, 255, 195), (0, sy_las), (SCREEN_W, sy_las), 2)
                ring_r = int(120 + (1.0 - min(1.0, retina_scan_prog)) * 38)
                pygame.draw.circle(fx, (218, 122, 255, 118), (SCREEN_W // 2, SCREEN_H // 2), ring_r, 2)
            if blast_ring_t > 0.0:
                bt = max(0.0, min(1.0, blast_ring_t))
                br = int(28 + bt * 560)
                ba = int(max(0.0, 1.0 - bt) * 235)
                pygame.draw.circle(fx, (118, 252, 255, ba), (SCREEN_W // 2, SCREEN_H // 2), br, max(2, int(10 * (1.0 - bt))))
                if br > 36:
                    pygame.draw.circle(fx, (255, 255, 255, int(ba * 0.75)), (SCREEN_W // 2, SCREEN_H // 2), br - 18, 2)
            if xray_a > 0.02:
                ea = max(0.0, min(1.0, xray_a))
                ring_rad = int((1.0 - ea) * 780) + 18
                pygame.draw.circle(fx, (96, 240, 238, int(ea * 140)), (SCREEN_W // 2, SCREEN_H // 2), ring_rad, 3)
                # Project occluded active objectives, Shadow Pickups & Stalker footprints right through walls!
                for ox, oy, state_kind, _prog in objectives_render:
                    if state_kind not in ("active", "cyan", "retina", "reactor", "zone", "fuse", "fuse_panel", "phantom"):
                        continue
                    odx, ody = ox - px, oy - py
                    etx = inv_det * (dir_y * odx - dir_x * ody)
                    ety = inv_det * (-plane_y * odx + plane_x * ody)
                    if ety > 0.4:
                        ex_s = max(36, min(SCREEN_W - 36, int((SCREEN_W * 0.5) * (1.0 + etx / ety))))
                        ey_s = mid_screen_y
                        ocol = (
                            (96, 242, 234) if state_kind == "cyan"
                            else ((218, 122, 255) if state_kind in ("retina", "phantom")
                                  else ((255, 98, 72) if state_kind == "reactor"
                                        else ((104, 248, 168) if state_kind == "zone" else (255, 212, 88))))
                        )
                        rc_i = max(0, min(RAY_W - 1, int(ex_s / col_px)))
                        if ety >= float(z_buf[rc_i]) - 0.15:
                            dm = [(ex_s, ey_s - 14), (ex_s + 12, ey_s), (ex_s, ey_s + 14), (ex_s - 12, ey_s)]
                            pygame.draw.polygon(fx, (ocol[0], ocol[1], ocol[2], int(ea * 220)), dm, 2)
                            dist_lbl = self._echo_font.render(f"{math.hypot(odx, ody):.1f}m", True, ocol)
                            dist_lbl.set_alpha(int(ea * 230))
                            fx.blit(dist_lbl, (ex_s - dist_lbl.get_width() // 2, ey_s + 18))
                for pkx, pky, pkind, _pk_rev in pickups_render:
                    pdx, pdy = pkx - px, pky - py
                    ptx = inv_det * (dir_y * pdx - dir_x * pdy)
                    pty = inv_det * (-plane_y * pdx + plane_x * pdy)
                    if pty > 0.4:
                        px_s = max(36, min(SCREEN_W - 36, int((SCREEN_W * 0.5) * (1.0 + ptx / pty))))
                        p_lbl_txt = "PIN" if pkind == "battery" else ("FLASH" if pkind == "flash" else "BOOST")
                        p_col = (118, 248, 164) if pkind == "battery" else ((108, 246, 255) if pkind == "flash" else (120, 255, 196))
                        py_s = mid_screen_y + 26
                        pygame.draw.circle(fx, (p_col[0], p_col[1], p_col[2], int(ea * 235)), (px_s, py_s), 7, 2)
                        pl = self._echo_font.render(f"{p_lbl_txt} {math.hypot(pdx, pdy):.1f}m", True, p_col)
                        bg_r = pygame.Rect(px_s - pl.get_width() // 2 - 5, py_s + 9, pl.get_width() + 10, pl.get_height() + 4)
                        pygame.draw.rect(fx, (6, 12, 16, int(ea * 195)), bg_r, border_radius=4)
                        pl.set_alpha(int(ea * 245))
                        fx.blit(pl, (bg_r.x + 5, bg_r.y + 2))
                for m in monsters:
                    # Stalker glowing shadow-footprint trail
                    n_tr = len(m.trail_pts)
                    for ti, (tx_f, ty_f) in enumerate(m.trail_pts):
                        fdx, fdy = tx_f - px, ty_f - py
                        ftx = inv_det * (dir_y * fdx - dir_x * fdy)
                        fty = inv_det * (-plane_y * fdx + plane_x * fdy)
                        if fty > 0.5:
                            fx_s = int((SCREEN_W * 0.5) * (1.0 + ftx / fty))
                            fy_s = mid_screen_y + int((0.46 * SCREEN_H) / fty)
                            if 0 <= fx_s < SCREEN_W and 0 <= fy_s < SCREEN_H:
                                age_a = (ti + 1) / max(1, n_tr)
                                fr = max(3, min(14, int(18.0 / fty)))
                                pygame.draw.ellipse(fx, (218, 56, 138, int(ea * age_a * 175)), (fx_s - fr, fy_s - fr // 2, fr * 2, fr))
                    mdx, mdy = m.x - px, m.y - py
                    mtx = inv_det * (dir_y * mdx - dir_x * mdy)
                    mty = inv_det * (-plane_y * mdx + plane_x * mdy)
                    if mty > 0.35:
                        mx_s = max(36, min(SCREEN_W - 36, int((SCREEN_W * 0.5) * (1.0 + mtx / mty))))
                        rc_i = max(0, min(RAY_W - 1, int(mx_s / col_px)))
                        if mty >= float(z_buf[rc_i]) - 0.15 or blackout_alpha > 0.35:
                            pulse_r = int(20 + 6 * math.sin(now * 14.0))
                            pygame.draw.circle(fx, (255, 52, 58, int(ea * 235)), (mx_s, mid_screen_y), pulse_r, 3)
                            pygame.draw.circle(fx, (255, 52, 58, int(ea * 85)), (mx_s, mid_screen_y), pulse_r - 4)
                            mlbl = self._echo_font.render(f"! {m.dist:.1f}m", True, (255, 92, 96))
                            mlbl.set_alpha(int(ea * 240))
                            fx.blit(mlbl, (mx_s - mlbl.get_width() // 2, mid_screen_y + pulse_r + 4))
            screen.blit(fx, (0, 0))

        # Post-blink shock white/cold flash veil
        if shock_flash > 0.05:
            self._flash_surf.set_alpha(min(155, int(shock_flash * 140)))
            screen.blit(self._flash_surf, (0, 0))

        if blackout_alpha > 0.05:
            self._blackout_surf.set_alpha(min(212, int(blackout_alpha * 210)))
            screen.blit(self._blackout_surf, (0, 0))
            for snap_s, lx_s, ty_s in blackout_snapshots:
                screen.blit(snap_s, (lx_s, ty_s))
            for ex, ey, er in dark_eyes:
                pygame.draw.circle(screen, (255, 42, 46), (ex, ey), er)
