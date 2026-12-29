"""Minimalist 3D HUD, Mini-Map, Live Webcam PiP, Eyelids & UI for Đừng Chớp Mắt (3D)."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pygame

from config import (
    BLACK,
    DIFFICULTIES,
    DIFFICULTY_ORDER,
    SCREEN_H,
    SCREEN_W,
    STAGE_START_CHOICES,
    UI_ACCENT,
    UI_BORDER,
    UI_DANGER,
    UI_DIM,
    UI_GREEN,
    UI_TEXT,
    UI_WARN,
    WHITE,
)
from cv_engine import CVSnapshot
from entities import Monster173
from logger import SessionStats
from maps import LevelMap
from raycaster import Raycaster3D


def _load_font(names: Sequence[str], size: int, bold: bool = False) -> pygame.font.Font:
    win_fonts = r"C:\Windows\Fonts"
    for nm in names:
        p = os.path.join(win_fonts, nm)
        if os.path.exists(p):
            try:
                return pygame.font.Font(p, size)
            except Exception:
                pass
    return pygame.font.SysFont("segoeui,arial", size, bold=bold)


_RR_CACHE: Dict[Tuple[int, int, Tuple[int, ...], int, int], pygame.Surface] = {}
_RR_CACHE_MAX = 96


def _round_rect(surf: pygame.Surface, rect: pygame.Rect, color: Tuple[int, ...], radius: int = 8, width: int = 0) -> None:
    if len(color) == 4:
        key = (rect.w, rect.h, color, radius, width)
        tmp = _RR_CACHE.get(key)
        if tmp is None:
            tmp = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(tmp, color, tmp.get_rect(), width=width, border_radius=radius)
            if len(_RR_CACHE) < _RR_CACHE_MAX:
                _RR_CACHE[key] = tmp
        surf.blit(tmp, rect.topleft)
    else:
        pygame.draw.rect(surf, color, rect, width=width, border_radius=radius)


_ZONE_VI = {
    "LEFT": "TRÁI",
    "CENTER": "GIỮA",
    "RIGHT": "PHẢI",
    "AWAY": "NGOÀI",
}


class GameRenderer:
    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.w, self.h = screen.get_size()
        self.ray = Raycaster3D()
        self.f_title = _load_font(("segoeuib.ttf", "arialbd.ttf"), 62, bold=True)
        self.f_h1 = _load_font(("segoeuib.ttf", "arialbd.ttf"), 32, bold=True)
        self.f_h2 = _load_font(("segoeuib.ttf", "arialbd.ttf"), 21, bold=True)
        self.f_body = _load_font(("segoeui.ttf", "arial.ttf"), 18)
        self.f_small = _load_font(("segoeui.ttf", "arial.ttf"), 14)
        self.f_mono = _load_font(("consola.ttf", "arial.ttf"), 14)
        self._vignette = self._build_vignette()
        self._veil = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._veil.fill((6, 8, 12, 148))
        self._pause_veil = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._pause_veil.fill((4, 6, 10, 185))
        self._end_veil = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._end_veil.fill((12, 2, 4, 165))
        self._end_win_glow = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        for rad in range(520, 40, -32):
            a = int(6 + (1.0 - rad / 520.0) * 14)
            pygame.draw.circle(self._end_win_glow, (104, 236, 162, a), (self.w // 2, 180), rad)
        self._eyelid_top, self._eyelid_bot = self._build_eyelid_masks()
        self._grain_surf = self._build_grain_overlay()
        self._grain_big = pygame.transform.scale(self._grain_surf, (self.w + 24, self.h + 24)).convert_alpha()
        self._js_vignette = self._build_crimson_vignette()
        self._static_buf = np.empty((180, 320, 3), dtype=np.uint8)
        self._static_surf = pygame.Surface((320, 180))
        self._static_rng = np.random.default_rng(1739)
        self._ecg_hist: List[float] = [0.0] * 44
        self._ecg_phase: float = 0.0
        self._banner_surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._pip_surf = pygame.Surface((220, 165))
        self._edge_h_top = pygame.Surface((self.w, 54), pygame.SRCALPHA)
        self._edge_v_side = pygame.Surface((54, self.h), pygame.SRCALPHA)
        self._elev_door_l, self._elev_door_r = self._build_elev_door_surfs()
        self._elev_cabin_surf = self._build_elev_cabin_surf()
        # Soft vertical warm-white reflection band that sweeps UPWARD across doors when descending
        self._elev_sweep_surf = pygame.Surface((920, 120), pygame.SRCALPHA)
        for sy in range(120):
            dist_c = (sy - 60.0) / 36.0
            a = int(22.0 * math.exp(-(dist_c * dist_c)))
            if a > 0:
                pygame.draw.line(self._elev_sweep_surf, (238, 224, 198, a), (0, sy), (919, sy))
        self._elev_dim_veil = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._js_flash = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._hb_phase: float = 0.0
        self._last_world_t: Optional[float] = None
        self._last_dt_w: float = 0.0167
        self._vis_mission_prog: float = 0.0
        self._vis_stamina: float = 1.0
        self._fade_veil = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._menu_monster = Monster173(7.5, 4.0)

    def _build_eyelid_masks(self) -> Tuple[pygame.Surface, pygame.Surface]:
        """Pre-render organic curved upper/lower eyelids with subtle crimson backlit rim."""
        eh = 430
        yy, xx = np.mgrid[0:eh, 0:self.w].astype(np.float32)
        nx = (xx - self.w * 0.5) / (self.w * 0.56)
        arch = np.clip(1.0 - nx * nx * 0.92, 0.0, 1.0) ** 0.5 * 58.0
        # Upper eyelid covers top down to (eh - 58 + arch)
        edge_y = (eh - 58.0) - arch
        dist = edge_y - yy
        rgba_top = np.zeros((eh, self.w, 4), dtype=np.uint8)
        solid = dist >= 0.0
        rim = (dist < 0.0) & (dist > -38.0)
        rgba_top[:, :, 3] = np.where(solid, 255, np.where(rim, np.clip((1.0 + dist / 38.0) * 230.0, 0, 230), 0)).astype(np.uint8)
        # Faint warm dark-crimson skin translucency bleeding along the soft inner lid rim
        bleed = np.clip(1.0 - np.abs(dist + 8.0) / 26.0, 0.0, 1.0) * np.where(dist < 14.0, 1.0, 0.0)
        rgba_top[:, :, 0] = np.clip(bleed * 42.0, 0, 42).astype(np.uint8)
        rgba_top[:, :, 1] = np.clip(bleed * 6.0, 0, 6).astype(np.uint8)
        rgba_top[:, :, 2] = np.clip(bleed * 8.0, 0, 8).astype(np.uint8)
        top_s = pygame.image.frombuffer(rgba_top.tobytes(), (self.w, eh), "RGBA").convert_alpha()
        bot_s = pygame.transform.flip(top_s, False, True)
        return top_s, bot_s

    def _build_grain_overlay(self) -> pygame.Surface:
        """Pre-render a lightweight subtle bodycam film grain overlay (640x360 scaled once)."""
        rng = np.random.default_rng(3177)
        g = rng.integers(0, 255, (360, 640), dtype=np.uint8)
        rgba = np.empty((360, 640, 4), dtype=np.uint8)
        rgba[:, :, 0] = g
        rgba[:, :, 1] = g
        rgba[:, :, 2] = g
        rgba[:, :, 3] = rng.integers(4, 15, (360, 640), dtype=np.uint8)
        return pygame.image.frombuffer(rgba.tobytes(), (640, 360), "RGBA").convert_alpha()

    def _build_crimson_vignette(self) -> pygame.Surface:
        """Soft radial blood-red horror vignette for jumpscare (zero boxy border!)."""
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        nx = (xx - self.w * 0.5) / (self.w * 0.52)
        ny = (yy - self.h * 0.5) / (self.h * 0.52)
        r = np.sqrt(nx * nx + ny * ny)
        a = np.clip((r - 0.58) / 0.65, 0.0, 1.0) ** 1.6 * 195.0
        rgba = np.zeros((self.h, self.w, 4), dtype=np.uint8)
        rgba[:, :, 0] = 168
        rgba[:, :, 1] = 10
        rgba[:, :, 2] = 14
        rgba[:, :, 3] = a.astype(np.uint8)
        return pygame.image.frombuffer(rgba.tobytes(), (self.w, self.h), "RGBA").convert_alpha()

    def _build_elev_door_surfs(self) -> Tuple[pygame.Surface, pygame.Surface]:
        """Pre-render moody 3:17 AM weathered brushed-steel elevator door leaves (460x540)."""
        dw, dh = 460, 540
        rng = np.random.default_rng(906)
        yy = np.arange(dh, dtype=np.float32)[:, None]
        xx = np.arange(dw, dtype=np.float32)[None, :]
        v = yy / float(dh - 1)
        u = xx / float(dw - 1)
        h_brush = rng.normal(0.0, 2.2, (dh, 1)).astype(np.float32) + rng.normal(0.0, 1.1, (dh, dw)).astype(np.float32)
        surfs = []
        for is_left in (True, False):
            # Moody dark stainless steel with warm overhead ceiling specular fade & faint hand-height scuff
            refl = (
                np.exp(-(((u * 0.78 + v * 0.25 - (0.46 if is_left else 0.56)) / 0.26) ** 2)) * 22.0
                + np.exp(-((v / 0.42) ** 2)) * 26.0
            )
            scuff = np.exp(-(((v - 0.54) / 0.14) ** 2)) * np.exp(-(((u - (0.82 if is_left else 0.18)) / 0.18) ** 2)) * -10.0
            val = 76.0 + refl + scuff - 24.0 * v + h_brush
            arr = np.empty((dh, dw, 3), dtype=np.float32)
            arr[:, :, 0] = val * 0.94
            arr[:, :, 1] = val * 0.97
            arr[:, :, 2] = val * 1.02
            s = pygame.surfarray.make_surface(np.swapaxes(np.clip(arr, 0, 255).astype(np.uint8), 0, 1))
            in_edge = dw - 6 if is_left else 0
            out_edge = 0 if is_left else dw - 5
            pygame.draw.rect(s, (14, 16, 20), (in_edge, 0, 6, dh))
            pygame.draw.line(s, (164, 172, 182), (dw - 7 if is_left else 7, 0), (dw - 7 if is_left else 7, dh), 1)
            pygame.draw.rect(s, (42, 46, 52), (out_edge, 0, 5, dh))
            pygame.draw.line(s, (38, 42, 48), (0, 0), (dw, 0), 2)
            # Subtle brushed rivets near bottom kickplate & top header
            for rx in (24, dw - 24):
                for ry in (18, dh - 22):
                    pygame.draw.circle(s, (36, 40, 46), (rx, ry), 3)
                    pygame.draw.circle(s, (124, 130, 138), (rx - 1, ry - 1), 1)
            if is_left:
                pygame.draw.circle(s, (30, 34, 38), (46, 56), 5)
                pygame.draw.circle(s, (152, 158, 166), (45, 55), 2)
            surfs.append(s.convert())
        return surfs[0], surfs[1]

    def _build_elev_cabin_surf(self) -> pygame.Surface:
        """Pre-bake dark photorealistic textured cabin interior (1280x768) with transparent doorway."""
        cw, ch = 1280, 768
        pad = 24
        surf = pygame.Surface((cw, ch), pygame.SRCALPHA)
        rng = np.random.default_rng(1733)

        def _make_wood(w_p: int, h_p: int, flip_x: bool = False) -> pygame.Surface:
            yy = np.arange(h_p, dtype=np.float32)[:, None]
            xx = np.arange(w_p, dtype=np.float32)[None, :]
            u = (1.0 - xx / max(1, w_p - 1)) if flip_x else (xx / max(1, w_p - 1))
            v = yy / max(1, h_p - 1)
            grain = np.sin(xx * 0.42 + np.sin(yy * 0.025) * 1.9) * 5.0 + rng.normal(0.0, 1.4, (h_p, w_p)).astype(np.float32)
            shade = (0.58 + 0.48 * (1.0 - u)) * (0.68 + 0.36 * np.exp(-((v / 0.48) ** 2)))
            arr = np.empty((h_p, w_p, 4), dtype=np.uint8)
            arr[:, :, 0] = np.clip((66.0 + grain) * shade, 14, 130).astype(np.uint8)
            arr[:, :, 1] = np.clip((44.0 + grain * 0.72) * shade, 10, 96).astype(np.uint8)
            arr[:, :, 2] = np.clip((28.0 + grain * 0.48) * shade, 7, 70).astype(np.uint8)
            arr[:, :, 3] = 255
            return pygame.image.frombuffer(arr.tobytes(), (w_p, h_p), "RGBA").copy()

        def _make_metal(w_p: int, h_p: int, base: float = 68.0, horiz: bool = True) -> pygame.Surface:
            yy = np.arange(h_p, dtype=np.float32)[:, None]
            xx = np.arange(w_p, dtype=np.float32)[None, :]
            v = yy / max(1, h_p - 1)
            streak = rng.normal(0.0, 2.2, (h_p, 1) if horiz else (1, w_p)).astype(np.float32)
            noise = rng.normal(0.0, 1.0, (h_p, w_p)).astype(np.float32)
            val = base + streak + noise + 14.0 * np.exp(-((v / 0.45) ** 2)) - 14.0 * v
            arr = np.empty((h_p, w_p, 4), dtype=np.uint8)
            arr[:, :, 0] = np.clip(val * 0.94, 14, 175).astype(np.uint8)
            arr[:, :, 1] = np.clip(val * 0.97, 16, 180).astype(np.uint8)
            arr[:, :, 2] = np.clip(val * 1.03, 18, 188).astype(np.uint8)
            arr[:, :, 3] = 255
            return pygame.image.frombuffer(arr.tobytes(), (w_p, h_p), "RGBA").copy()

        # 1. Left & right dark walnut laminate sidewalls (masked tightly outside x=[140..1140])
        surf.blit(_make_wood(140, ch, flip_x=False), (0, 0))
        surf.blit(_make_wood(140, ch, flip_x=True), (1140, 0))
        for lx in (42, 92):
            pygame.draw.line(surf, (22, 14, 10, 255), (lx, 0), (lx, ch), 2)
        pygame.draw.polygon(surf, (32, 35, 40, 255), [(0, 646 + pad), (140, 586 + pad), (140, 636 + pad), (0, ch)])
        pygame.draw.polygon(surf, (30, 33, 38, 255), [(1280, 646 + pad), (1140, 586 + pad), (1140, 636 + pad), (1280, ch)])
        # Shadowed tubular stainless handrail on left wall
        pygame.draw.polygon(surf, (16, 12, 10, 255), [(0, 448 + pad), (124, 424 + pad), (124, 442 + pad), (0, 474 + pad)])
        pygame.draw.polygon(surf, (108, 114, 122, 255), [(0, 426 + pad), (124, 408 + pad), (124, 426 + pad), (0, 452 + pad)])
        pygame.draw.line(surf, (186, 194, 202, 255), (0, 430 + pad), (124, 411 + pad), 2)
        # Subtle steel trim strip on right wall
        pygame.draw.polygon(surf, (78, 84, 92, 255), [(1140, 148 + pad), (1280, 126 + pad), (1280, 134 + pad), (1140, 154 + pad)])

        # 2. Recessed dark steel overhead ceiling + warm fluorescent diffusers
        surf.blit(_make_metal(1280, 54 + pad, base=46.0, horiz=True), (0, 0))
        pygame.draw.polygon(surf, (226, 206, 168, 255), [(210, 0), (600, 0), (590, 44 + pad), (255, 44 + pad)])
        pygame.draw.polygon(surf, (226, 206, 168, 255), [(680, 0), (1070, 0), (1025, 44 + pad), (690, 44 + pad)])
        pygame.draw.line(surf, (96, 88, 72, 255), (255, 44 + pad), (590, 44 + pad), 2)
        pygame.draw.line(surf, (96, 88, 72, 255), (690, 44 + pad), (1025, 44 + pad), 2)
        # Soft corner AO triangles framing ceiling slope
        pygame.draw.polygon(surf, (18, 16, 14, 255), [(0, 0), (140, 54 + pad), (0, 54 + pad)])
        pygame.draw.polygon(surf, (18, 16, 14, 255), [(1280, 0), (1140, 54 + pad), (1280, 54 + pad)])

        # 3. Brushed dark-steel doorway architrave & recessed door pocket channels
        surf.blit(_make_metal(1000, 42, base=74.0, horiz=True), (140, 54 + pad))
        surf.blit(_make_metal(36, 582, base=68.0, horiz=False), (140, 54 + pad))
        surf.blit(_make_metal(36, 582, base=68.0, horiz=False), (1104, 54 + pad))
        pygame.draw.line(surf, (152, 160, 170, 255), (140, 54 + pad), (1140, 54 + pad), 2)
        pygame.draw.line(surf, (24, 28, 32, 255), (174, 95 + pad), (1106, 95 + pad), 2)
        pygame.draw.rect(surf, (16, 18, 22, 255), (172, 96 + pad, 8, 540))
        pygame.draw.rect(surf, (16, 18, 22, 255), (1100, 96 + pad, 8, 540))
        for bx, by in ((152, 66 + pad), (1126, 66 + pad), (152, 622 + pad), (1126, 622 + pad)):
            pygame.draw.circle(surf, (30, 34, 38, 255), (bx, by), 4)
            pygame.draw.circle(surf, (132, 138, 146, 255), (bx - 1, by - 1), 1)

        # 4. Dark charcoal slate-tile elevator floor & grooved aluminum sill track
        fh = ch - (636 + pad)
        fl_arr = np.empty((fh, cw, 4), dtype=np.uint8)
        yy_f = np.arange(fh, dtype=np.float32)[:, None]
        xx_f = np.arange(cw, dtype=np.float32)[None, :]
        vf = yy_f / max(1, fh - 1)
        fn = rng.normal(0.0, 2.0, (fh, cw)).astype(np.float32)
        spec_f = np.exp(-(((xx_f - 640.0) / 380.0) ** 2)) * np.exp(-((vf / 0.55) ** 2)) * 22.0
        fv = 32.0 + spec_f - 6.0 * vf + fn
        fl_arr[:, :, 0] = np.clip(fv * 0.96, 12, 84).astype(np.uint8)
        fl_arr[:, :, 1] = np.clip(fv * 0.98, 14, 86).astype(np.uint8)
        fl_arr[:, :, 2] = np.clip(fv * 1.04, 16, 92).astype(np.uint8)
        fl_arr[:, :, 3] = 255
        surf.blit(pygame.image.frombuffer(fl_arr.tobytes(), (cw, fh), "RGBA").copy(), (0, 636 + pad))
        for frac in (0.25, 0.50, 0.75):
            pygame.draw.line(surf, (18, 20, 24, 255), (int(1280 * frac), ch), (int(140 + 1000 * frac), 636 + pad), 2)
        pygame.draw.line(surf, (18, 20, 24, 255), (76, 678 + pad), (1204, 678 + pad), 2)
        # Grooved brushed-aluminum sill track
        surf.blit(_make_metal(1000, 14, base=98.0, horiz=True), (140, 636 + pad))
        pygame.draw.line(surf, (176, 184, 192, 255), (140, 636 + pad), (1140, 636 + pad), 1)
        pygame.draw.line(surf, (24, 28, 32, 255), (176, 643 + pad), (1104, 643 + pad), 3)

        # 5. Detailed dark brushed-stainless COP chassis on right cabin wall [1148..1264, 154..572]
        cop_r = pygame.Rect(1148, 154 + pad, 116, 418)
        pygame.draw.rect(surf, (20, 22, 26, 255), cop_r.inflate(6, 6), border_radius=6)
        surf.blit(_make_metal(cop_r.width, cop_r.height, base=88.0, horiz=False), (cop_r.x, cop_r.y))
        pygame.draw.rect(surf, (152, 160, 170, 255), cop_r, 1, border_radius=4)
        for sx, sy in ((cop_r.x + 8, cop_r.y + 8), (cop_r.right - 8, cop_r.y + 8), (cop_r.x + 8, cop_r.bottom - 8), (cop_r.right - 8, cop_r.bottom - 8)):
            pygame.draw.circle(surf, (28, 32, 36, 255), (sx, sy), 3)
            pygame.draw.circle(surf, (148, 154, 162, 255), (sx - 1, sy - 1), 1)
        for gy in range(cop_r.y + 20, cop_r.y + 42, 5):
            pygame.draw.line(surf, (28, 32, 36, 255), (cop_r.x + 28, gy), (cop_r.right - 28, gy), 2)
        cap_s = self.f_small.render("800 KG", True, (36, 40, 46))
        surf.blit(cap_s, (cop_r.centerx - cap_s.get_width() // 2, cop_r.bottom - 26))

        # Guarantee doorway aperture [180..1100, 96..636] is 100% transparent for live 3D raycast!
        surf.fill((0, 0, 0, 0), pygame.Rect(180, 96 + pad, 920, 540))
        return surf.convert_alpha()

    def _draw_elev_hand(self, target_xy: Tuple[int, int], hand_t: float) -> None:
        """Draw shadowed first-person gloved hand reaching to press a COP elevator button."""
        k = math.sin(max(0.0, min(1.0, hand_t)) * math.pi) ** 0.75
        if k <= 0.02:
            return
        sx, sy = float(self.w + 42), float(self.h + 84)
        tx, ty = float(target_xy[0]), float(target_xy[1])
        fx = sx + (tx - sx) * k
        fy = sy + (ty - sy) * k
        # Soft click flash ring at button contact peak
        if k > 0.80:
            rf = int(14 + (1.0 - k) * 90)
            pygame.draw.circle(self.screen, (215, 245, 255), (int(tx), int(ty)), rf, 2)
        # Jacket sleeve + dark tactile glove + extended index finger
        ang = math.atan2(fy - sy, fx - sx)
        nx, ny = -math.sin(ang), math.cos(ang)
        wx, wy = fx - math.cos(ang) * 44.0, fy - math.sin(ang) * 44.0
        sl_pts = [
            (sx + nx * 42, sy + ny * 42),
            (sx - nx * 42, sy - ny * 42),
            (wx - nx * 24, wy - ny * 24),
            (wx + nx * 24, wy + ny * 24),
        ]
        pygame.draw.polygon(self.screen, (22, 26, 32), sl_pts)
        pygame.draw.polygon(self.screen, (44, 50, 58), sl_pts, 2)
        # Glove palm & knuckle shadow
        palm_x, palm_y = fx - math.cos(ang) * 26.0, fy - math.sin(ang) * 26.0
        pygame.draw.circle(self.screen, (28, 30, 34), (int(palm_x), int(palm_y)), 22)
        pygame.draw.circle(self.screen, (58, 62, 68), (int(palm_x - 3), int(palm_y - 3)), 18, 2)
        # Extended pressing index finger
        pygame.draw.line(self.screen, (46, 50, 56), (int(palm_x), int(palm_y)), (int(fx), int(fy)), 12)
        pygame.draw.line(self.screen, (112, 118, 126), (int(palm_x - nx * 2), int(palm_y - ny * 2)), (int(fx - nx * 2), int(fy - ny * 2)), 2)
        pygame.draw.circle(self.screen, (96, 102, 110), (int(fx), int(fy)), 6)

    def _draw_edge_border(self, color: Tuple[int, int, int, int], thickness: int) -> None:
        t = min(54, max(1, thickness))
        ht = self._edge_h_top
        vs = self._edge_v_side
        ht.fill((0, 0, 0, 0))
        vs.fill((0, 0, 0, 0))
        ht.fill(color, (0, 0, self.w, t))
        vs.fill(color, (0, 0, t, max(0, self.h - 2 * t)))
        self.screen.blit(ht, (0, 0), area=pygame.Rect(0, 0, self.w, t))
        self.screen.blit(ht, (0, self.h - t), area=pygame.Rect(0, 0, self.w, t))
        side_h = max(0, self.h - 2 * t)
        if side_h > 0:
            self.screen.blit(vs, (0, t), area=pygame.Rect(0, 0, t, side_h))
            self.screen.blit(vs, (self.w - t, t), area=pygame.Rect(0, 0, t, side_h))

    def _build_vignette(self) -> pygame.Surface:
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        nx = (xx - self.w * 0.5) / (self.w * 0.52)
        ny = (yy - self.h * 0.5) / (self.h * 0.52)
        r = np.sqrt(nx ** 2 + ny ** 2)
        a = np.clip((r - 0.50) / 0.75, 0.0, 1.0) ** 1.7 * 185.0
        rgba = np.zeros((self.h, self.w, 4), dtype=np.uint8)
        rgba[:, :, 3] = a.astype(np.uint8)
        return pygame.image.frombuffer(rgba.tobytes(), (self.w, self.h), "RGBA").convert_alpha()

    # ---------- 3D Scene + Eyelids + Horror FX ----------

    def draw_world(
        self,
        level: LevelMap,
        px: float,
        py: float,
        p_angle: float,
        exit_open: bool,
        monsters: List[Monster173],
        objectives_render: List[Tuple[float, float, str, float]],
        now: float,
        bob_px: float,
        eye_closure: float,
        dryness: float,
        proximity: float,
        face_lost: bool,
        blackout_alpha: float = 0.0,
        shake_x: int = 0,
        fear_level: float = 0.0,
        exit_open_anim: float = 1.0,
        fl_ox: float = 0.0,
        fl_oy: float = 0.0,
        flicker: float = 0.0,
        shock_flash: float = 0.0,
        alarm_pulse: float = 0.0,
        bodycam: bool = True,
        particles: Sequence[Tuple[float, float, float, Tuple[int, int, int], float]] = (),
        retina_scan_prog: float = 0.0,
        flash_boost: float = 0.0,
        flash_dim: float = 0.0,
        echo_alpha: float = 0.0,
        flashlight_scale: float = 1.0,
        floor_fade: float = 0.0,
        pickups_render: Sequence[Tuple[float, float, str, bool]] = (),
        battery_level: float = 1.0,
        wink_alpha: float = 0.0,
        blast_ring_t: float = 0.0,
    ) -> None:
        self.ray.render(
            self.screen, level, px, py, p_angle, exit_open, monsters,
            objectives_render, now, bob_px=bob_px, blackout_alpha=blackout_alpha,
            shake_x=shake_x, exit_open_anim=exit_open_anim,
            fl_ox=fl_ox, fl_oy=fl_oy, flicker=flicker,
            shock_flash=shock_flash, alarm_pulse=alarm_pulse,
            fear_level=fear_level, bodycam=bodycam,
            particles=particles, retina_scan_prog=retina_scan_prog,
            flash_boost=flash_boost, flash_dim=flash_dim,
            echo_alpha=echo_alpha, flashlight_scale=flashlight_scale,
            pickups_render=pickups_render, battery_level=battery_level,
            wink_alpha=wink_alpha, blast_ring_t=blast_ring_t,
        )
        self.screen.blit(self._vignette, (0, 0))

        # Heartbeat-synced cold panic border & proximity crimson pulse (phase-integrated: zero strobing!)
        dt_w = 0.0 if self._last_world_t is None else max(0.0, min(0.1, now - self._last_world_t))
        self._last_world_t = now
        self._last_dt_w = dt_w if dt_w > 0.0 else 0.0167
        if proximity > 0.38 or fear_level > 0.34:
            hb_hz = 4.2 + fear_level * 6.5
            self._hb_phase = (self._hb_phase + dt_w * hb_hz) % math.tau
            pulse = 0.52 + 0.48 * max(0.0, math.sin(self._hb_phase)) ** 2
            ra = int(max(max(0.0, proximity - 0.38) * 116, max(0.0, fear_level - 0.34) * 96) * pulse)
            self._draw_edge_border((178, 18, 24, min(148, ra)), 36)

        # Organic curved eyelid closing animation with faint backlit rim
        if eye_closure > 0.01:
            c = min(1.0, eye_closure)
            eh = self._eyelid_top.get_height()
            if c >= 0.99:
                self.screen.fill(BLACK)
            else:
                # Slide curved upper/lower lids inward smoothly until full overlap at c=1.0
                top_y = int(-eh + c * (self.h * 0.56 + 44))
                bot_y = int(self.h - c * (self.h * 0.56 + 44))
                if top_y + eh > 0:
                    self.screen.blit(self._eyelid_top, (0, top_y))
                if bot_y < self.h:
                    self.screen.blit(self._eyelid_bot, (0, bot_y))

        if face_lost:
            pygame.draw.rect(self.screen, UI_WARN, (5, 5, self.w - 10, self.h - 10), width=3)

        if floor_fade > 0.01:
            self._fade_veil.fill((4, 4, 6, int(min(1.0, floor_fade) * 240)))
            self.screen.blit(self._fade_veil, (0, 0))

    # ---------- Minimal HUD + Mini-Map + Live Webcam PiP ----------

    def draw_hud(
        self,
        level: LevelMap,
        mission_text: str,
        mission_progress: float,
        exit_open: bool,
        monsters: List[Monster173],
        px: float,
        py: float,
        p_angle: float,
        objectives_render: List[Tuple[float, float, str, float]],
        snap: CVSnapshot,
        show_minimap: bool = True,
        autoplay_status: str = "",
        subtitle: Optional[Tuple[str, str]] = None,
        eye_turn: bool = False,
        charging_label: str = "",
        charging_progress: float = 0.0,
        step_timer: float = 0.0,
        step_limit: float = 0.0,
        zone_active: bool = False,
        zone_inside: bool = False,
        zone_progress: float = 0.0,
        blackout_state: str = "off",
        blackout_cd: float = 0.0,
        retina_hint: bool = False,
        shake_x: int = 0,
        fear_level: float = 0.0,
        chapter: int = 1,
        eye_steer: float = 0.0,
        bpm: int = 72,
        clock_sec: float = 0.0,
        bodycam: bool = True,
        close_call_timer: float = 0.0,
        stamina: float = 1.0,
        exhausted: bool = False,
        flash_cd: float = 0.0,
        flash_max_cd: float = 12.0,
        flash_stun_active: bool = False,
        overdrive_active: bool = False,
        sc_active: bool = False,
        sc_pos: float = 0.0,
        sc_z0: float = 0.4,
        sc_z1: float = 0.62,
        sc_feedback: Optional[Tuple[str, Tuple[int, int, int], float]] = None,
        echo_alpha: float = 0.0,
        active_perks: Sequence[str] = (),
        battery_level: float = 1.0,
        carrying_fuse: bool = False,
        red_alert: bool = False,
        combo: int = 0,
        stare_burn_max: float = 0.0,
        blink_whisper: Optional[Tuple[str, float]] = None,
        pickups_render: Sequence[Tuple[float, float, str, bool]] = (),
        context_prompt: str = "",
        walk_bob: float = 0.0,
        sprinting: bool = False,
        wink_alpha: float = 0.0,
        wink_energy: float = 1.0,
        ghost_open: bool = False,
    ) -> None:
        closest = min(monsters, key=lambda m: m.dist)
        moving_ms = [m for m in monsters if not m.is_seen]
        lead = min(moving_ms, key=lambda m: m.dist) if moving_ms else closest
        any_unseen = len(moving_ms) > 0
        max_jolt = max(m.jolt_charge for m in monsters)

        # Subtle bodycam film grain & corner tactical brackets (zero clutter!)
        if bodycam:
            grain_dx = (int(clock_sec * 173.0) * 19) % 16 - 8
            grain_dy = (int(clock_sec * 131.0) * 23) % 12 - 6
            self.screen.blit(self._grain_big, (grain_dx - 12, grain_dy - 12))
            bc = (210, 220, 224, 96)
            blen = 22
            for cx, cy, sx, sy in (
                (12, 12, 1, 1),
                (self.w - 12, 12, -1, 1),
                (12, self.h - 12, 1, -1),
                (self.w - 12, self.h - 12, -1, -1),
            ):
                pygame.draw.line(self.screen, bc[:3], (cx, cy), (cx + sx * blen, cy), 2)
                pygame.draw.line(self.screen, bc[:3], (cx, cy), (cx, cy + sy * blen), 2)
            # Compact found-footage REC ● 03:17:XX & camera ID badge top-left below mission card
            tot_s = int(clock_sec)
            hh_s = 3 + ((17 + tot_s // 60) // 60)
            mm_s = (17 + tot_s // 60) % 60
            ss_s = tot_s % 60
            rec_on = (int(clock_sec * 1.6) % 2) == 0
            rec_str = f"REC  {hh_s:02d}:{mm_s:02d}:{ss_s:02d}  •  CAM-0{level.floor_num}"
            rec_t = self.f_mono.render(rec_str, True, (222, 226, 228))
            rec_bg = pygame.Rect(18, 70, rec_t.get_width() + 34, 24)
            _round_rect(self.screen, rec_bg, (6, 8, 12, 172), 6)
            if rec_on:
                pygame.draw.circle(self.screen, (238, 42, 46), (rec_bg.x + 12, rec_bg.centery), 4)
            else:
                pygame.draw.circle(self.screen, (112, 28, 30), (rec_bg.x + 12, rec_bg.centery), 4, 1)
            self.screen.blit(rec_t, (rec_bg.x + 24, rec_bg.y + 4))
            # Active Elevator Perks compact chips below REC pill
            if active_perks:
                py_pk = rec_bg.bottom + 6
                for pk_name in active_perks[:3]:
                    pk_s = self.f_mono.render(pk_name, True, (132, 242, 206))
                    pk_r = pygame.Rect(18, py_pk, pk_s.get_width() + 18, 22)
                    _round_rect(self.screen, pk_r, (10, 28, 26, 188), 5)
                    _round_rect(self.screen, pk_r, (72, 188, 152), 5, width=1)
                    self.screen.blit(pk_s, (pk_r.x + 9, pk_r.y + 3))
                    py_pk += 26

        # One-Eye Wink curved left-eyelid shutter drawn UNDER HUD cards so top-left mission & REC stay sharp!
        if wink_alpha > 0.05:
            wa = max(0.0, min(1.0, wink_alpha))
            shut_w = int(210 * wa)
            lid_s = pygame.Surface((shut_w + 48, self.h), pygame.SRCALPHA)
            pygame.draw.ellipse(lid_s, (4, 6, 12, int(235 * wa)), (-shut_w, -140, shut_w * 2 + 44, self.h + 280))
            self.screen.blit(lid_s, (0, 0))

        # Obsidian-glass Top-left Mission Card
        badge_col = UI_GREEN if exit_open else ((214, 118, 255) if level.mission_type == "retina_scan" else (UI_ACCENT if "sequence" in level.mission_type else UI_WARN))
        floor_prefix = f"KHU {chapter} • TẦNG {level.floor_num}" if chapter > 1 else f"TẦNG {level.floor_num}"
        t_top = self.f_mono.render(f"{floor_prefix}  •  {mission_text}", True, badge_col)
        bw_card = max(246, t_top.get_width() + 28)
        card_l = pygame.Rect(18, 16, bw_card, 46)
        _round_rect(self.screen, card_l, (6, 8, 12, 208), 9)
        _round_rect(self.screen, card_l, UI_GREEN if exit_open else (UI_DANGER if (step_timer > 0.0 and step_timer <= 3.5) else (76, 82, 92)), 9, width=2 if (step_timer > 0.0 and step_timer <= 3.5) else 1)
        self.screen.blit(t_top, (card_l.x + 14, card_l.y + 9))
        pb_w = card_l.width - 28
        if mission_progress == 0.0:
            self._vis_mission_prog = 0.0
        else:
            self._vis_mission_prog += (mission_progress - self._vis_mission_prog) * min(1.0, self._last_dt_w * 12.0)
        pygame.draw.rect(self.screen, (22, 26, 32), (card_l.x + 14, card_l.y + 32, pb_w, 5), border_radius=3)
        pygame.draw.rect(self.screen, badge_col, (card_l.x + 14, card_l.y + 32, int(pb_w * max(0.0, min(1.0, self._vis_mission_prog))), 5), border_radius=3)

        # Top-right Compact Essential Monster + Eye Status Pill
        prefix = f"{len(monsters)}× " if len(monsters) > 1 else ""
        if blackout_state == "dark":
            st_lbl, st_col = f"{prefix}MẤT ĐIỆN  {lead.dist:.1f}m", UI_DANGER
        elif not any_unseen:
            st_lbl, st_col = f"{prefix}ĐỨNG YÊN  {closest.dist:.1f}m", UI_ACCENT
        elif lead.state == "BLINK_LUNGE" or snap.eye_state == "FACE_LOST":
            st_lbl, st_col = f"{prefix}ĐANG TIẾN  {lead.dist:.1f}m", UI_DANGER
        else:
            st_lbl, st_col = f"{prefix}ĐANG TIẾN  {lead.dist:.1f}m", UI_WARN
        if snap.eye_state == "FACE_LOST":
            eye_lbl, eye_col = "Mất khuôn mặt!", UI_DANGER
        elif snap.eye_state in ("BLINK", "CLOSED"):
            eye_lbl, eye_col = "Mắt: Nhắm", UI_DANGER
        elif snap.gaze_zone == "AWAY":
            eye_lbl, eye_col = "Mắt: Nhìn ngoài", UI_WARN
        else:
            z_vi = _ZONE_VI.get(snap.gaze_zone, "GIỮA").lower()
            eye_lbl, eye_col = f"Mắt: Mở ({z_vi})", UI_GREEN
        st_s = self.f_mono.render(st_lbl, True, st_col)
        eye_s = self.f_small.render(eye_lbl, True, eye_col)
        rw = max(st_s.get_width() + 38, eye_s.get_width() + 26, 246)
        card_r = pygame.Rect(self.w - 18 - rw, 16, rw, 48)
        _round_rect(self.screen, card_r, (6, 8, 12, 208), 9)
        _round_rect(self.screen, card_r, st_col if any_unseen else (76, 82, 92), 9, width=2 if (lead.state == "BLINK_LUNGE" or blackout_state == "dark") else 1)
        pygame.draw.circle(self.screen, st_col, (card_r.x + 15, card_r.y + 16), 4)
        self.screen.blit(st_s, (card_r.x + 26, card_r.y + 7))
        self.screen.blit(eye_s, (card_r.x + 14, card_r.y + 25))

        # Live BPM + real-time scrolling mini ECG waveform pill below top-right card
        bpm_val = max(62, min(195, int(bpm)))
        bpm_col = UI_DANGER if bpm_val >= 135 else (UI_WARN if bpm_val >= 102 else UI_ACCENT)
        self._ecg_phase = (self._ecg_phase + self._last_dt_w * (bpm_val / 60.0)) % 1.0
        ep = self._ecg_phase
        if 0.08 <= ep < 0.13:
            sample_e = 0.25
        elif 0.16 <= ep < 0.19:
            sample_e = -0.35
        elif 0.19 <= ep < 0.24:
            sample_e = 1.0
        elif 0.24 <= ep < 0.28:
            sample_e = -0.55
        elif 0.36 <= ep < 0.44:
            sample_e = 0.30
        else:
            sample_e = 0.0
        self._ecg_hist.append(sample_e)
        if len(self._ecg_hist) > 44:
            self._ecg_hist.pop(0)
        bpm_r = pygame.Rect(card_r.x, card_r.bottom + 6, card_r.width, 26)
        _round_rect(self.screen, bpm_r, (6, 8, 12, 184), 6)
        _round_rect(self.screen, bpm_r, (76, 36, 40) if bpm_val >= 135 else (56, 62, 70), 6, width=1)
        bpm_txt = self.f_mono.render(f"{bpm_val} BPM", True, bpm_col)
        self.screen.blit(bpm_txt, (bpm_r.x + 10, bpm_r.y + 5))
        gx0, gy_mid, gw_e = bpm_r.x + 86, bpm_r.centery, max(60, bpm_r.width - 98)
        pts_e = [
            (gx0 + int(i * (gw_e / max(1, len(self._ecg_hist) - 1))), gy_mid - int(v * 9.0))
            for i, v in enumerate(self._ecg_hist)
        ]
        if len(pts_e) >= 2:
            pygame.draw.lines(self.screen, bpm_col, False, pts_e, 2)

        if max_jolt > 0.25:
            jy = bpm_r.bottom + 5
            pygame.draw.rect(self.screen, (36, 16, 14), (card_r.x, jy, card_r.width, 4), border_radius=2)
            pygame.draw.rect(self.screen, (255, 96, 58), (card_r.x, jy, int(card_r.width * min(1.0, max_jolt)), 4), border_radius=2)
        if combo >= 2:
            cm_s = self.f_mono.render(f"COMBO ×{combo}", True, (255, 224, 102))
            cm_r = pygame.Rect(card_r.right - cm_s.get_width() - 22, bpm_r.bottom + 14, cm_s.get_width() + 22, 24)
            _round_rect(self.screen, cm_r, (36, 28, 10, 210), 6)
            _round_rect(self.screen, cm_r, (255, 208, 78), 6, width=1)
            self.screen.blit(cm_s, (cm_r.x + 11, cm_r.y + 4))

        # Contextual top-center alerts ONLY when actively needed
        banner_y = 18
        if snap.eye_state == "FACE_LOST":
            br = pygame.Rect(self.w // 2 - 118, banner_y, 236, 28)
            _round_rect(self.screen, br, (56, 10, 14, 224), 8)
            _round_rect(self.screen, br, UI_DANGER, 8, width=1)
            bt = self.f_mono.render("MẤT MẶT — NHÌN CAMERA", True, WHITE)
            self.screen.blit(bt, (br.centerx - bt.get_width() // 2, br.y + 5))
            banner_y += 34
        if blackout_state == "warn":
            br = pygame.Rect(self.w // 2 - 96, banner_y, 192, 26)
            _round_rect(self.screen, br, (44, 26, 8, 212), 7)
            _round_rect(self.screen, br, UI_WARN, 7, width=1)
            bt = self.f_mono.render(f"ĐÈN SẮP TẮT {blackout_cd:.1f}s", True, UI_WARN)
            self.screen.blit(bt, (br.centerx - bt.get_width() // 2, br.y + 5))
            banner_y += 32

        if red_alert:
            pulse_ra = 0.65 + 0.35 * math.sin(clock_sec * 12.0)
            ra_r = pygame.Rect(self.w // 2 - 178, banner_y, 356, 30)
            _round_rect(self.screen, ra_r, (68, 10, 14, int(232 * pulse_ra)), 8)
            _round_rect(self.screen, ra_r, UI_DANGER, 8, width=2)
            ra_s = self.f_mono.render("BÁO ĐỘNG ĐỎ — CHẠY VÀO THANG MÁY!", True, WHITE)
            self.screen.blit(ra_s, (ra_r.centerx - ra_s.get_width() // 2, ra_r.centery - ra_s.get_height() // 2))
            banner_y += 36
        elif carrying_fuse:
            cf_r = pygame.Rect(self.w // 2 - 184, banner_y, 368, 28)
            _round_rect(self.screen, cf_r, (42, 30, 8, 224), 8)
            _round_rect(self.screen, cf_r, UI_WARN, 8, width=1)
            cf_s = self.f_mono.render("ĐANG CẦM CẦU CHÌ → TỦ ĐIỆN TRUNG TÂM", True, (255, 226, 128))
            self.screen.blit(cf_s, (cf_r.centerx - cf_s.get_width() // 2, cf_r.centery - cf_s.get_height() // 2))
            banner_y += 34

        if echo_alpha > 0.02:
            er = pygame.Rect(self.w // 2 - 144, banner_y, 288, 26)
            _round_rect(self.screen, er, (8, 34, 40, int(218 * min(1.0, echo_alpha * 1.4))), 7)
            _round_rect(self.screen, er, (96, 242, 238), 7, width=1)
            et_s = self.f_mono.render("BLINK-SHIFT • QUÉT ĐỒ ẨN & DẤU CHÂN", True, (176, 255, 252))
            self.screen.blit(et_s, (er.centerx - et_s.get_width() // 2, er.y + 5))
            banner_y += 32

        if blink_whisper is not None:
            bw_txt, bw_t = blink_whisper
            bw_a = int(min(1.0, bw_t / 0.35) * 230)
            bw_s = self.f_h2.render(bw_txt, True, (255, 118, 124))
            bw_s.set_alpha(bw_a)
            self.screen.blit(bw_s, (self.w // 2 - bw_s.get_width() // 2, banner_y + 10))

        if step_timer > 0.0 and step_limit > 0.0:
            urgent = step_timer <= 3.5
            hc_r = pygame.Rect(self.w // 2 - 68, banner_y, 136, 32)
            _round_rect(self.screen, hc_r, (42, 12, 14, 216) if urgent else (10, 28, 34, 208), 8)
            _round_rect(self.screen, hc_r, UI_DANGER if urgent else UI_ACCENT, 8, width=2 if urgent else 1)
            hl = self.f_mono.render(f"{step_timer:.1f}s", True, WHITE)
            self.screen.blit(hl, (hc_r.centerx - hl.get_width() // 2, hc_r.y + 3))
            ratio = max(0.0, min(1.0, step_timer / step_limit))
            pygame.draw.rect(self.screen, (24, 34, 40), (hc_r.x + 12, hc_r.y + 22, hc_r.width - 24, 4), border_radius=2)
            pygame.draw.rect(self.screen, UI_DANGER if urgent else UI_ACCENT, (hc_r.x + 12, hc_r.y + 22, int((hc_r.width - 24) * ratio), 4), border_radius=2)
        elif zone_active:
            hc_r = pygame.Rect(self.w // 2 - 96, banner_y, 192, 34)
            _round_rect(self.screen, hc_r, (12, 36, 26, 218) if zone_inside else (36, 28, 12, 214), 8)
            _round_rect(self.screen, hc_r, UI_GREEN if zone_inside else UI_WARN, 8, width=1)
            z_txt = f"TẢI MÃ {int(zone_progress * 100)}%" if zone_inside else "VÀO VÙNG XANH"
            hl = self.f_mono.render(z_txt, True, WHITE)
            self.screen.blit(hl, (hc_r.centerx - hl.get_width() // 2, hc_r.y + 4))
            pygame.draw.rect(self.screen, (22, 34, 30), (hc_r.x + 12, hc_r.y + 23, hc_r.width - 24, 4), border_radius=2)
            pygame.draw.rect(self.screen, UI_GREEN if zone_inside else UI_WARN, (hc_r.x + 12, hc_r.y + 23, int((hc_r.width - 24) * max(0.0, min(1.0, zone_progress))), 4), border_radius=2)
        elif retina_hint:
            rr = pygame.Rect(self.w // 2 - 84, banner_y, 168, 26)
            _round_rect(self.screen, rr, (36, 16, 48, 214), 7)
            _round_rect(self.screen, rr, (214, 118, 255), 7, width=1)
            rt = self.f_mono.render("NHÌN BẢNG TÍM", True, WHITE)
            self.screen.blit(rt, (rr.centerx - rt.get_width() // 2, rr.y + 4))

        # Subtle trembling center crosshair ring synced with character fear & charging state
        ret_dx = int(shake_x * 0.45)
        ret_dy = int(math.sin(clock_sec * 42.0) * 3.0 * fear_level)
        ccx, ccy = self.w // 2 + ret_dx, self.h // 2 + ret_dy
        if retina_hint or charging_label.startswith("ĐANG QUÉT"):
            ret_col = (214, 128, 255)
        elif charging_progress > 0.02:
            ret_col = UI_ACCENT if "sequence" in level.mission_type else UI_WARN
        else:
            ret_col = (226, 234, 234)
        pygame.draw.circle(self.screen, ret_col, (ccx, ccy), 3, 1)
        if stare_burn_max > 0.05:
            sb_w, sb_h = 138, 6
            sb_x, sb_y = ccx - sb_w // 2, ccy + 22
            pygame.draw.rect(self.screen, (10, 20, 26), (sb_x - 1, sb_y - 1, sb_w + 2, sb_h + 2), border_radius=3)
            pygame.draw.rect(self.screen, (124, 248, 255), (sb_x, sb_y, int(sb_w * min(1.0, stare_burn_max)), sb_h), border_radius=2)
            sb_l = self.f_mono.render("ĐANG KHÓA TÂM...", True, (172, 252, 255))
            self.screen.blit(sb_l, (ccx - sb_l.get_width() // 2, sb_y + 10))
        if eye_turn and abs(eye_steer) > 0.06:
            mag = min(1.0, abs(eye_steer))
            chev_c = (int(96 + 90 * mag), int(218 + 28 * mag), int(214 + 28 * mag))
            if eye_steer > 0:
                cx_s = ccx + 14 + int(mag * 4)
                pygame.draw.lines(self.screen, chev_c, False, [(cx_s - 4, ccy - 5), (cx_s + 2, ccy), (cx_s - 4, ccy + 5)], 2)
            else:
                cx_s = ccx - 14 - int(mag * 4)
                pygame.draw.lines(self.screen, chev_c, False, [(cx_s + 4, ccy - 5), (cx_s - 2, ccy), (cx_s + 4, ccy + 5)], 2)

        # One-Eye Wink Third-Eye Iris Reticle & Focus Bar / Song Giới Badge
        if wink_alpha > 0.05:
            # Glowing cyan Third-Eye Iris Reticle on open view
            ex_i, ey_i = self.w // 2, self.h // 2
            pygame.draw.ellipse(self.screen, (112, 248, 255), (ex_i - 34, ey_i - 16, 68, 32), 2)
            pygame.draw.circle(self.screen, (164, 96, 255), (ex_i, ey_i), 7)
            pygame.draw.circle(self.screen, WHITE, (ex_i, ey_i), 3)
            wk_r = pygame.Rect(self.w // 2 - 172, 16, 344, 38)
            _round_rect(self.screen, wk_r, (8, 22, 34, 218), 9)
            _round_rect(self.screen, wk_r, (112, 248, 255), 9, width=2)
            wk_t = self.f_mono.render("NHÃN QUAN 1 MẮT  •  TƯỜNG ẢO MỞ", True, (168, 252, 255))
            self.screen.blit(wk_t, (wk_r.centerx - wk_t.get_width() // 2, wk_r.y + 5))
            pygame.draw.rect(self.screen, (20, 34, 46), (wk_r.x + 18, wk_r.y + 26, wk_r.width - 36, 5), border_radius=2)
            pygame.draw.rect(self.screen, (112, 248, 255), (wk_r.x + 18, wk_r.y + 26, int((wk_r.width - 36) * max(0.0, min(1.0, wink_energy))), 5), border_radius=2)
        elif echo_alpha > 0.05:
            sg_r = pygame.Rect(self.w // 2 - 180, 16, 360, 28)
            _round_rect(self.screen, sg_r, (10, 18, 36, 206), 8)
            _round_rect(self.screen, sg_r, (124, 242, 255), 8, width=1)
            sg_t = self.f_mono.render("SONG GIỚI: ÂM GIỚI  •  TƯỜNG ẢO ĐANG MỞ", True, (152, 248, 255))
            self.screen.blit(sg_t, (sg_r.centerx - sg_t.get_width() // 2, sg_r.y + 6))

        # Bottom-left Mini-Map (toggle M)
        if show_minimap:
            self._draw_minimap(level, px, py, p_angle, monsters, objectives_render, exit_open, echo_alpha=max(echo_alpha, wink_alpha), pickups_render=pickups_render, ghost_open=ghost_open)

        # Ultra-subtle sprint speed-lines at screen periphery
        if sprinting:
            sl_a = int(52 + 24 * math.sin(clock_sec * 18.0))
            for sy_l in (150, 290, 440, 570):
                pygame.draw.line(self.screen, (192, 232, 236), (14, sy_l), (46 + (sy_l % 18), sy_l + 6), 1)
                pygame.draw.line(self.screen, (192, 232, 236), (self.w - 14, sy_l), (self.w - 46 - (sy_l % 18), sy_l + 6), 1)
            del sl_a

        # First-person held glowing amber Fuse Cartridge (lower-right foreground, bobbing with walk!)
        if carrying_fuse:
            fx_h = self.w - 178 + int(math.sin(clock_sec * 2.2) * 3.0)
            fy_h = self.h - 248 + int(walk_bob * 0.85)
            fuse_s = pygame.Surface((128, 148), pygame.SRCALPHA)
            pygame.draw.ellipse(fuse_s, (255, 200, 74, 62), (8, 8, 112, 132))
            pygame.draw.rect(fuse_s, (42, 36, 32, 236), (40, 28, 48, 92), border_radius=10)
            pygame.draw.rect(fuse_s, (255, 204, 78, 240), (40, 28, 48, 92), 2, border_radius=10)
            pygame.draw.rect(fuse_s, (255, 224, 118, 235), (48, 44, 32, 60), border_radius=6)
            pygame.draw.rect(fuse_s, (255, 252, 220, 245), (60, 48, 8, 52), border_radius=3)
            pygame.draw.rect(fuse_s, (168, 174, 182, 248), (44, 34, 40, 12), border_radius=3)
            pygame.draw.rect(fuse_s, (168, 174, 182, 248), (44, 102, 40, 12), border_radius=3)
            fuse_rot = pygame.transform.rotate(fuse_s, -16.0)
            self.screen.blit(fuse_rot, (fx_h, fy_h))

        # Contextual diegetic interaction prompt when not overlapping Skill-Check/charging bar
        if context_prompt and (not sc_active) and charging_progress <= 0.01:
            cp_s = self.f_mono.render(context_prompt, True, (242, 246, 248))
            cp_r = pygame.Rect(self.w // 2 - (cp_s.get_width() + 28) // 2, self.h - 118, cp_s.get_width() + 28, 28)
            _round_rect(self.screen, cp_r, (8, 14, 18, 208), 7)
            _round_rect(self.screen, cp_r, UI_ACCENT if "SPACE" in context_prompt else UI_WARN, 7, width=1)
            self.screen.blit(cp_s, (cp_r.centerx - cp_s.get_width() // 2, cp_r.centery - cp_s.get_height() // 2))

        # Bottom-right tactical Flash, Sprint & Battery micro-card
        tc_r = pygame.Rect(self.w - 214, self.h - 100, 196, 82)
        _round_rect(self.screen, tc_r, (6, 8, 12, 196), 8)
        _round_rect(self.screen, tc_r, (118, 248, 255) if flash_stun_active else ((96, 222, 214) if flash_cd <= 0.0 else (64, 70, 78)), 8, width=1)
        # Row 1: FLASH [F]
        self.screen.blit(self.f_mono.render("FLASH [F]", True, UI_TEXT), (tc_r.x + 10, tc_r.y + 7))
        if flash_stun_active:
            fs_lbl = self.f_mono.render("CHOÁNG!", True, (162, 255, 255))
            self.screen.blit(fs_lbl, (tc_r.right - 10 - fs_lbl.get_width(), tc_r.y + 7))
        elif flash_cd <= 0.0:
            fr_lbl = self.f_mono.render("SẴN SÀNG", True, UI_ACCENT)
            self.screen.blit(fr_lbl, (tc_r.right - 10 - fr_lbl.get_width(), tc_r.y + 7))
        else:
            fcd_lbl = self.f_mono.render(f"{flash_cd:.0f}s", True, UI_DIM)
            self.screen.blit(fcd_lbl, (tc_r.right - 10 - fcd_lbl.get_width(), tc_r.y + 7))
            fb_x, fb_y, fb_w = tc_r.x + 92, tc_r.y + 13, 62
            f_ratio = max(0.0, min(1.0, 1.0 - flash_cd / max(0.1, flash_max_cd)))
            pygame.draw.rect(self.screen, (22, 28, 34), (fb_x, fb_y, fb_w, 4), border_radius=2)
            pygame.draw.rect(self.screen, UI_ACCENT, (fb_x, fb_y, int(fb_w * f_ratio), 4), border_radius=2)
        # Row 2: CHẠY [SHIFT]
        st_col = UI_DANGER if exhausted else (UI_WARN if stamina < 0.30 else UI_ACCENT)
        self.screen.blit(self.f_mono.render("SHIFT", True, UI_DIM), (tc_r.x + 10, tc_r.y + 32))
        if exhausted:
            ex_s = self.f_mono.render("HẾT HƠI", True, UI_DANGER)
            self.screen.blit(ex_s, (tc_r.right - 10 - ex_s.get_width(), tc_r.y + 32))
        else:
            sb_x, sb_y, sb_w = tc_r.x + 62, tc_r.y + 38, tc_r.width - 74
            self._vis_stamina += (stamina - self._vis_stamina) * min(1.0, self._last_dt_w * 16.0)
            pygame.draw.rect(self.screen, (22, 28, 34), (sb_x, sb_y, sb_w, 6), border_radius=3)
            pygame.draw.rect(self.screen, st_col, (sb_x, sb_y, int(sb_w * max(0.0, min(1.0, self._vis_stamina))), 6), border_radius=3)
        # Row 3: PIN ĐÈN PIN
        bat_col = UI_DANGER if battery_level < 0.28 else (UI_WARN if battery_level < 0.55 else UI_GREEN)
        self.screen.blit(self.f_mono.render("PIN", True, UI_DIM), (tc_r.x + 10, tc_r.y + 56))
        bb_x, bb_y, bb_w = tc_r.x + 62, tc_r.y + 62, tc_r.width - 74
        pygame.draw.rect(self.screen, (22, 28, 34), (bb_x, bb_y, bb_w, 6), border_radius=3)
        pygame.draw.rect(self.screen, bat_col, (bb_x, bb_y, int(bb_w * max(0.0, min(1.0, battery_level))), 6), border_radius=3)

        # Skill-Check timing bar floating above charging bar
        if sc_active and charging_progress > 0.02:
            sc_r = pygame.Rect(self.w // 2 - 150, self.h - 154, 300, 38)
            _round_rect(self.screen, sc_r, (8, 12, 18, 224), 8)
            _round_rect(self.screen, sc_r, (248, 206, 86), 8, width=1)
            sc_lbl = self.f_mono.render("BẤM [SPACE] ĐÚNG VÙNG VÀNG!", True, (255, 232, 138))
            self.screen.blit(sc_lbl, (sc_r.centerx - sc_lbl.get_width() // 2, sc_r.y + 3))
            bx_s, by_s, bw_s, bh_s = sc_r.x + 16, sc_r.y + 21, sc_r.width - 32, 10
            pygame.draw.rect(self.screen, (26, 30, 36), (bx_s, by_s, bw_s, bh_s), border_radius=4)
            zx0 = bx_s + int(bw_s * max(0.0, min(1.0, sc_z0)))
            zw = max(8, int(bw_s * max(0.02, min(1.0, sc_z1 - sc_z0))))
            pygame.draw.rect(self.screen, (248, 204, 68), (zx0, by_s, zw, bh_s), border_radius=3)
            pygame.draw.rect(self.screen, (255, 246, 178), (zx0 + 2, by_s + 2, max(4, zw - 4), 3), border_radius=1)
            nx_s = bx_s + int(bw_s * max(0.0, min(1.0, sc_pos)))
            pygame.draw.polygon(self.screen, WHITE, [(nx_s, by_s - 1), (nx_s - 4, by_s - 6), (nx_s + 4, by_s - 6)])
            pygame.draw.rect(self.screen, WHITE, (nx_s - 2, by_s - 2, 4, bh_s + 4), border_radius=2)

        # Skill-Check result feedback pop
        if sc_feedback is not None:
            fb_txt, fb_col, fb_t = sc_feedback
            fb_a = min(1.0, fb_t / 0.35)
            fb_s = self.f_h2.render(fb_txt, True, fb_col)
            fb_s.set_alpha(int(255 * fb_a))
            fb_r = pygame.Rect(self.w // 2 - (fb_s.get_width() + 34) // 2, self.h - 202, fb_s.get_width() + 34, 34)
            _round_rect(self.screen, fb_r, (10, 14, 18, int(218 * fb_a)), 8)
            _round_rect(self.screen, fb_r, (fb_col[0], fb_col[1], fb_col[2], int(225 * fb_a)), 8, width=2)
            self.screen.blit(fb_s, (fb_r.centerx - fb_s.get_width() // 2, fb_r.centery - fb_s.get_height() // 2))

        # Bottom-center mission charging bar with electric overdrive highlight
        if charging_progress > 0.01:
            cb_r = pygame.Rect(self.w // 2 - 150, self.h - 108, 300, 40)
            bar_col = (255, 232, 118) if overdrive_active else UI_WARN
            _round_rect(self.screen, cb_r, (10, 14, 18, 214), 9)
            _round_rect(self.screen, cb_r, bar_col, 9, width=2 if overdrive_active else 1)
            suf = "  [×1.65]" if overdrive_active else ""
            lbl_full = f"{charging_label}  {int(charging_progress * 100)}%{suf}" if charging_label else f"{int(charging_progress * 100)}%{suf}"
            cl = self.f_mono.render(lbl_full, True, bar_col)
            self.screen.blit(cl, (cb_r.centerx - cl.get_width() // 2, cb_r.y + 5))
            pygame.draw.rect(self.screen, (32, 38, 44), (cb_r.x + 16, cb_r.y + 25, cb_r.width - 32, 7), border_radius=3)
            pygame.draw.rect(self.screen, bar_col, (cb_r.x + 16, cb_r.y + 25, int((cb_r.width - 32) * min(1.0, charging_progress)), 7), border_radius=3)

        # Post-blink close-call adrenaline stamp (top-center so it never overlaps Skill-Check/charging bar)
        if close_call_timer > 0.01:
            cc_a = min(1.0, close_call_timer / 0.55)
            cc_s = self.f_h2.render("NÓ VỪA ÁP SÁT!", True, (255, 78, 82))
            cc_s.set_alpha(int(255 * cc_a))
            cc_y = banner_y + 12
            cc_r = pygame.Rect(self.w // 2 - (cc_s.get_width() + 44) // 2, cc_y, cc_s.get_width() + 44, 36)
            _round_rect(self.screen, cc_r, (36, 8, 12, int(218 * cc_a)), 9)
            _round_rect(self.screen, cc_r, (238, 52, 56, int(230 * cc_a)), 9, width=2)
            self.screen.blit(cc_s, (cc_r.centerx - cc_s.get_width() // 2, cc_r.centery - cc_s.get_height() // 2))

        if subtitle:
            speaker, text = subtitle
            full = f"{speaker}: {text}" if speaker else text
            lt = self.f_body.render(full, True, WHITE)
            box = pygame.Rect(self.w // 2 - (lt.get_width() + 36) // 2, self.h - 62, lt.get_width() + 36, 38)
            _round_rect(self.screen, box, (6, 10, 14, 212), 9)
            self.screen.blit(lt, (box.centerx - lt.get_width() // 2, box.y + 7))

    def _draw_minimap(
        self,
        level: LevelMap,
        px: float,
        py: float,
        p_angle: float,
        monsters: List[Monster173],
        objectives_render: List[Tuple[float, float, str, float]],
        exit_open: bool,
        echo_alpha: float = 0.0,
        pickups_render: Sequence[Tuple[float, float, str, bool]] = (),
        ghost_open: bool = False,
    ) -> None:
        grid = level.grid
        gw, gh = len(grid[0]), len(grid)
        size = 150
        cell = size / max(gw, gh)
        ox, oy = 18, self.h - 18 - size
        bg_w, bg_h = int(gw * cell) + 12, int(gh * cell) + 12
        bg = pygame.Rect(ox - 6, oy - 6, bg_w, bg_h)
        _round_rect(self.screen, bg, (10, 14, 18, 214), 8)
        _round_rect(self.screen, bg, UI_BORDER, 8, width=1)
        # Subtle architectural floor tile grid + center room rug outline
        for gy in range(1, gh - 1):
            yy = int(oy + gy * cell)
            pygame.draw.line(self.screen, (28, 30, 32), (int(ox + cell), yy), (int(ox + (gw - 1) * cell), yy), 1)
        for gx in range(1, gw - 1):
            xx = int(ox + gx * cell)
            pygame.draw.line(self.screen, (28, 30, 32), (xx, int(oy + cell)), (xx, int(oy + (gh - 1) * cell)), 1)
        rug_hw = max(2.2, (gw - 2) * 0.28) * cell
        rug_hh = max(2.2, (gh - 2) * 0.28) * cell
        rug_r = pygame.Rect(int(ox + gw * 0.5 * cell - rug_hw), int(oy + gh * 0.5 * cell - rug_hh), int(rug_hw * 2), int(rug_hh * 2))
        pygame.draw.rect(self.screen, (62, 32, 34), rug_r, border_radius=3)
        pygame.draw.rect(self.screen, (118, 86, 56), rug_r, 1, border_radius=3)
        # Translucent FOV vision cone showing exact sightline inside the room
        ppx, ppy = int(ox + px * cell), int(oy + py * cell)
        cone_surf = pygame.Surface((int(gw * cell) + 2, int(gh * cell) + 2), pygame.SRCALPHA)
        fov_half = math.radians(33.0)
        r_len = size * 0.62
        lx = int(px * cell + math.cos(p_angle - fov_half) * r_len)
        ly = int(py * cell + math.sin(p_angle - fov_half) * r_len)
        rx_c = int(px * cell + math.cos(p_angle + fov_half) * r_len)
        ry_c = int(py * cell + math.sin(p_angle + fov_half) * r_len)
        pygame.draw.polygon(cone_surf, (96, 222, 214, 34), [(int(px * cell), int(py * cell)), (lx, ly), (rx_c, ry_c)])
        self.screen.blit(cone_surf, (ox, oy))
        # Residential room perimeter fixtures by tile type
        for y in range(gh):
            for x in range(gw):
                t = grid[y][x]
                if t == 0:
                    continue
                if t == 3:
                    col = UI_GREEN if exit_open else UI_DANGER
                elif t == 2:
                    col = (84, 126, 178)    # night window
                elif t == 4:
                    col = (138, 92, 58)     # wooden bookshelf
                elif t == 5:
                    col = (204, 174, 108)   # framed painting + sconce
                elif t == 6:
                    col = (214, 182, 112)   # wall clock + console lamp
                elif t == 10:
                    col = (92, 246, 255) if ghost_open else (138, 88, 212)  # Ghost Portal Wall
                elif 1 <= x < gw - 1 and 1 <= y < gh - 1:
                    col = (122, 132, 144)   # interior architectural pillars / partitions
                else:
                    col = (176, 166, 148)   # painted plaster wall
                pygame.draw.rect(self.screen, col, (int(ox + x * cell), int(oy + y * cell), max(1, int(cell) + 1), max(1, int(cell) + 1)))
        for kx, ky, st_kind, _prog in objectives_render:
            mx, my = int(ox + kx * cell), int(oy + ky * cell)
            if st_kind == "done":
                ocol, rad = UI_GREEN, 4
            elif st_kind == "locked":
                ocol, rad = UI_DIM, 3
            elif st_kind == "cyan":
                ocol, rad = UI_ACCENT, 5
            elif st_kind == "retina":
                ocol, rad = (204, 118, 255), 5
            elif st_kind == "reactor":
                ocol, rad = (245, 110, 72), 5
            elif st_kind == "fuse_panel":
                pygame.draw.rect(self.screen, UI_WARN, (mx - 5, my - 5, 10, 10))
                pygame.draw.rect(self.screen, WHITE, (mx - 5, my - 5, 10, 10), 1)
                continue
            elif st_kind == "phantom":
                ocol, rad = (148, 206, 255), 4
            elif st_kind == "zone":
                pygame.draw.circle(self.screen, UI_GREEN, (mx, my), 10, 1)
                ocol, rad = UI_GREEN, 7
            else:
                ocol, rad = UI_WARN, 5
            pygame.draw.circle(self.screen, ocol, (mx, my), rad)
            if st_kind in ("active", "cyan", "retina", "reactor", "fuse"):
                pygame.draw.circle(self.screen, WHITE, (mx, my), rad + 2, 1)
        if echo_alpha > 0.02:
            for pkx, pky, pkind, _rev in pickups_render:
                pmx, pmy = int(ox + pkx * cell), int(oy + pky * cell)
                p_col = (118, 248, 164) if pkind == "battery" else ((108, 246, 255) if pkind == "flash" else (120, 255, 196))
                pygame.draw.circle(self.screen, p_col, (pmx, pmy), 3)
        # Draw all monsters on mini-map
        for m in monsters:
            mpx, mpy = int(ox + m.x * cell), int(oy + m.y * cell)
            if m.variant == 1:
                mcol = (255, 72, 152) if not m.is_seen else (196, 112, 232)
                pygame.draw.circle(self.screen, mcol, (mpx, mpy), 7, 1)
                pygame.draw.circle(self.screen, mcol, (mpx, mpy), 4)
            else:
                mcol = UI_DANGER if not m.is_seen else UI_ACCENT
                pygame.draw.circle(self.screen, mcol, (mpx, mpy), 5)
        # Player marker + FOV heading tick + Echo-Blink sonar pulse
        ppx, ppy = int(ox + px * cell), int(oy + py * cell)
        if echo_alpha > 0.02:
            sonar_r = int((1.0 - echo_alpha) * size * 0.65) + 6
            pygame.draw.circle(self.screen, (96, 240, 238), (ppx, ppy), sonar_r, 1)
        pygame.draw.circle(self.screen, UI_ACCENT, (ppx, ppy), 4)
        hx = int(ppx + math.cos(p_angle) * 11)
        hy = int(ppy + math.sin(p_angle) * 11)
        pygame.draw.line(self.screen, UI_ACCENT, (ppx, ppy), (hx, hy), 2)

    # ---------- Screens: Menu, 2-Step Calibration, Pause, Ending, Debug ----------

    def draw_menu(self, now: float, selected_diff: str, selected_mode: str, selected_stage: str, status_msg: str) -> Dict[str, pygame.Rect]:
        # Live 3:17 AM abandoned hotel lobby preview centered down the pillared aisle
        from maps import MAPS
        lvl = MAPS[0]
        m = self._menu_monster
        m.x, m.y = 7.5, 4.0
        m.pose_idx = 0
        m.is_seen = True
        m.state = "FROZEN"
        m.los_clear = True
        m.in_fov = True
        m.dist = 3.6
        preview_objs = [(x, y, "active", 0.0) for x, y in lvl.objectives]
        fl_sweep = math.sin(now * 0.55) * 0.42
        m_flick = 0.55 if (math.sin(now * 19.0) > 0.94 and (now % 4.2) < 0.25) else 0.0
        self.ray.render(
            self.screen, lvl, 7.5, 7.6, -math.pi * 0.5 + math.sin(now * 0.30) * 0.05,
            False, [m], preview_objs, now,
            fl_ox=fl_sweep, fl_oy=-0.04, flicker=m_flick, bodycam=True,
        )
        self.screen.blit(self._vignette, (0, 0))
        self.screen.blit(self._veil, (0, 0))

        mpos = pygame.mouse.get_pos()

        # Distressed horror title with crimson drop-shadow & subtle chromatic micro-glitch
        glitch_on = (now % 4.6) < 0.14
        gx = int(math.sin(now * 120.0) * 5.0) if glitch_on else 0
        ttl_sh = self.f_title.render("ĐỪNG CHỚP MẮT", True, (176, 22, 28))
        ttl = self.f_title.render("ĐỪNG CHỚP MẮT", True, WHITE)
        self.screen.blit(ttl_sh, (self.w // 2 - ttl.get_width() // 2 + 3 + gx, 84))
        if glitch_on:
            ttl_c = self.f_title.render("ĐỪNG CHỚP MẮT", True, (92, 228, 224))
            ttl_c.set_alpha(120)
            self.screen.blit(ttl_c, (self.w // 2 - ttl.get_width() // 2 - gx, 82))
        self.screen.blit(ttl, (self.w // 2 - ttl.get_width() // 2, 82))
        sub = self.f_mono.render("03:17 AM  •  BODYCAM EYE-TRACKING HORROR", True, (226, 98, 102))
        self.screen.blit(sub, (self.w // 2 - sub.get_width() // 2, 160))

        st_r = pygame.Rect(self.w // 2 - 200, 206, 400, 32)
        _round_rect(self.screen, st_r, (16, 42, 42, 224) if selected_mode == "webcam" else (38, 32, 18, 224), 16)
        _round_rect(self.screen, st_r, UI_GREEN if selected_mode in ("webcam", "auto") else UI_WARN, 16, width=1)
        st_t = self.f_small.render(status_msg, True, WHITE)
        self.screen.blit(st_t, (st_r.centerx - st_t.get_width() // 2, st_r.y + 6))

        btns: Dict[str, pygame.Rect] = {}
        mode_y = 266
        mw, mgap = 224, 18
        msx = self.w // 2 - (mw * 2 + mgap) // 2
        for i, (mk, mt, ms, mc) in enumerate([
            ("webcam", "Webcam thật", "Mắt thật", UI_GREEN),
            ("auto", "AI Tự Chơi", "Tự động", UI_ACCENT),
        ]):
            r = pygame.Rect(msx + i * (mw + mgap), mode_y, mw, 58)
            am = mk == selected_mode
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (28, 62, 62, 242) if (am and hv) else ((20, 48, 48, 238) if am else ((24, 34, 42, 226) if hv else (14, 18, 24, 210))), 10)
            _round_rect(self.screen, r, mc if (am or hv) else UI_BORDER, 10, width=2 if am else 1)
            lb = self.f_body.render(mt, True, WHITE if (am or hv) else UI_DIM)
            sb = self.f_small.render(ms, True, mc if (am or hv) else UI_DIM)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.y + 7))
            self.screen.blit(sb, (r.centerx - sb.get_width() // 2, r.y + 32))
            btns[f"mode_{mk}"] = r

        dy = 360
        bw, gap = 160, 16
        sx = self.w // 2 - (bw * 3 + gap * 2) // 2
        for i, key in enumerate(DIFFICULTY_ORDER):
            cfg = DIFFICULTIES[key]
            r = pygame.Rect(sx + i * (bw + gap), dy, bw, 44)
            ad = key == selected_diff
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (30, 62, 72, 242) if (ad and hv) else ((22, 48, 56, 235) if ad else ((24, 34, 42, 224) if hv else (14, 18, 24, 208))), 10)
            _round_rect(self.screen, r, UI_ACCENT if (ad or hv) else UI_BORDER, 10, width=2 if ad else 1)
            lb = self.f_body.render(f"{cfg.label} ({cfg.rating})", True, WHITE if (ad or hv) else UI_DIM)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.centery - lb.get_height() // 2))
            btns[f"diff_{key}"] = r

        sy = 434
        sw, sgap = 92, 8
        ssx = self.w // 2 - (sw * len(STAGE_START_CHOICES) + sgap * (len(STAGE_START_CHOICES) - 1)) // 2
        for i, (sk, slbl) in enumerate(STAGE_START_CHOICES):
            r = pygame.Rect(ssx + i * (sw + sgap), sy, sw, 40)
            asg = sk == selected_stage
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (30, 60, 68, 242) if (asg and hv) else ((22, 46, 52, 235) if asg else ((24, 34, 42, 224) if hv else (14, 18, 24, 208))), 8)
            _round_rect(self.screen, r, UI_ACCENT if (asg or hv) else UI_BORDER, 8, width=2 if asg else 1)
            lb = self.f_small.render(slbl, True, WHITE if (asg or hv) else UI_DIM)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.centery - lb.get_height() // 2))
            btns[f"stage_{sk}"] = r

        start_r = pygame.Rect(self.w // 2 - 165, 504, 330, 58)
        hv_s = start_r.collidepoint(mpos)
        _round_rect(self.screen, start_r, (28, 142, 114, 248) if hv_s else (20, 118, 96, 242), 12)
        _round_rect(self.screen, start_r, UI_GREEN, 12, width=2)
        lbl = self.f_h2.render("CHẠY AI" if selected_mode == "auto" else "BẮT ĐẦU", True, WHITE)
        self.screen.blit(lbl, (start_r.centerx - lbl.get_width() // 2, start_r.centery - lbl.get_height() // 2))
        btns["start"] = start_r

        # Secondary utility buttons: Hướng dẫn chơi & Cài đặt
        uw, ugap, uy = 188, 18, 578
        usx = self.w // 2 - (uw * 2 + ugap) // 2
        for i, (uk, ulbl) in enumerate((("guide", "Hướng dẫn chơi"), ("settings", "Cài đặt"))):
            ur = pygame.Rect(usx + i * (uw + ugap), uy, uw, 44)
            hvu = ur.collidepoint(mpos)
            _round_rect(self.screen, ur, (26, 40, 48, 240) if hvu else (16, 22, 28, 222), 10)
            _round_rect(self.screen, ur, UI_ACCENT if hvu else UI_BORDER, 10, width=1)
            ul = self.f_body.render(ulbl, True, WHITE if hvu else UI_TEXT)
            self.screen.blit(ul, (ur.centerx - ul.get_width() // 2, ur.centery - ul.get_height() // 2))
            btns[uk] = ur
        return btns

    def draw_calibration(self, title: str, hint: str, progress: float, snap: CVSnapshot) -> Dict[str, pygame.Rect]:
        self.screen.fill((8, 12, 16))
        h1 = self.f_h1.render("HIỆU CHUẨN MẮT", True, UI_ACCENT)
        self.screen.blit(h1, (self.w // 2 - h1.get_width() // 2, 92))
        tt = self.f_h2.render(title, True, WHITE)
        hh = self.f_body.render(hint, True, UI_DIM)
        self.screen.blit(tt, (self.w // 2 - tt.get_width() // 2, 152))
        self.screen.blit(hh, (self.w // 2 - hh.get_width() // 2, 190))
        pygame.draw.circle(self.screen, UI_DANGER, (self.w // 2, self.h // 2), 16, 3)
        pygame.draw.circle(self.screen, UI_DANGER, (self.w // 2, self.h // 2), 6)
        bw = 420
        bx, by = self.w // 2 - bw // 2, self.h - 140
        pygame.draw.rect(self.screen, (28, 38, 44), (bx, by, bw, 12), border_radius=6)
        pygame.draw.rect(self.screen, UI_ACCENT, (bx, by, int(bw * min(1.0, progress)), 12), border_radius=6)
        et = self.f_mono.render(f"EAR {snap.ear_avg:.3f}", True, UI_DIM)
        self.screen.blit(et, (self.w // 2 - et.get_width() // 2, by + 24))
        skip_r = pygame.Rect(self.w // 2 - 80, by + 58, 160, 38)
        hv_skip = skip_r.collidepoint(pygame.mouse.get_pos())
        _round_rect(self.screen, skip_r, (32, 52, 60, 240) if hv_skip else (18, 28, 34, 228), 8)
        _round_rect(self.screen, skip_r, UI_ACCENT if hv_skip else UI_BORDER, 8, width=1)
        sk_lbl = self.f_small.render("Bỏ qua", True, WHITE)
        self.screen.blit(sk_lbl, (skip_r.centerx - sk_lbl.get_width() // 2, skip_r.centery - sk_lbl.get_height() // 2))
        if snap.debug_frame is not None:
            rgb = cv2.cvtColor(snap.debug_frame, cv2.COLOR_BGR2RGB)
            pygame.surfarray.blit_array(self._pip_surf, np.swapaxes(rgb, 0, 1))
            self.screen.blit(self._pip_surf, (self.w - 242, self.h - 187))
        return {"skip": skip_r}

    def draw_elevator_transition(
        self,
        from_level: LevelMap,
        to_level: LevelMap,
        progress: float,
        now: float,
        thud_shake: float = 0.0,
        flicker_dim: float = 0.0,
        perk_choices: Sequence[Tuple[str, str, str]] = (),
        picked_perk: str = "",
        elev_phase: str = "descending",
        close_prog: float = 1.0,
        stalker_z: float = 0.0,
        btn_flash: str = "",
        notice: str = "",
        entry_t: float = 1.0,
        entry_pose: Optional[Tuple[float, float, float]] = None,
        stalker_ref: Optional[Monster173] = None,
        next_monster_ref: Optional[Monster173] = None,
        hand_key: str = "",
        hand_t: float = 0.0,
        impact_sparks: Sequence[Sequence[float]] = (),
        bodycam: bool = True,
    ) -> Dict[str, pygame.Rect]:
        """Render seamless 3D walk-in, live corridor view, dark textured cabin & interactive COP."""
        p = max(0.0, min(1.0, progress))

        def _ss(a: float, b: float, v: float) -> float:
            t = max(0.0, min(1.0, (v - a) / max(1e-6, b - a)))
            return t * t * (3.0 - 2.0 * t)

        if elev_phase == "wait_close":
            closed = 0.0
            moving = False
            arrived = False
            desc_t = 0.0
            pitch_y = 0
        elif elev_phase == "closing":
            closed = 1.0 - (1.0 - max(0.0, min(1.0, close_prog))) ** 2
            moving = False
            arrived = False
            desc_t = 0.0
            pitch_y = 0
        elif elev_phase == "wait_floor":
            closed = 1.0
            moving = False
            arrived = False
            desc_t = 0.0
            pitch_y = 0
        else:
            if p < 0.78:
                closed = 1.0
                moving = True
                arrived = False
                desc_t = p / 0.78
                if desc_t < 0.24:
                    pitch_y = int(round(-10.0 * math.sin(math.pi * (desc_t / 0.24))))
                elif desc_t > 0.76:
                    tb = (desc_t - 0.76) / 0.24
                    pitch_y = int(round(11.0 * math.sin(math.pi * tb) * math.exp(-1.4 * tb)))
                else:
                    pitch_y = 0
            else:
                t_out = (p - 0.78) / 0.22
                closed = max(0.0, (1.0 - t_out) ** 3)
                moving = False
                arrived = True
                desc_t = 1.0
                pitch_y = 0

        if thud_shake > 0.01:
            pitch_y += int(round(math.sin(now * 68.0) * 18.0 * thud_shake))
        py = pitch_y

        # ── 1. LIVE 3D WORLD BACKGROUND (walk-in spin, red-alert stalker, or next floor!) ──
        in_walkin = (elev_phase == "wait_close" and entry_t < 0.999)
        if in_walkin:
            ex_p, ey_p = from_level.exit_pos
            epx, epy, epa = entry_pose if entry_pose is not None else (ex_p, ey_p + 0.85, -math.pi * 0.5)
            t_m1 = _ss(0.0, 0.52, entry_t)
            t_m2 = _ss(0.62, 1.0, entry_t)
            cx = epx + (ex_p - epx) * t_m1
            cy = epy + (0.86 - epy) * t_m1 + (1.02 - 0.86) * t_m2
            d_ang = ((math.pi * 0.5 - epa + math.pi) % math.tau) - math.pi
            c_ang = epa + d_ang * _ss(0.16, 0.94, entry_t)
            wb = math.sin(t_m1 * math.pi * 3.0) * 10.0 * (1.0 - t_m1)
            st_list = [stalker_ref] if stalker_ref is not None else []
            self.ray.render(
                self.screen, from_level, cx, cy, c_ang, True, st_list, [], now,
                bob_px=wb, exit_open_anim=1.0, alarm_pulse=0.5 + 0.5 * math.sin(now * 10.0),
                fear_level=0.55, bodycam=bodycam,
            )
            if entry_t < 0.58:
                return {}
            frame_in = _ss(0.58, 1.0, entry_t)
            exit_slide = 1.0 - frame_in
        elif elev_phase in ("wait_close", "closing") and closed < 0.99:
            ex_p, _ey_p = from_level.exit_pos
            st_list = [stalker_ref] if stalker_ref is not None else []
            self.ray.render(
                self.screen, from_level, ex_p, 1.02, math.pi * 0.5, True, st_list, [], now,
                bob_px=math.sin(now * 2.4) * 3.0, exit_open_anim=1.0,
                fl_ox=math.sin(now * 2.2) * 0.08, alarm_pulse=0.5 + 0.5 * math.sin(now * 10.0),
                fear_level=min(1.0, 0.45 + 0.5 * stalker_z), bodycam=bodycam,
            )
            exit_slide = 0.0
        elif elev_phase == "descending" and p >= 0.78 and closed < 0.99:
            t_open = (p - 0.78) / 0.22
            sx, sy, sang = to_level.player_spawn
            cam_y = sy + 0.40 * (1.0 - _ss(0.35, 1.0, t_open))
            nm_list = [next_monster_ref] if next_monster_ref is not None else []
            self.ray.render(
                self.screen, to_level, sx, cam_y, sang, False, nm_list, [], now,
                bob_px=math.sin(t_open * math.pi) * 5.0, fear_level=0.10, bodycam=bodycam,
            )
            exit_slide = _ss(0.88, 1.0, p)
        else:
            self.screen.fill((8, 10, 12))
            exit_slide = 0.0

        # ── 2. Sliding Weathered Dark Steel Doors + Upward Descent Sheen + Impact Sparks ──
        door_top = 96 + py
        if exit_slide < 0.99:
            dx_open = int(round((1.0 - closed) * 452.0))
            if closed > 0.005:
                self.screen.blit(self._elev_door_l, (180 - dx_open, door_top))
                self.screen.blit(self._elev_door_r, (640 + dx_open, door_top))
            if moving:
                self.screen.set_clip(pygame.Rect(180, door_top, 920, 540))
                sweep_phase = (desc_t * 2.0) % 1.0
                sweep_y = int(round((door_top + 540) - sweep_phase * (540 + 120)))
                self.screen.blit(self._elev_sweep_surf, (180, sweep_y))
                self.screen.set_clip(None)
            for sp in impact_sparks:
                if sp[4] > 0.0:
                    pygame.draw.circle(self.screen, (int(sp[5]), int(sp[6]), int(sp[7])), (int(sp[0]), int(sp[1]) + py), max(1, int(sp[8])))

        # ── 3. Pre-Baked Moody Textured Dark Cabin Interior Overlay ──
        if exit_slide > 0.005:
            sc_z = 1.0 + 0.34 * exit_slide
            zw, zh = int(round(self.w * sc_z)), int(round(768 * sc_z))
            zoom_cab = pygame.transform.smoothscale(self._elev_cabin_surf, (zw, zh))
            zoom_cab.set_alpha(int(255 * max(0.0, 1.0 - exit_slide)))
            self.screen.blit(zoom_cab, (self.w // 2 - zw // 2, self.h // 2 - zh // 2 + py))
            return {}
        self.screen.blit(self._elev_cabin_surf, (0, -24 + py))

        # Shared LED animation state: cascading downward chevron + vertical floor-digit roll (6 -> 5)!
        if arrived:
            led_col = (56, 238, 142)
        elif moving:
            led_col = (250, 176, 66)
        else:
            led_col = (242, 112, 72)
        if desc_t <= 0.35:
            roll_t = 0.0
        elif desc_t >= 0.65:
            roll_t = 1.0
        else:
            rt = (desc_t - 0.35) / 0.30
            roll_t = rt * rt * (3.0 - 2.0 * rt)
        chev_phase = (now * 2.2) % 1.0 if moving else 0.5

        def _draw_led_display(rect: pygame.Rect, num_font: pygame.font.Font, chev_w: int, chev_h: int) -> None:
            pygame.draw.rect(self.screen, (112, 118, 126), rect.inflate(4, 4), border_radius=4)
            pygame.draw.rect(self.screen, (10, 12, 16), rect, border_radius=3)
            self.screen.set_clip(rect)
            cx_i = rect.x + rect.width // 3
            if moving:
                span = rect.height + chev_h * 2
                for off in (0.0, 0.5):
                    ph = (chev_phase + off) % 1.0
                    cy_c = int(rect.y - chev_h + ph * span)
                    pygame.draw.polygon(self.screen, led_col, [(cx_i - chev_w, cy_c - chev_h // 2), (cx_i + chev_w, cy_c - chev_h // 2), (cx_i, cy_c + chev_h // 2)])
            else:
                cy_c = rect.centery
                pygame.draw.polygon(self.screen, led_col, [(cx_i - chev_w, cy_c - chev_h // 2), (cx_i + chev_w, cy_c - chev_h // 2), (cx_i, cy_c + chev_h // 2)])
            nx = rect.x + int(rect.width * 0.68)
            roll_span = rect.height + 6
            s_from = num_font.render(f"{from_level.floor_num}", True, led_col)
            s_to = num_font.render(f"{to_level.floor_num}", True, led_col)
            y_from = rect.centery - s_from.get_height() // 2 - int(round(roll_t * roll_span))
            y_to = rect.centery - s_to.get_height() // 2 + int(round((1.0 - roll_t) * roll_span))
            if roll_t < 0.999:
                self.screen.blit(s_from, (nx - s_from.get_width() // 2, y_from))
            if roll_t > 0.001:
                self.screen.blit(s_to, (nx - s_to.get_width() // 2, y_to))
            self.screen.set_clip(None)

        # 4. Smoked-Glass Overhead Transom LED Indicator & COP Panel Buttons
        _draw_led_display(pygame.Rect(556, 60 + py, 168, 30), self.f_h2, 9, 12)
        mpos = pygame.mouse.get_pos()
        cop_btns: Dict[str, pygame.Rect] = {}
        pulse_hi = 0.55 + 0.45 * math.sin(now * 11.0)
        cop_r = pygame.Rect(1148, 154 + py, 116, 418)
        _draw_led_display(pygame.Rect(cop_r.x + 18, cop_r.y + 52, cop_r.width - 36, 28), self.f_body, 6, 8)
        for bi, fnum in enumerate((6, 5, 4, 3, 2, 1)):
            bx = cop_r.x + (34 if bi % 2 == 0 else 82)
            by = cop_r.y + 118 + (bi // 2) * 56
            br = pygame.Rect(bx - 19, by - 19, 38, 38)
            cop_btns[f"floor_{fnum}"] = br
            fk = f"floor_{fnum}"
            is_pressed = (btn_flash == fk)
            is_dest = (fnum == to_level.floor_num)
            is_from = (fnum == from_level.floor_num) and not arrived
            hv = br.collidepoint(mpos)
            by_d = by + (2 if is_pressed else 0)
            if elev_phase == "wait_floor" and is_dest:
                pygame.draw.circle(self.screen, (255, 208, 78), (bx, by_d), int(20 + 6 * pulse_hi), 3)
                tag_s = self.f_mono.render(f"BẤM [{fnum}] ▸", True, (255, 232, 118))
                tag_r = pygame.Rect(cop_r.x - tag_s.get_width() - 26, by - 14, tag_s.get_width() + 16, 28)
                _round_rect(self.screen, tag_r, (24, 18, 6, 236), 6)
                _round_rect(self.screen, tag_r, UI_WARN, 6, width=2)
                self.screen.blit(tag_s, (tag_r.x + 8, tag_r.y + 5))
            ring_col = (56, 238, 142) if (is_dest and arrived) else (WHITE if is_pressed else (UI_ACCENT if hv else ((248, 188, 78) if (is_dest or is_from) else (62, 68, 76))))
            pygame.draw.circle(self.screen, (26, 30, 34), (bx, by_d), 18)
            pygame.draw.circle(self.screen, (232, 224, 202) if (is_dest or hv) else (142, 148, 156), (bx, by_d), 15)
            pygame.draw.circle(self.screen, ring_col, (bx, by_d), 16, 2)
            bt = self.f_mono.render(str(fnum), True, (20, 22, 26))
            self.screen.blit(bt, (bx - bt.get_width() // 2, by_d - bt.get_height() // 2))
        for bx, is_open_b in ((cop_r.x + 34, True), (cop_r.x + 82, False)):
            by = cop_r.y + 306
            bkey = "open" if is_open_b else "close"
            br = pygame.Rect(bx - 18, by - 18, 36, 36)
            cop_btns[f"btn_{bkey}"] = br
            hv = br.collidepoint(mpos)
            is_pressed = (btn_flash == bkey)
            by_d = by + (2 if is_pressed else 0)
            if elev_phase == "wait_close" and not is_open_b:
                pygame.draw.circle(self.screen, (96, 248, 238), (bx, by_d), int(20 + 6 * pulse_hi), 3)
                tag_s = self.f_mono.render("ĐÓNG [SPACE] ▸", True, (162, 255, 252))
                tag_r = pygame.Rect(cop_r.x - tag_s.get_width() - 26, by - 14, tag_s.get_width() + 16, 28)
                _round_rect(self.screen, tag_r, (6, 24, 28, 238), 6)
                _round_rect(self.screen, tag_r, UI_ACCENT, 6, width=2)
                self.screen.blit(tag_s, (tag_r.x + 8, tag_r.y + 5))
            pygame.draw.circle(self.screen, (26, 30, 34), (bx, by_d), 16)
            pygame.draw.circle(self.screen, (218, 236, 242) if (hv or (elev_phase == "wait_close" and not is_open_b)) else (148, 154, 162), (bx, by_d), 13)
            if hv or is_pressed:
                pygame.draw.circle(self.screen, WHITE if is_pressed else UI_ACCENT, (bx, by_d), 16, 2)
            pygame.draw.line(self.screen, (26, 30, 34), (bx, by_d - 6), (bx, by_d + 6), 2)
            if is_open_b:
                pygame.draw.polygon(self.screen, (26, 30, 34), [(bx - 8, by_d), (bx - 3, by_d - 4), (bx - 3, by_d + 4)])
                pygame.draw.polygon(self.screen, (26, 30, 34), [(bx + 8, by_d), (bx + 3, by_d - 4), (bx + 3, by_d + 4)])
            else:
                pygame.draw.polygon(self.screen, (26, 30, 34), [(bx - 2, by_d), (bx - 8, by_d - 4), (bx - 8, by_d + 4)])
                pygame.draw.polygon(self.screen, (26, 30, 34), [(bx + 2, by_d), (bx + 8, by_d - 4), (bx + 8, by_d + 4)])
        ax, ay = cop_r.centerx, cop_r.y + 362
        ar = pygame.Rect(ax - 18, ay - 18, 36, 36)
        cop_btns["btn_alarm"] = ar
        ay_d = ay + (2 if btn_flash == "alarm" else 0)
        pygame.draw.circle(self.screen, (36, 14, 16), (ax, ay_d), 16)
        pygame.draw.circle(self.screen, (228, 60, 56) if ar.collidepoint(mpos) else (178, 38, 36), (ax, ay_d), 13)
        pygame.draw.circle(self.screen, (248, 212, 128), (ax, ay_d), 5, 1)

        # 5. Animated First-Person Gloved Hand Pressing Clicked Button!
        if hand_key and 0.0 < hand_t < 1.0:
            tgt = cop_btns.get(hand_key)
            self._draw_elev_hand(tgt.center if tgt is not None else cop_r.center, hand_t)

        # 6. Bodycam Horror Atmosphere & Mid-Descent Flicker Blackout
        self.screen.blit(self._vignette, (0, 0))
        if bodycam:
            gx_o = int((now * 67.0) % 24)
            gy_o = int((now * 43.0) % 24)
            self.screen.blit(self._grain_big, (-gx_o, -gy_o))
            if int(now * 2.0) % 2 == 0:
                pygame.draw.circle(self.screen, (238, 52, 52), (34, 30), 5)
            self.screen.blit(self.f_mono.render("REC  03:17  •  CABIN", True, (214, 222, 226)), (46, 22))
        tot_dim = 0
        if moving:
            tot_dim += int(24.0 * math.exp(-(((desc_t - 0.50) / 0.14) ** 2)))
        if flicker_dim > 0.01:
            tot_dim += int(min(225.0, flicker_dim * 220.0))
        if tot_dim > 0:
            self._elev_dim_veil.fill((6, 6, 10, min(230, tot_dim)))
            self.screen.blit(self._elev_dim_veil, (0, 0))

        # 7. Interactive Phase Directives & Toast Notice
        if elev_phase == "wait_close" and entry_t >= 0.78:
            dir_r = pygame.Rect(self.w // 2 - 260, 122, 520, 42)
            _round_rect(self.screen, dir_r, (36, 10, 14, 232), 10)
            _round_rect(self.screen, dir_r, UI_DANGER, 10, width=2)
            dt_s = self.f_h2.render("BẤM ĐÓNG CỬA [>|<] HOẶC [SPACE]!", True, WHITE)
            self.screen.blit(dt_s, (dir_r.centerx - dt_s.get_width() // 2, dir_r.centery - dt_s.get_height() // 2))
        elif elev_phase == "wait_floor":
            dir_r = pygame.Rect(self.w // 2 - 270, 122, 540, 42)
            _round_rect(self.screen, dir_r, (12, 24, 30, 232), 10)
            _round_rect(self.screen, dir_r, UI_WARN, 10, width=2)
            dt_s = self.f_h2.render(f"CHỌN TẦNG [{to_level.floor_num}] TRÊN BẢNG BÊN PHẢI!", True, (255, 232, 138))
            self.screen.blit(dt_s, (dir_r.centerx - dt_s.get_width() // 2, dir_r.centery - dt_s.get_height() // 2))

        if notice:
            nt_s = self.f_mono.render(notice, True, (255, 198, 124))
            nt_r = pygame.Rect(self.w // 2 - (nt_s.get_width() + 34) // 2, 174, nt_s.get_width() + 34, 30)
            _round_rect(self.screen, nt_r, (24, 14, 12, 224), 8)
            _round_rect(self.screen, nt_r, UI_WARN, 8, width=1)
            self.screen.blit(nt_s, (nt_r.centerx - nt_s.get_width() // 2, nt_r.centery - nt_s.get_height() // 2))

        # 8. Roguelite Elevator Emergency Locker Perk Choice overlay (only while descending!)
        if elev_phase == "descending" and perk_choices and 0.08 <= p <= 0.86:
            if not picked_perk:
                hdr_r = pygame.Rect(self.w // 2 - 290, 214, 580, 38)
                _round_rect(self.screen, hdr_r, (8, 12, 16, 224), 10)
                _round_rect(self.screen, hdr_r, UI_WARN, 10, width=1)
                h_t = self.f_mono.render("TỦ KHẨN CẤP THANG MÁY — CHỌN 1 TRANG BỊ [1] / [2]", True, UI_WARN)
                self.screen.blit(h_t, (hdr_r.centerx - h_t.get_width() // 2, hdr_r.centery - h_t.get_height() // 2))
                cw, cgap = 340, 28
                sx = self.w // 2 - (cw * len(perk_choices) + cgap * (len(perk_choices) - 1)) // 2
                for i, (_pk, p_title, p_desc) in enumerate(perk_choices[:2]):
                    r = pygame.Rect(sx + i * (cw + cgap), 278, cw, 128)
                    hv = r.collidepoint(mpos)
                    _round_rect(self.screen, r, (18, 42, 46, 240) if hv else (10, 16, 22, 228), 12)
                    _round_rect(self.screen, r, UI_GREEN if hv else UI_ACCENT, 12, width=2 if hv else 1)
                    badge_s = self.f_mono.render(f"[{i + 1}]", True, UI_WARN)
                    self.screen.blit(badge_s, (r.x + 18, r.y + 16))
                    tt_s = self.f_h2.render(p_title, True, WHITE)
                    self.screen.blit(tt_s, (r.x + 56, r.y + 13))
                    dd_s = self.f_small.render(p_desc, True, UI_TEXT)
                    self.screen.blit(dd_s, (r.x + 18, r.y + 62))
                    sel_s = self.f_mono.render("Bấm để trang bị", True, UI_GREEN if hv else UI_DIM)
                    self.screen.blit(sel_s, (r.x + 18, r.bottom - 28))
                    cop_btns[f"perk_{i}"] = r
            else:
                ok_s = self.f_h2.render(f"ĐÃ TRANG BỊ: {picked_perk}", True, UI_GREEN)
                ok_r = pygame.Rect(self.w // 2 - (ok_s.get_width() + 48) // 2, 316, ok_s.get_width() + 48, 46)
                _round_rect(self.screen, ok_r, (10, 32, 24, 232), 10)
                _round_rect(self.screen, ok_r, UI_GREEN, 10, width=2)
                self.screen.blit(ok_s, (ok_r.centerx - ok_s.get_width() // 2, ok_r.centery - ok_s.get_height() // 2))
        return cop_btns

    def draw_escape_sequence(
        self,
        progress: float,
        now: float,
        chapter: int = 1,
        level: Optional[LevelMap] = None,
        stalker_ref: Optional[Monster173] = None,
        bodycam: bool = True,
    ) -> None:
        """Render cinematic 2.2s Tầng 1 escape climax: doors slam on live 3D lunging monster -> dawn relief."""
        p = max(0.0, min(1.0, progress))
        closed = min(1.0, (p / 0.24) ** 0.7) if p < 0.24 else 1.0
        shake_x = 0
        shake_y = 0
        if 0.24 <= p <= 0.62:
            decay = max(0.0, 1.0 - (p - 0.24) / 0.38)
            shake_x = int(math.sin(now * 92.0) * 14.0 * decay)
            shake_y = int(math.cos(now * 85.0) * 18.0 * decay)

        if closed < 0.99 and level is not None:
            ex_p = float(level.exit_pos[0])
            st_list = [stalker_ref] if stalker_ref is not None else []
            self.ray.render(
                self.screen, level, ex_p, 1.02, math.pi * 0.5, True, st_list, [], now,
                exit_open_anim=1.0, alarm_pulse=0.5 + 0.5 * math.sin(now * 14.0),
                fear_level=0.95, bodycam=bodycam,
            )
        else:
            self.screen.fill((14, 8, 10))
            if closed < 0.99:
                scale_m = 0.85 + 0.50 * min(1.0, p / 0.28)
                mw, mh = int(260 * scale_m * 1.45), int(400 * scale_m * 1.45)
                m_spr = pygame.transform.smoothscale(self.ray.monster_sprites[4], (mw, mh))
                self.screen.blit(m_spr, (self.w // 2 - mw // 2 + shake_x, self.h // 2 - mh // 2 + 42 + shake_y))

        dx_open = int(round((1.0 - closed) * 452.0))
        door_top = 96 + shake_y
        self.screen.blit(self._elev_door_l, (180 - dx_open + shake_x, door_top))
        self.screen.blit(self._elev_door_r, (640 + dx_open + shake_x, door_top))
        self.screen.blit(self._elev_cabin_surf, (shake_x, -24 + shake_y))

        if 0.24 <= p <= 0.56:
            imp_a = max(0.0, 1.0 - (p - 0.24) / 0.32)
            for si in range(22):
                ang_s = (si * 2.399) + p * 8.0
                dist_s = (12.0 + (p - 0.24) * 380.0) * (0.4 + 0.6 * ((si % 5) / 4.0))
                sx_p = int(self.w // 2 + math.cos(ang_s) * dist_s * 0.8 + shake_x)
                sy_p = int(self.h // 2 + math.sin(ang_s) * dist_s * 1.1 + shake_y)
                pygame.draw.circle(self.screen, (255, int(190 + 60 * imp_a), 96), (sx_p, sy_p), max(2, int(4 * imp_a)))

        if bodycam:
            self.screen.blit(self._vignette, (0, 0))
        if p >= 0.42:
            rp = min(1.0, (p - 0.42) / 0.58)
            self._js_flash.fill((28, 96, 68, int(rp * 138)))
            self.screen.blit(self._js_flash, (0, 0))
            bpm_drop = int(168 - (168 - 76) * (rp ** 0.75))
            bpm_col = UI_GREEN if bpm_drop < 105 else (UI_WARN if bpm_drop < 135 else UI_DANGER)
            t_a = int(min(1.0, rp * 1.45) * 255)
            card_r = pygame.Rect(self.w // 2 - 310, self.h // 2 - 78, 620, 168)
            _round_rect(self.screen, card_r, (8, 14, 14, int(196 * min(1.0, rp * 1.3))), 14)
            _round_rect(self.screen, card_r, (104, 236, 162, int(165 * min(1.0, rp * 1.3))), 14, width=1)
            h_s = self.f_h1.render("CỬA THANG MÁY ĐÃ ĐÓNG KÍN", True, WHITE)
            h_s.set_alpha(t_a)
            sub_s = self.f_h2.render(f"BẠN ĐÃ THOÁT KHỎI ĐÊM 03:17 AM — KHU {chapter}", True, UI_GREEN)
            sub_s.set_alpha(t_a)
            bpm_s = self.f_mono.render(f"NHỊP TIM: {bpm_drop} BPM  •  TÍN HIỆU ỔN ĐỊNH", True, bpm_col)
            bpm_s.set_alpha(t_a)
            self.screen.blit(h_s, (self.w // 2 - h_s.get_width() // 2, self.h // 2 - 56))
            self.screen.blit(sub_s, (self.w // 2 - sub_s.get_width() // 2, self.h // 2 + 4))
            self.screen.blit(bpm_s, (self.w // 2 - bpm_s.get_width() // 2, self.h // 2 + 48))

    def draw_jumpscare(self, progress: float, now: float) -> None:
        """Render explosive 0.68s photorealistic Hollow Stalker close-up jumpscare -> VHS SIGNAL LOST."""
        p = max(0.0, min(1.0, progress))
        if p < 0.72:
            zp = p / 0.72
            scale = 1.02 + 0.44 * (zp ** 0.52)
            bg_j = self.ray.jumpscare_img
            jw, jh = bg_j.get_width(), bg_j.get_height()
            sw = int(round(jw * scale))
            sh = int(round(jh * scale))
            zoomed = pygame.transform.smoothscale(bg_j, (sw, sh))
            anchor_x, anchor_y = 0.50, 0.46
            dx = int(math.sin(now * 145.0 + p * 42.0) * (14.0 + 22.0 * zp))
            dy = int(math.cos(now * 118.0 + p * 57.0) * (10.0 + 18.0 * zp))
            ox = int(round(self.w * anchor_x - sw * anchor_x)) + dx
            oy = int(round(self.h * anchor_y - sh * anchor_y)) + dy
            self.screen.fill((6, 2, 4))
            self.screen.blit(zoomed, (ox, oy))
            # Pulsing crimson pinpoint eye flares locked inside hollow sockets
            eye_pulse = 0.65 + 0.35 * math.sin(now * 48.0)
            for eu, ev in ((0.4750, 0.2139), (0.5234, 0.2208)):
                ex = ox + int(round(eu * sw))
                ey = oy + int(round(ev * sh))
                r_out = max(6, int((11 + 8 * zp) * eye_pulse))
                pygame.draw.circle(self.screen, (190, 20, 24), (ex, ey), r_out, 2)
                pygame.draw.circle(self.screen, (255, 58, 48), (ex, ey), max(3, int(5 * eye_pulse)))
                pygame.draw.circle(self.screen, (255, 232, 224), (ex, ey), 2)
            # Violent cold strobe flash & crimson tear on alternating beats
            beat = int(now * 32.0) % 3
            if beat == 0:
                self._js_flash.fill((255, 255, 255, int(68 * (1.0 - zp * 0.35))))
                self.screen.blit(self._js_flash, (0, 0))
            elif beat == 1:
                self._js_flash.fill((198, 18, 24, 52))
                self.screen.blit(self._js_flash, (0, 0))
            self.screen.blit(self._js_vignette, (0, 0))
        else:
            # Instant hard cut to black VHS static snow + SIGNAL LOST
            noise = self._static_rng.integers(0, 195, (180, 320), dtype=np.uint8)
            self._static_buf[:, :, 0] = noise
            self._static_buf[:, :, 1] = noise
            self._static_buf[:, :, 2] = noise
            pygame.surfarray.blit_array(self._static_surf, np.swapaxes(self._static_buf, 0, 1))
            pygame.transform.scale(self._static_surf, (self.w, self.h), self.screen)
            self._js_flash.fill((4, 2, 6, 125))
            self.screen.blit(self._js_flash, (0, 0))
            if (int(now * 12.0) % 2) == 0:
                sl = self.f_title.render("SIGNAL LOST", True, (242, 48, 52))
                self.screen.blit(sl, (self.w // 2 - sl.get_width() // 2, self.h // 2 - 42))
            err = self.f_mono.render("CAM-ERR 0x173  //  BODYCAM FEED TERMINATED", True, (226, 230, 232))
            self.screen.blit(err, (self.w // 2 - err.get_width() // 2, self.h // 2 + 30))

    def draw_stage_banner(self, level: LevelMap, alpha_ratio: float) -> None:
        if alpha_ratio <= 0.01:
            return
        s = self._banner_surf
        s.fill((4, 6, 10, int(min(1.0, alpha_ratio) * 238)))
        ttl = self.f_title.render(level.title, True, WHITE)
        sub = self.f_h2.render(level.subtitle, True, UI_WARN)
        s.blit(ttl, (self.w // 2 - ttl.get_width() // 2, self.h // 2 - 42))
        s.blit(sub, (self.w // 2 - sub.get_width() // 2, self.h // 2 + 28))
        self.screen.blit(s, (0, 0))

    def draw_pause(self, muted: bool, eye_turn: bool) -> Dict[str, pygame.Rect]:
        self.screen.blit(self._pause_veil, (0, 0))
        box = pygame.Rect(self.w // 2 - 235, self.h // 2 - 205, 470, 410)
        _round_rect(self.screen, box, (12, 16, 22, 244), 14)
        _round_rect(self.screen, box, UI_BORDER, 14, width=2)
        h = self.f_h1.render("TẠM DỪNG", True, WHITE)
        self.screen.blit(h, (box.centerx - h.get_width() // 2, box.y + 22))
        mpos = pygame.mouse.get_pos()
        btns: Dict[str, pygame.Rect] = {}
        for i, (k, lbl) in enumerate([
            ("resume", "Tiếp tục chơi (ESC)"),
            ("settings", "Cài đặt"),
            ("guide", "Hướng dẫn chơi"),
            ("recal", "Hiệu chuẩn lại mắt"),
            ("menu", "Về Menu chính"),
        ]):
            r = pygame.Rect(box.x + 42, box.y + 82 + i * 54, box.width - 84, 42)
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (30, 58, 66, 242) if (i == 0 and hv) else ((22, 42, 48, 232) if i == 0 else ((28, 38, 46, 232) if hv else (18, 22, 28, 220))), 8)
            _round_rect(self.screen, r, UI_ACCENT if (i == 0 or hv) else UI_BORDER, 8, width=1)
            lb = self.f_body.render(lbl, True, WHITE)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.centery - lb.get_height() // 2))
            btns[k] = r
        ctl = self.f_mono.render("WASD • SHIFT: Chạy • F: Flash • X: Nháy 1 Mắt • B: Chớp • M: Map", True, UI_DIM)
        self.screen.blit(ctl, (box.centerx - ctl.get_width() // 2, box.bottom - 36))
        return btns

    def draw_settings(
        self,
        master_vol: float,
        muted: bool,
        ear_thr: float,
        turn_mult: float,
        eye_turn: bool,
        show_minimap: bool,
        bodycam: bool = True,
    ) -> Dict[str, pygame.Rect]:
        self.screen.blit(self._pause_veil, (0, 0))
        card = pygame.Rect(self.w // 2 - 370, self.h // 2 - 280, 740, 560)
        _round_rect(self.screen, card, (10, 14, 20, 248), 14)
        _round_rect(self.screen, card, UI_ACCENT, 14, width=2)
        h = self.f_h1.render("CÀI ĐẶT", True, WHITE)
        self.screen.blit(h, (card.centerx - h.get_width() // 2, card.y + 22))
        pygame.draw.line(self.screen, UI_BORDER, (card.x + 36, card.y + 68), (card.right - 36, card.y + 68))

        mpos = pygame.mouse.get_pos()
        btns: Dict[str, pygame.Rect] = {}

        def _stepper(y_row: int, label: str, sub: str, val_txt: str, k_down: str, k_up: str, extra_mute: bool = False) -> None:
            self.screen.blit(self.f_body.render(label, True, UI_TEXT), (card.x + 42, y_row + (2 if sub else 10)))
            if sub:
                self.screen.blit(self.f_small.render(sub, True, UI_DIM), (card.x + 42, y_row + 26))
            right_edge = card.right - 42
            if extra_mute:
                mr = pygame.Rect(right_edge - 76, y_row + 4, 76, 36)
                hvm = mr.collidepoint(mpos)
                _round_rect(self.screen, mr, (68, 28, 30, 240) if muted else (22, 58, 48, 236), 8)
                _round_rect(self.screen, mr, (UI_DANGER if muted else UI_GREEN) if not hvm else UI_ACCENT, 8, width=1)
                ml = self.f_small.render("Bật" if muted else "Tắt tiếng", True, WHITE)
                self.screen.blit(ml, (mr.centerx - ml.get_width() // 2, mr.centery - ml.get_height() // 2))
                btns["mute_toggle"] = mr
                right_edge -= 88
            up_r = pygame.Rect(right_edge - 40, y_row + 4, 40, 36)
            val_r = pygame.Rect(up_r.x - 98, y_row + 4, 90, 36)
            dn_r = pygame.Rect(val_r.x - 48, y_row + 4, 40, 36)
            for rk, r, sym in ((k_down, dn_r, "-"), (k_up, up_r, "+")):
                hv = r.collidepoint(mpos)
                _round_rect(self.screen, r, (34, 56, 66, 244) if hv else (20, 28, 36, 236), 8)
                _round_rect(self.screen, r, UI_ACCENT if hv else UI_BORDER, 8, width=1)
                st = self.f_h2.render(sym, True, WHITE)
                self.screen.blit(st, (r.centerx - st.get_width() // 2, r.centery - st.get_height() // 2 - 1))
                btns[rk] = r
            _round_rect(self.screen, val_r, (14, 20, 26, 236), 8)
            _round_rect(self.screen, val_r, UI_BORDER, 8, width=1)
            vt = self.f_mono.render(val_txt, True, UI_WARN if extra_mute and muted else UI_ACCENT)
            self.screen.blit(vt, (val_r.centerx - vt.get_width() // 2, val_r.centery - vt.get_height() // 2))

        def _toggle(y_row: int, label: str, sub: str, on: bool, key: str) -> None:
            self.screen.blit(self.f_body.render(label, True, UI_TEXT), (card.x + 42, y_row + (2 if sub else 10)))
            if sub:
                self.screen.blit(self.f_small.render(sub, True, UI_DIM), (card.x + 42, y_row + 26))
            tr = pygame.Rect(card.right - 156, y_row + 4, 114, 36)
            hv = tr.collidepoint(mpos)
            _round_rect(self.screen, tr, (24, 78, 60, 244) if on else (26, 30, 36, 236), 8)
            _round_rect(self.screen, tr, (UI_GREEN if on else UI_BORDER) if not hv else UI_ACCENT, 8, width=2 if on else 1)
            tl = self.f_mono.render("BẬT" if on else "TẮT", True, WHITE if on else UI_DIM)
            self.screen.blit(tl, (tr.centerx - tl.get_width() // 2, tr.centery - tl.get_height() // 2))
            btns[key] = tr

        y0 = card.y + 88
        vol_txt = "TẮT" if muted else f"{int(round(master_vol * 100))}%"
        _stepper(y0, "Âm lượng tổng", "Áp dụng cho hơi thở, tim đập & thang máy", vol_txt, "vol_down", "vol_up", extra_mute=True)
        _stepper(y0 + 66, "Độ nhạy nhắm mắt (EAR)", "Thấp = khó bắt nhắm hơn • Phím [ / ]", f"{ear_thr:.3f}", "ear_down", "ear_up")
        _stepper(y0 + 132, "Tốc độ xoay góc nhìn", "Tốc độ xoay khi ấn ←/→ hoặc Q/E", f"{int(round(turn_mult * 100))}%", "turn_down", "turn_up")
        _toggle(y0 + 198, "Xoay góc bằng ánh mắt [F2]", "Liếc mắt hoặc nghiêng đầu nhẹ để xoay camera", eye_turn, "eye_turn")
        _toggle(y0 + 264, "Hiển thị bản đồ nhỏ [M]", "Minimap góc dưới bên trái màn hình", show_minimap, "minimap")
        _toggle(y0 + 330, "Hiệu ứng Bodycam / Nhiễu phim", "Bụi đèn pin, hạt nhiễu phim & dấu thời gian REC", bodycam, "bodycam")

        fy = card.bottom - 66
        pygame.draw.line(self.screen, UI_BORDER, (card.x + 36, fy - 18), (card.right - 36, fy - 18))
        for k, lbl, bx, bw, bc in (
            ("reset", "Mặc định", card.x + 42, 180, UI_WARN),
            ("close", "Đóng (ESC)", card.right - 222, 180, UI_GREEN),
        ):
            r = pygame.Rect(bx, fy, bw, 44)
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (24, 84, 62, 246) if (k == "close" and hv) else ((18, 60, 46, 238) if k == "close" else ((36, 42, 50, 240) if hv else (20, 26, 34, 232))), 10)
            _round_rect(self.screen, r, bc if (k == "close" or not hv) else UI_ACCENT, 10, width=2 if k == "close" else 1)
            lb = self.f_body.render(lbl, True, WHITE)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.centery - lb.get_height() // 2))
            btns[k] = r
        return btns

    def draw_guide(self) -> Dict[str, pygame.Rect]:
        self.screen.blit(self._pause_veil, (0, 0))
        card = pygame.Rect(self.w // 2 - 430, self.h // 2 - 296, 860, 592)
        _round_rect(self.screen, card, (10, 14, 20, 248), 14)
        _round_rect(self.screen, card, UI_ACCENT, 14, width=2)
        h = self.f_h1.render("HƯỚNG DẪN CHƠI", True, WHITE)
        self.screen.blit(h, (card.centerx - h.get_width() // 2, card.y + 22))
        pygame.draw.line(self.screen, UI_BORDER, (card.x + 36, card.y + 68), (card.right - 36, card.y + 68))

        # Left column: Luật sinh tồn + Điều khiển
        lx = card.x + 38
        pygame.draw.line(self.screen, UI_BORDER, (card.centerx, card.y + 84), (card.centerx, card.bottom - 92))

        y = card.y + 88
        self.screen.blit(self.f_h2.render("LUẬT SINH TỒN", True, UI_ACCENT), (lx, y))
        y += 36
        for line in (
            "• Mở mắt nhìn thẳng quái → quái ĐỨNG YÊN.",
            "• Nhìn khóa tâm lâu → ĐỐT QUÁI & đẩy lùi 2.6m!",
            "• Chớp mắt (Blink-Shift) → lộ PIN, FLASH, trạm ẩn",
            "  và dấu chân quái xuyên qua tường phòng!",
            "• Xong nhiệm vụ → BÁO ĐỘNG ĐỎ, chạy vào thang máy!",
        ):
            self.screen.blit(self.f_small.render(line, True, UI_TEXT), (lx, y))
            y += 26

        y += 24
        self.screen.blit(self.f_h2.render("ĐIỀU KHIỂN", True, UI_ACCENT), (lx, y))
        y += 36
        for key_txt, desc in (
            ("W A S D / ↑ ↓", "Di chuyển (đi lùi để canh quái)"),
            ("← / → hoặc Q / E", "Xoay góc nhìn"),
            ("SHIFT", "Chạy nước rút (tốn thể lực)"),
            ("F", "Chớp Flash đóng băng quái"),
            ("SPACE", "Bấm đúng vùng vàng Skill-Check (+32%)"),
            ("Chớp mắt [B]", "Song Giới Âm Giới • mở Tường Ảo"),
            ("Nháy 1 mắt [X]", "X-Ray + Phản Đòn + Xuyên Tường"),
            ("[1] / [2]", "Chọn trang bị trong thang máy"),
            ("R / M / ESC", "Căn mắt • Bản đồ • Tạm dừng"),
        ):
            kt = self.f_mono.render(key_txt, True, UI_WARN)
            self.screen.blit(kt, (lx, y + 1))
            self.screen.blit(self.f_small.render(desc, True, UI_TEXT), (lx + 150, y))
            y += 24

        # Right column: Các loại nhiệm vụ + Thang máy & Khu mới
        rx = card.centerx + 30
        y = card.y + 88
        self.screen.blit(self.f_h2.render("CÁC LOẠI NHIỆM VỤ", True, UI_WARN), (rx, y))
        y += 36
        for col, name, desc in (
            (UI_WARN, "Cầu Dao", "Đứng gần để đóng cầu dao 100%"),
            (UI_ACCENT, "Đài Radio", "Đến đúng trạm sáng trước khi hết giờ"),
            ((214, 118, 255), "Quét Võng Mạc", "Lại gần và nhìn thẳng vào bảng tím"),
            ((245, 110, 72), "Khóa Đỏ", "Mở khóa xen kẽ giữa các đợt mất điện"),
            (UI_GREEN, "Vùng Gọi Thang Máy", "Giữ vị trí trong vòng xanh (Tầng 1)"),
        ):
            pygame.draw.circle(self.screen, col, (rx + 8, y + 10), 6)
            pygame.draw.circle(self.screen, WHITE, (rx + 8, y + 10), 8, 1)
            self.screen.blit(self.f_body.render(name, True, col), (rx + 26, y - 2))
            self.screen.blit(self.f_small.render(desc, True, UI_TEXT), (rx + 26, y + 20))
            y += 46

        y += 12
        self.screen.blit(self.f_h2.render("THANG MÁY & KHU MỚI", True, UI_GREEN), (rx, y))
        y += 34
        for line in (
            "• Xong hết trạm → đèn thang máy chuyển xanh,",
            "  cửa inox trượt mở để đi xuống tầng tiếp.",
            "• Thoát đủ 6 tầng (T6 → T1) để chiến thắng",
            "  và ấn Tiếp tục sang Khu 2, Khu 3... khó dần!",
        ):
            self.screen.blit(self.f_small.render(line, True, UI_TEXT), (rx, y))
            y += 24

        # Close button
        mpos = pygame.mouse.get_pos()
        cr = pygame.Rect(card.centerx - 120, card.bottom - 68, 240, 44)
        hvc = cr.collidepoint(mpos)
        _round_rect(self.screen, cr, (24, 96, 68, 248) if hvc else (18, 72, 52, 238), 10)
        _round_rect(self.screen, cr, UI_GREEN, 10, width=2)
        cl = self.f_body.render("Đã hiểu (ESC)", True, WHITE)
        self.screen.blit(cl, (cr.centerx - cl.get_width() // 2, cr.centery - cl.get_height() // 2))
        return {"close": cr}

    def draw_ending(
        self,
        ending_id: str,
        stats: SessionStats,
        export_msg: str,
        chapter: int = 1,
        floors_cleared: int = 0,
    ) -> Dict[str, pygame.Rect]:
        win = ending_id == "victory"
        col = UI_GREEN if win else UI_DANGER
        if not win:
            self.screen.fill((8, 2, 4))
            self.screen.blit(self.ray.jumpscare_img, (0, 0))
            self.screen.blit(self._end_veil, (0, 0))
        else:
            self.screen.fill((8, 14, 16))
            self.screen.blit(self._end_win_glow, (0, 0))

        card = pygame.Rect(self.w // 2 - 390, 62 if win else 88, 780, 598 if win else 544)
        _round_rect(self.screen, card, (6, 8, 12, 238), 14)
        _round_rect(self.screen, card, col, 14, width=2)
        badge = self.f_mono.render("VICTORY" if win else "SIGNAL LOST", True, col)
        title_str = f"THOÁT KHỎI ÁC MỘNG — KHU {chapter}" if win else (f"TÍN HIỆU BỊ NGẮT — KHU {chapter}" if chapter > 1 else "TÍN HIỆU BỊ NGẮT — BỊ BẮT")
        ttl = self.f_h1.render(title_str, True, WHITE)
        self.screen.blit(badge, (card.centerx - badge.get_width() // 2, card.y + 30))
        self.screen.blit(ttl, (card.centerx - ttl.get_width() // 2, card.y + 64))

        if win:
            nxt_txt = f"Mở khóa Khu {chapter + 1}: 6 tầng mới khó hơn • Quái nhanh hơn • Thử thách tăng dần"
            nxt_s = self.f_small.render(nxt_txt, True, UI_GREEN)
            self.screen.blit(nxt_s, (card.centerx - nxt_s.get_width() // 2, card.y + 114))

        # Survivor Grade Badge (S+ / A / B / C)
        grade_code, grade_title = stats.survivor_grade
        g_col = (255, 224, 96) if grade_code == "S+" else (UI_GREEN if grade_code == "A" else (UI_ACCENT if grade_code == "B" else UI_DANGER))
        gr_r = pygame.Rect(card.right - 168, card.y + 24, 128, 76)
        _round_rect(self.screen, gr_r, (14, 18, 24, 236), 10)
        _round_rect(self.screen, gr_r, g_col, 10, width=2)
        gc_s = self.f_h1.render(grade_code, True, g_col)
        gt_s = self.f_small.render(grade_title, True, WHITE)
        self.screen.blit(gc_s, (gr_r.centerx - gc_s.get_width() // 2, gr_r.y + 6))
        self.screen.blit(gt_s, (gr_r.centerx - gt_s.get_width() // 2, gr_r.bottom - 24))

        gy = card.y + (154 if win else 148)
        pygame.draw.line(self.screen, UI_BORDER, (card.x + 48, gy), (card.right - 48, gy))
        cleared_n = max(floors_cleared, 6 if win else 0)
        rows = [
            ("Thời gian chơi", f"{stats.elapsed_sec:.1f} s"),
            ("Đã vượt qua", f"{cleared_n} tầng (Khu {chapter})"),
            ("Skill-Check hoàn hảo", f"{stats.perfect_checks}"),
            ("Echo-Blink xuyên tường", f"{stats.echo_blinks}"),
            ("Số pha suýt chết", f"{stats.close_calls}"),
            ("Tỉ lệ giữ quái đứng yên", f"{stats.freeze_ratio_pct:.1f}%"),
        ]
        for i, (k, v) in enumerate(rows):
            ci, ri = i % 2, i // 2
            rx, ry = card.x + 62 + ci * 356, gy + 34 + ri * 40
            self.screen.blit(self.f_small.render(k, True, UI_DIM), (rx, ry))
            self.screen.blit(self.f_mono.render(v, True, WHITE), (rx + 188, ry + 1))

        mpos = pygame.mouse.get_pos()
        btns: Dict[str, pygame.Rect] = {}
        by = card.bottom - (68 if win else 76)

        if win:
            cont_r = pygame.Rect(card.centerx - 260, by - 70, 520, 48)
            hv_c = cont_r.collidepoint(mpos)
            _round_rect(self.screen, cont_r, (24, 96, 68, 248) if hv_c else (18, 72, 52, 238), 10)
            _round_rect(self.screen, cont_r, UI_GREEN, 10, width=2)
            cont_lbl = self.f_h2.render(f"Tiếp tục sang Khu {chapter + 1}  (6 tầng khó hơn)", True, WHITE)
            self.screen.blit(cont_lbl, (cont_r.centerx - cont_lbl.get_width() // 2, cont_r.centery - cont_lbl.get_height() // 2))
            btns["continue"] = cont_r

        retry_lbl = f"Chơi lại Khu {chapter}" if chapter > 1 else "Chơi lại"
        for key, lbl, bx, bw, bcol in [
            ("export", "Xuất CSV", card.x + 62, 200, UI_WARN),
            ("retry", retry_lbl, card.x + 290, 200, UI_ACCENT if win else UI_GREEN),
            ("menu", "Menu", card.x + 518, 200, UI_BORDER),
        ]:
            r = pygame.Rect(bx, by, bw, 44 if win else 46)
            hv = r.collidepoint(mpos)
            _round_rect(self.screen, r, (28, 42, 52, 246) if hv else (18, 28, 34, 240), 10)
            _round_rect(self.screen, r, bcol if (key == "retry" or not hv) else UI_ACCENT, 10, width=2 if (key == "retry" or hv) else 1)
            lb = self.f_body.render(lbl, True, WHITE)
            self.screen.blit(lb, (r.centerx - lb.get_width() // 2, r.centery - lb.get_height() // 2))
            btns[key] = r
        if export_msg:
            em = self.f_mono.render(export_msg, True, UI_ACCENT)
            self.screen.blit(em, (card.centerx - em.get_width() // 2, (by - 102) if win else (by - 30)))
        return btns

    def draw_debug_overlay(self, snap: CVSnapshot, monster: Monster173, level: LevelMap) -> None:
        panel = pygame.Rect(18, 120, 252, 198)
        _round_rect(self.screen, panel, (6, 10, 14, 224), 10)
        _round_rect(self.screen, panel, UI_ACCENT, 10, width=1)
        lines = [
            f"CV DEBUG [F1] | {snap.mode}",
            f"EAR   : {snap.ear_avg:.3f} (thr {snap.ear_threshold:.3f})",
            f"Eye   : {snap.eye_state} | Face:{int(snap.face_found)}",
            f"GazeX : {snap.gaze_x:+.2f} ({snap.gaze_zone})",
            f"Head  : Y{snap.head_yaw:+.2f} P{snap.head_pitch:+.2f}",
            f"Map   : {level.code} | {snap.fps:.1f} FPS",
            f"M173  : {monster.state} @ {monster.dist:.2f}",
            f"Seen  : {monster.is_seen} LOS:{monster.los_clear} FOV:{monster.in_fov}",
        ]
        for i, ln in enumerate(lines):
            self.screen.blit(self.f_mono.render(ln, True, UI_ACCENT if i == 0 else UI_TEXT), (panel.x + 12, panel.y + 10 + i * 22))
