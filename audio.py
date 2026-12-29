"""Atmospheric horror audio engine for Đừng Chớp Mắt (3D Containment Escape)."""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pygame

SR = 44100


def _stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    pan = float(np.clip(pan, -1.0, 1.0))
    pcm = np.column_stack((mono * math.sqrt((1.0 - pan) * 0.5), mono * math.sqrt((1.0 + pan) * 0.5)))
    return (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)


def _env(n: int, att: float = 0.01, dec: float = 0.05) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.clip(t / max(att, 1e-4), 0.0, 1.0) * np.clip((1.0 - t) / max(dec, 1e-4), 0.0, 1.0)


def _bp(sig: np.ndarray, lo: float, hi: float, order: int = 3) -> np.ndarray:
    n = sig.size
    if n == 0:
        return sig.astype(np.float32)
    nyq = SR * 0.5
    lo_c = max(20.0, min(lo, nyq - 150.0))
    hi_c = max(lo_c + 10.0, min(nyq - 100.0, hi))
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    lp = 1.0 / np.sqrt(1.0 + (freqs / hi_c) ** (2 * order))
    hp = np.where(freqs > 0.0, 1.0 / np.sqrt(1.0 + (lo_c / np.maximum(freqs, 1e-6)) ** (2 * order)), 0.0)
    spec = np.fft.rfft(sig.astype(np.float32))
    return np.fft.irfft(spec * (lp * hp), n=n).astype(np.float32)


def _lp(sig: np.ndarray, fc: float, order: int = 3) -> np.ndarray:
    n = sig.size
    if n == 0:
        return sig.astype(np.float32)
    fc_c = min(SR * 0.5 - 100.0, max(25.0, fc))
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    h = 1.0 / np.sqrt(1.0 + (freqs / fc_c) ** (2 * order))
    spec = np.fft.rfft(sig.astype(np.float32))
    return np.fft.irfft(spec * h, n=n).astype(np.float32)


def _reverb(sig: np.ndarray, delays=(70, 145, 260, 410), decay: float = 0.44) -> np.ndarray:
    out = sig.copy().astype(np.float32)
    for i, ms in enumerate(delays):
        off = int(SR * ms / 1000.0)
        if off < out.size:
            out[off:] += sig[:-off] * (decay * (0.76 ** i))
    return _lp(out, 5200.0, 2)


def _norm(sig: np.ndarray, peak: float = 0.86) -> np.ndarray:
    m = float(np.max(np.abs(sig)))
    return sig if m < 1e-6 else (sig / m) * peak


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """1/f-shaped pink noise for organic human airflow texture."""
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(white)
    spec /= np.maximum(1.0, np.sqrt(np.maximum(freqs, 1.0) / 80.0))
    return np.fft.irfft(spec, n=n).astype(np.float32)


class HorrorAudio:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.muted = False
        self.master_volume: float = 0.85
        self.sounds: Dict[str, pygame.mixer.Sound] = {}
        self._drone_ch: Optional[pygame.mixer.Channel] = None
        self._bgm_ch: Optional[pygame.mixer.Channel] = None
        self._breath_ch: Optional[pygame.mixer.Channel] = None
        self._hb_ch: Optional[pygame.mixer.Channel] = None
        self._breath_timer = 1.6
        self._hb_timer = 1.0
        self._breath_alt = 0
        self._rng = np.random.default_rng(173)
        if not self.enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SR, size=-16, channels=2, buffer=1024)
            pygame.mixer.set_num_channels(20)
            self._build_all()
            self._drone_ch = pygame.mixer.Channel(0)
            self._bgm_ch = pygame.mixer.Channel(1)
            self._breath_ch = pygame.mixer.Channel(2)
            self._hb_ch = pygame.mixer.Channel(3)
            self._drone_ch.play(self.sounds["drone"], loops=-1)
            self._drone_ch.set_volume(0.18 * self.master_volume)
            self._bgm_ch.play(self.sounds["mystery_bgm"], loops=-1)
            self._bgm_ch.set_volume(0.28 * self.master_volume)
        except Exception:
            self.enabled = False

    def _mk(self, sig: np.ndarray) -> pygame.mixer.Sound:
        return pygame.sndarray.make_sound(_stereo(sig))

    def _build_mystery_bgm(self) -> np.ndarray:
        dur = 16.0
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False).astype(np.float32)
        pad = np.zeros(n, dtype=np.float32)
        for st, et, fs in (
            (0.0, 4.0, (73.42, 110.0, 155.56)),
            (4.0, 8.0, (58.27, 110.0, 138.59)),
            (8.0, 12.0, (55.0, 82.41, 130.81)),
            (12.0, 16.0, (73.42, 103.83, 146.83)),
        ):
            i0, i1 = int(st * SR), int(et * SR)
            lt = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
            seg = sum(np.sin(2 * np.pi * f * lt * (et - st)) + 0.6 * np.sin(2 * np.pi * f * 1.006 * lt * (et - st)) for f in fs) * 0.22
            pad[i0:i1] += seg * (np.sin(np.pi * lt) ** 0.75)
        mel = np.zeros(n, dtype=np.float32)
        for on, f in ((0.6, 293.66), (2.2, 311.13), (3.4, 220.0), (5.2, 277.18), (6.6, 293.66), (9.0, 261.63), (10.5, 233.08), (12.0, 220.0), (14.2, 146.83)):
            i0 = int(on * SR)
            nd = min(int(2.2 * SR), n - i0)
            lt = np.linspace(0.0, nd / SR, nd, endpoint=False)
            mel[i0:i0 + nd] += (0.55 * np.sin(2 * np.pi * f * lt) + 0.35 * np.sin(2 * np.pi * f * 0.994 * lt)) * np.clip(lt / 0.02, 0.0, 1.0) * np.exp(-lt * 1.7) * 0.55
        air = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 160.0, 580.0, 2) * (0.4 + 0.35 * np.sin(2 * np.pi * 0.125 * t)) * 0.20
        mix = _reverb(pad * 0.65 + mel * 0.85, (190, 380, 610), 0.40) + air
        fd = int(SR * 0.18)
        ramp = np.linspace(0.0, 1.0, fd, dtype=np.float32)
        mix[:fd] *= ramp
        mix[-fd:] *= ramp[::-1]
        return _norm(mix, 0.54)

    def _build_sting(self, dur: float, peak: float) -> np.ndarray:
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False).astype(np.float32)
        sub = (np.sin(2 * np.pi * (62.0 - 24.0 * (t / dur)) * t) + 0.5 * np.sin(2 * np.pi * 38.0 * t)) * np.exp(-t * 4.0)
        cl = np.zeros(n, dtype=np.float32)
        for fb, amp, det in ((185.0, 0.40, 1.0), (196.0, 0.38, 1.008), (261.6, 0.30, 0.995), (370.0, 0.24, 1.011)):
            vib = 1.0 + 0.012 * np.sin(2 * np.pi * 6.5 * t)
            ph = 2 * np.pi * np.cumsum(fb * det * vib) / SR
            cl += (np.sin(ph) + 0.35 * np.tanh(np.sin(ph * 1.002) * 2.2)) * amp
        cl *= np.clip(t / 0.012, 0.0, 1.0) * np.exp(-t * 2.2)
        raw = self._rng.normal(0.0, 1.0, n).astype(np.float32)
        sh = (_bp(raw, 880.0, 2200.0, 3) * 0.85 + _bp(raw, 2300.0, 3900.0, 2) * 0.5) * np.clip(t / 0.01, 0.0, 1.0) * np.exp(-t * 3.1)
        return _norm(_reverb(sub * 0.95 + cl * 0.85 + sh * 0.78), peak)

    def _build_breath(self, inh_s: float, pause_s: float, exh_s: float, panic: bool = False, pitch_shift: float = 1.0) -> np.ndarray:
        """Synthesize realistic multi-formant human breath (nasal inhale -> hold -> warm chest exhale)."""
        # Inhale: nasal/glottal multi-formant airflow
        ni = int(SR * inh_s)
        ti = np.linspace(0.0, 1.0, ni, endpoint=False, dtype=np.float32)
        env_i = (ti ** 0.65) * ((1.0 - ti) ** 0.95)
        env_i /= max(1e-4, float(np.max(env_i)))
        p_in = _pink_noise(self._rng, ni)
        f1_in = _bp(p_in, 720.0 * pitch_shift, 1080.0 * pitch_shift, 3) * 0.72
        f2_in = _bp(p_in, 2050.0 * pitch_shift, 2850.0 * pitch_shift, 2) * 0.28
        in_s = (f1_in + f2_in) * env_i * (1.05 if panic else 0.92)

        # Glottal hold at top of breath
        hold = np.zeros(int(SR * pause_s), dtype=np.float32)

        # Exhale: warmer open-mouth/chest airflow + subtle tremor
        ne = int(SR * exh_s)
        te = np.linspace(0.0, 1.0, ne, endpoint=False, dtype=np.float32)
        env_e = (te ** 0.42) * np.exp(-2.7 * te)
        env_e /= max(1e-4, float(np.max(env_e)))
        trem_hz = (5.2 if panic else 3.8) * pitch_shift
        trem = 1.0 + (0.09 if panic else 0.05) * np.sin(2.0 * np.pi * trem_hz * te * exh_s)
        p_ex = _pink_noise(self._rng, ne)
        f1_ex = _bp(p_ex, 380.0 * pitch_shift, 600.0 * pitch_shift, 3) * 0.70
        f2_ex = _bp(p_ex, 1120.0 * pitch_shift, 1520.0 * pitch_shift, 2) * 0.34
        air_ex = _bp(p_ex, 2400.0, 3500.0, 2) * 0.14
        ex_s = (f1_ex + f2_ex + air_ex) * env_e * trem
        if panic:
            # Subtle damped vocal-cord sigh undertone during panicked exhale
            tt = np.linspace(0.0, exh_s, ne, endpoint=False, dtype=np.float32)
            glott = np.sin(2.0 * np.pi * (128.0 * pitch_shift - 22.0 * te) * tt) * np.exp(-3.6 * te) * (te ** 0.5)
            ex_s += glott * 0.08 * _lp(p_ex, 260.0, 2)

        raw = np.concatenate([in_s, hold, ex_s])
        # Dry enclosed-room mic reflection
        return _norm(_reverb(raw, delays=(32, 74), decay=0.16), 0.78)

    def _build_elevator_ride(self) -> np.ndarray:
        dur = 2.6
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        env = np.clip(t / 0.25, 0.0, 1.0) * np.clip((dur - t) / 0.35, 0.0, 1.0)
        shaft = _lp(_pink_noise(self._rng, n), 165.0, 3) * 0.72
        hum = (0.42 * np.sin(2.0 * np.pi * 52.0 * t) + 0.22 * np.sin(2.0 * np.pi * 78.0 * t)) * 0.55
        clunk = np.zeros(n, dtype=np.float32)
        for ct in (0.42, 0.98, 1.54, 2.08):
            i0 = int(ct * SR)
            nl = min(int(0.14 * SR), n - i0)
            lt = np.linspace(0.0, nl / SR, nl, endpoint=False, dtype=np.float32)
            clunk[i0:i0 + nl] += _bp(self._rng.normal(0.0, 1.0, nl).astype(np.float32), 95.0, 380.0, 2) * np.exp(-lt * 24.0) * 0.45
        return _norm(_reverb((shaft + hum + clunk) * env, (65, 130, 220), 0.26), 0.68)

    def _build_elevator_ding(self) -> np.ndarray:
        dur = 0.65
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        bell = (0.72 * np.sin(2.0 * np.pi * 784.0 * t) + 0.28 * np.sin(2.0 * np.pi * 1568.0 * t)) * np.clip(t / 0.005, 0.0, 1.0) * np.exp(-t * 5.2)
        return _norm(_reverb(bell, (90, 185), 0.28), 0.62)

    def _build_shock_sting(self) -> np.ndarray:
        """Razor-sharp dissonant bowed-string screech + sub-bass drop for post-blink shock."""
        dur = 0.95
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        sub_f = 58.0 - 34.0 * np.clip(t / 0.55, 0.0, 1.0)
        sub = np.sin(2.0 * np.pi * np.cumsum(sub_f) / SR) * np.exp(-t * 3.8)
        strings = np.zeros(n, dtype=np.float32)
        for fb, amp, det, vib_hz in (
            (698.46, 0.36, 1.000, 7.2),
            (739.99, 0.34, 1.007, 6.4),
            (1046.50, 0.28, 0.994, 8.1),
            (1108.73, 0.22, 1.012, 5.9),
        ):
            vib = 1.0 + 0.018 * np.sin(2.0 * np.pi * vib_hz * t)
            ph = 2.0 * np.pi * np.cumsum(fb * det * vib) / SR
            strings += (np.sin(ph) + 0.42 * np.tanh(np.sin(ph * 1.003) * 2.6)) * amp
        strings *= np.clip(t / 0.008, 0.0, 1.0) * np.exp(-t * 2.9)
        scrape = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1400.0, 4800.0, 3) * np.clip(t / 0.006, 0.0, 1.0) * np.exp(-t * 4.2) * 0.48
        return _norm(_reverb(sub * 0.95 + strings * 0.72 + scrape, (85, 175, 310), 0.42), 0.92)

    def _build_whisper_ghost(self) -> np.ndarray:
        """Eerie formant-swept breathy pink-noise whisper for stereo ambient scares."""
        dur = 1.6
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        p = _pink_noise(self._rng, n)
        # Split into 3 overlapping whispered syllables with rising formant shimmer
        syll = (
            np.exp(-((t - 0.30) / 0.19) ** 2)
            + 0.82 * np.exp(-((t - 0.78) / 0.22) ** 2)
            + 0.90 * np.exp(-((t - 1.24) / 0.20) ** 2)
        )
        f1_lo = _bp(p, 650.0, 920.0, 3)
        f1_hi = _bp(p, 920.0, 1180.0, 3)
        f2_lo = _bp(p, 1680.0, 2150.0, 2)
        f2_hi = _bp(p, 2120.0, 2650.0, 2)
        sweep = np.clip(t / dur, 0.0, 1.0)
        sig = (
            (f1_lo * (1.0 - sweep) + f1_hi * sweep) * 0.72
            + (f2_lo * (1.0 - sweep) + f2_hi * sweep) * 0.34
        ) * syll * (0.85 + 0.15 * np.sin(2.0 * np.pi * 6.5 * t))
        return _norm(_reverb(sig, (65, 145, 290, 440), 0.46), 0.76)

    def _build_light_buzz(self) -> np.ndarray:
        """Cold fluorescent ballast hum (50/100/150Hz) with sharp electrical crackle bursts."""
        dur = 0.55
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        hum = (
            0.55 * np.sin(2.0 * np.pi * 50.0 * t)
            + 0.40 * np.sin(2.0 * np.pi * 100.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 150.0 * t)
        )
        # Flicker dropout modulation
        gate = np.where((np.sin(2.0 * np.pi * 19.0 * t) + 0.35 * np.sin(2.0 * np.pi * 43.0 * t)) > -0.3, 1.0, 0.18).astype(np.float32)
        crackle = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 2200.0, 6200.0, 2)
        burst = np.zeros(n, dtype=np.float32)
        for bt in (0.04, 0.14, 0.21, 0.37, 0.46):
            i0 = int(bt * SR)
            nl = min(int(0.025 * SR), n - i0)
            lt = np.linspace(0.0, nl / SR, nl, endpoint=False, dtype=np.float32)
            burst[i0:i0 + nl] += np.exp(-lt * 110.0)
        sig = (hum * gate * 0.65 + crackle * burst * 0.95) * _env(n, 0.02, 0.08)
        return _norm(sig, 0.68)

    def _build_spark_zap(self) -> np.ndarray:
        """Crisp high-voltage electric arc snap for console charging and completion."""
        dur = 0.28
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        arc = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1800.0, 6500.0, 3) * np.exp(-t * 18.0)
        buzz = np.tanh(np.sin(2.0 * np.pi * 120.0 * t) * 2.8) * np.exp(-t * 14.0) * 0.42
        return _norm(_reverb(arc * 0.95 + buzz, (35, 82), 0.22), 0.72)

    def _build_retina_hum(self) -> np.ndarray:
        """Tense biometric laser scan hum pulsing during violet console scans."""
        dur = 0.42
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        f = 220.0 + 220.0 * (t / dur)
        ph = 2.0 * np.pi * np.cumsum(f) / SR
        mod = 0.78 + 0.22 * np.sin(2.0 * np.pi * 16.0 * t)
        shimmer = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1600.0, 3200.0, 2) * 0.14
        sig = (0.72 * np.sin(ph) * mod + 0.24 * np.sin(ph * 2.0) * mod + shimmer) * _env(n, 0.08, 0.18)
        return _norm(_reverb(sig, (48, 110), 0.24), 0.56)

    def _build_elevator_thud(self) -> np.ndarray:
        """Heavy hollow metallic boom slamming onto elevator roof mid-descent."""
        dur = 0.75
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        boom_f = 62.0 - 32.0 * np.clip(t / 0.35, 0.0, 1.0)
        boom = np.sin(2.0 * np.pi * np.cumsum(boom_f) / SR) * np.exp(-t * 5.2)
        metal = (
            0.48 * np.sin(2.0 * np.pi * 210.0 * t) * np.exp(-t * 7.5)
            + 0.36 * np.sin(2.0 * np.pi * 340.0 * t) * np.exp(-t * 9.5)
        )
        impact = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 140.0, 920.0, 2) * np.exp(-t * 14.0) * 0.65
        return _norm(_reverb(boom * 0.95 + metal * 0.75 + impact, (75, 165, 290), 0.38), 0.90)

    def _build_static_burst(self) -> np.ndarray:
        """Harsh VHS/bodycam white-noise static cut for SIGNAL LOST ending."""
        dur = 0.38
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        noise = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 300.0, 5500.0, 2)
        hum60 = np.tanh(np.sin(2.0 * np.pi * 60.0 * t) * 2.2) * 0.32
        chops = np.where(np.sin(2.0 * np.pi * 31.0 * t) > -0.65, 1.0, 0.25).astype(np.float32)
        return _norm((noise * 0.88 + hum60) * chops * _env(n, 0.01, 0.12), 0.82)

    def _build_camera_flash(self) -> np.ndarray:
        """Sharp capacitor POP/CRACK + iconic rising flashbulb recharge whine."""
        dur = 0.85
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        pop = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 650.0, 5800.0, 2) * np.exp(-t * 48.0) * 1.15
        snap_lo = np.sin(2.0 * np.pi * 160.0 * t) * np.exp(-t * 42.0) * 0.65
        t_ch = np.clip((t - 0.08) / 0.77, 0.0, 1.0)
        whine_f = 1100.0 + 2700.0 * (t_ch ** 0.75)
        whine_ph = 2.0 * np.pi * np.cumsum(whine_f) / SR
        whine_env = np.where(t >= 0.08, np.clip((t - 0.08) / 0.06, 0.0, 1.0) * np.exp(-(t - 0.08) * 2.1), 0.0)
        whine = np.sin(whine_ph) * whine_env * 0.22
        return _norm(_reverb(pop + snap_lo + whine, (42, 95), 0.20), 0.90)

    def _build_gasp_shock(self) -> np.ndarray:
        """Sharp visceral human inhale gasp on sudden turn-around shock."""
        dur = 0.48
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        p = _pink_noise(self._rng, n)
        env = (np.clip(t / 0.025, 0.0, 1.0) ** 0.35) * np.exp(-t * 5.8)
        f1 = _bp(p, 950.0, 1900.0, 3) * 0.75
        f2 = _bp(p, 1900.0, 2850.0, 2) * 0.48
        # Slight glottal catch at end of gasp
        catch = np.sin(2.0 * np.pi * 240.0 * t) * np.exp(-((t - 0.06) / 0.04) ** 2) * 0.14
        return _norm(_reverb((f1 + f2) * env + catch, (28, 66), 0.18), 0.86)

    def _build_radio_beep(self) -> np.ndarray:
        """Haunting emergency radio double-blip + static crackle tail."""
        dur = 0.34
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        b1 = ((t >= 0.0) & (t < 0.065)).astype(np.float32)
        b2 = ((t >= 0.115) & (t < 0.180)).astype(np.float32)
        tone = np.sin(2.0 * np.pi * 880.0 * t) * (b1 + b2) * 0.72
        static_tail = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1100.0, 4200.0, 2) * np.exp(-np.maximum(0.0, t - 0.16) * 14.0) * np.where(t >= 0.16, 0.28, 0.08)
        return _norm(_reverb(tone + static_tail, (55, 120), 0.25), 0.62)

    def _build_alarm_siren(self) -> np.ndarray:
        """Cavernous industrial containment klaxon siren."""
        dur = 1.25
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Triangle sweep 310Hz -> 560Hz -> 310Hz
        tri = 1.0 - np.abs((t / dur) * 2.0 - 1.0)
        freq = 310.0 + 250.0 * tri
        ph = 2.0 * np.pi * np.cumsum(freq) / SR
        horn = np.tanh((np.sin(ph) + 0.35 * np.sin(ph * 2.0) + 0.18 * np.sin(ph * 3.0)) * 2.1)
        return _norm(_reverb(horn * _env(n, 0.06, 0.14), (110, 230, 390, 560), 0.45), 0.80)

    def _build_door_slam(self) -> np.ndarray:
        """Heavy steel elevator door slam + violent metallic monster impact BANG."""
        dur = 0.72
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        slam_env = np.exp(-t * 15.0)
        slam = (_bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 180.0, 1200.0, 2) * 0.85 + 0.65 * np.sin(2.0 * np.pi * 68.0 * t)) * slam_env
        # Monster violently slamming the closed steel door at t=0.24s
        td = np.maximum(0.0, t - 0.24)
        mask = (t >= 0.24).astype(np.float32)
        bang_boom = np.sin(2.0 * np.pi * (54.0 - 18.0 * np.clip(td / 0.30, 0.0, 1.0)) * td) * np.exp(-td * 6.5) * mask
        ring = (0.52 * np.sin(2.0 * np.pi * 240.0 * td) + 0.38 * np.sin(2.0 * np.pi * 410.0 * td)) * np.exp(-td * 8.5) * mask
        crash = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 220.0, 2600.0, 2) * np.exp(-td * 14.0) * mask * 0.82
        return _norm(_reverb(slam * 0.78 + bang_boom * 1.15 + ring * 0.68 + crash, (72, 160, 285), 0.40), 0.94)

    def _build_relief_sigh(self) -> np.ndarray:
        """Warm trembling human exhale of relief layered with a soft major-add9 chord."""
        dur = 1.35
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        p = _pink_noise(self._rng, n)
        ex_env = (np.clip(t / 0.14, 0.0, 1.0) ** 0.7) * np.exp(-t * 2.1)
        breath = (_bp(p, 340.0, 620.0, 3) * 0.72 + _bp(p, 1050.0, 1450.0, 2) * 0.34) * ex_env * (0.90 + 0.10 * np.sin(2.0 * np.pi * 4.2 * t))
        pad = np.zeros(n, dtype=np.float32)
        for freq, amp in ((220.0, 0.28), (277.18, 0.24), (329.63, 0.24), (493.88, 0.20)):
            pad += (np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(2.0 * np.pi * freq * 1.003 * t)) * amp
        pad *= np.clip(t / 0.28, 0.0, 1.0) * np.exp(-t * 1.35)
        return _norm(_reverb(breath * 0.78 + pad * 0.72, (120, 260, 430), 0.42), 0.72)

    def _build_echo_pulse(self) -> np.ndarray:
        """Haunting deep underwater/cathedral sonar ping on Echo-Blink."""
        dur = 0.95
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freq = 420.0 - 130.0 * np.clip(t / dur, 0.0, 1.0)
        ph = 2.0 * np.pi * np.cumsum(freq) / SR
        ping = (np.sin(ph) * 0.72 + np.sin(ph * 1.996) * 0.24 + np.sin(ph * 0.5) * 0.30) * np.clip(t / 0.015, 0.0, 1.0) * np.exp(-t * 3.4)
        shimmer = _bp(_pink_noise(self._rng, n), 900.0, 2600.0, 2) * np.exp(-t * 4.5) * 0.16
        return _norm(_reverb(ping + shimmer, (110, 240, 390, 560), 0.52), 0.72)

    def _build_skill_ok(self) -> np.ndarray:
        """Crisp sparkling harmonic chime on Skill-Check PERFECT."""
        dur = 0.32
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        c1 = np.sin(2.0 * np.pi * 880.0 * t) * np.exp(-t * 14.0) * 0.55
        c2 = np.sin(2.0 * np.pi * 1320.0 * np.maximum(0.0, t - 0.04)) * np.exp(-np.maximum(0.0, t - 0.04) * 11.0) * (t >= 0.04) * 0.62
        snap = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 2400.0, 6200.0, 2) * np.exp(-t * 48.0) * 0.26
        return _norm(_reverb(c1 + c2 + snap, (45, 95), 0.24), 0.78)

    def _build_skill_fail(self) -> np.ndarray:
        """Harsh short-circuit buzz-bang on Skill-Check MISS."""
        dur = 0.48
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        buzz = np.tanh((np.sin(2.0 * np.pi * 140.0 * t) + 0.5 * np.sin(2.0 * np.pi * 212.0 * t)) * 3.0) * np.exp(-t * 8.0) * 0.65
        sparks = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1800.0, 6200.0, 2) * np.exp(-t * 12.0) * 0.78
        thud = np.sin(2.0 * np.pi * (68.0 - 28.0 * np.clip(t / 0.25, 0.0, 1.0)) * t) * np.exp(-t * 11.0) * 0.72
        return _norm(_reverb(buzz + sparks + thud, (50, 110), 0.26), 0.88)

    def _build_stare_burn_pop(self) -> np.ndarray:
        """Soaring UV lock-on crackle + booming monster recoil blast."""
        dur = 0.62
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freq = 920.0 * np.exp(-t * 2.2) + 180.0
        ph = 2.0 * np.pi * np.cumsum(freq) / SR
        uv = (np.sin(ph) * 0.65 + np.sin(ph * 1.5) * 0.35) * np.exp(-t * 5.8)
        zap = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1800.0, 6200.0, 2) * np.exp(-t * 14.0) * 0.85
        boom = np.sin(2.0 * np.pi * (82.0 - 40.0 * np.clip(t / 0.35, 0.0, 1.0)) * t) * np.exp(-t * 7.5) * 0.95
        return _norm(_reverb(uv + zap + boom, (65, 145, 250), 0.38), 0.92)

    def _build_item_pickup(self) -> np.ndarray:
        """Crisp mechanical latch + ascending chime on Shadow Pickup."""
        dur = 0.36
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        snap = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1600.0, 5000.0, 2) * np.exp(-t * 52.0) * 0.45
        c1 = np.sin(2.0 * np.pi * 660.0 * t) * np.exp(-t * 12.0) * 0.50
        c2 = np.sin(2.0 * np.pi * 990.0 * np.maximum(0.0, t - 0.06)) * np.exp(-np.maximum(0.0, t - 0.06) * 10.0) * (t >= 0.06) * 0.58
        return _norm(_reverb(snap + c1 + c2, (48, 102), 0.25), 0.78)

    def _build_fuse_slam(self) -> np.ndarray:
        """Heavy industrial fuse slam + warm rising electrical surge."""
        dur = 0.65
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        clunk = (np.sin(2.0 * np.pi * 72.0 * t) * 0.95 + _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 260.0, 1800.0, 2) * 0.72) * np.exp(-t * 18.0)
        freq = 120.0 + 360.0 * np.clip(t / 0.45, 0.0, 1.0)
        ph = 2.0 * np.pi * np.cumsum(freq) / SR
        hum = (np.sin(ph) * 0.45 + np.sin(ph * 2.0) * 0.20) * np.clip(t / 0.06, 0.0, 1.0) * np.exp(-t * 3.8)
        return _norm(_reverb(clunk + hum, (60, 130, 210), 0.34), 0.88)

    def _build_elev_btn(self) -> np.ndarray:
        """Crisp tactile metallic elevator panel switch clack + warm 740Hz confirmation beep."""
        dur = 0.18
        n = int(SR * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        clack = _bp(self._rng.normal(0.0, 1.0, n).astype(np.float32), 1400.0, 4800.0, 2) * np.exp(-t * 75.0) * 0.72
        beep = np.sin(2.0 * np.pi * 740.0 * t) * np.clip(t / 0.008, 0.0, 1.0) * np.exp(-t * 22.0) * 0.58
        return _norm(_reverb(clack + beep, (35, 75), 0.18), 0.76)

    def _build_all(self) -> None:
        self.sounds["mystery_bgm"] = self._mk(self._build_mystery_bgm())

        td = np.linspace(0.0, 6.0, int(SR * 6.0), endpoint=False)
        self.sounds["drone"] = self._mk(_norm(0.35 * np.sin(2 * np.pi * 41.0 * td) + 0.16 * np.sin(2 * np.pi * 61.5 * td) + 0.45 * _lp(self._rng.normal(0.0, 1.0, td.size).astype(np.float32), 190.0), 0.42))

        tfs = np.linspace(0.0, 0.18, int(SR * 0.18), endpoint=False)
        self.sounds["footstep"] = self._mk(_norm(_reverb(_lp(self._rng.normal(0.0, 1.0, tfs.size).astype(np.float32), 680.0) * np.exp(-tfs * 34.0) + 0.65 * np.sin(2 * np.pi * 76.0 * tfs) * np.exp(-tfs * 28.0), (48, 95), 0.25), 0.54))

        ts = np.linspace(0.0, 0.42, int(SR * 0.42), endpoint=False)
        self.sounds["scrape"] = self._mk(_norm(_bp(self._rng.normal(0.0, 1.0, ts.size).astype(np.float32), 110.0, 680.0, 3) * np.exp(-ts * 5.8) * _env(ts.size, 0.04, 0.30) + 0.85 * np.sin(2 * np.pi * 54.0 * ts) * np.exp(-ts * 19.0), 0.78))

        tn = np.linspace(0.0, 0.22, int(SR * 0.22), endpoint=False)
        c1 = _bp(self._rng.normal(0.0, 1.0, tn.size).astype(np.float32), 620.0, 3200.0) * np.exp(-((tn - 0.02) ** 2) / 0.00010)
        c2 = _bp(self._rng.normal(0.0, 1.0, tn.size).astype(np.float32), 520.0, 2600.0) * np.exp(-((tn - 0.09) ** 2) / 0.00014)
        self.sounds["neck_snap"] = self._mk(_norm(c1 + c2 * 0.9, 0.78))

        self.sounds["jumpscare"] = self._mk(self._build_sting(1.85, 0.95))

        tpi = np.linspace(0.0, 0.26, int(SR * 0.26), endpoint=False)
        self.sounds["pickup"] = self._mk(_norm(0.5 * np.sin(2 * np.pi * 440.0 * tpi) * np.exp(-tpi * 12.0) + 0.45 * np.sin(2 * np.pi * 659.25 * np.maximum(0.0, tpi - 0.08)) * np.exp(-np.maximum(0.0, tpi - 0.08) * 10.0) * (tpi >= 0.08), 0.62))

        tdr = np.linspace(0.0, 0.95, int(SR * 0.95), endpoint=False)
        self.sounds["door_open"] = self._mk(_norm(_lp(self._rng.normal(0.0, 1.0, tdr.size).astype(np.float32), 420.0) * _env(tdr.size, 0.1, 0.25) + 0.5 * np.sin(2 * np.pi * 58.0 * tdr) * _env(tdr.size, 0.08, 0.28), 0.68))

        tfl = np.linspace(0.0, 0.30, int(SR * 0.30), endpoint=False)
        self.sounds["forced_blink"] = self._mk(_norm(_lp(self._rng.normal(0.0, 1.0, tfl.size).astype(np.float32), 340.0) * np.exp(-tfl * 12.0) + 0.65 * np.sin(2 * np.pi * 64.0 * tfl) * np.exp(-tfl * 11.0), 0.66))

        tbm = np.linspace(0.0, 1.25, int(SR * 1.25), endpoint=False)
        self.sounds["stage_boom"] = self._mk(_norm(_reverb(0.75 * np.sin(2 * np.pi * 46.0 * tbm) * np.exp(-tbm * 2.2) + 0.45 * _lp(self._rng.normal(0.0, 1.0, tbm.size).astype(np.float32), 180.0) * np.exp(-tbm * 3.0)), 0.78))

        tv = np.linspace(0.0, 1.8, int(SR * 1.8), endpoint=False)
        ch = (0.4 * np.sin(2 * np.pi * 293.66 * tv) + 0.35 * np.sin(2 * np.pi * 440.0 * tv) + 0.3 * np.sin(2 * np.pi * 587.33 * tv)) * _env(tv.size, 0.12, 0.35)
        self.sounds["victory_chime"] = self._mk(_norm(_reverb(ch), 0.72))

        tk = np.linspace(0.0, 0.07, int(SR * 0.07), endpoint=False)
        self.sounds["key"] = self._mk(_norm(_bp(self._rng.normal(0.0, 1.0, tk.size).astype(np.float32), 380.0, 1800.0) * np.exp(-tk * 85.0), 0.40))

        # Realistic human breathing variations (alternated to avoid robotic repetition)
        self.sounds["breath_tense"] = self._mk(self._build_breath(0.62, 0.10, 0.88, panic=False, pitch_shift=0.97))
        self.sounds["breath_tense_2"] = self._mk(self._build_breath(0.56, 0.08, 0.80, panic=False, pitch_shift=1.05))
        self.sounds["breath_panic"] = self._mk(self._build_breath(0.36, 0.06, 0.48, panic=True, pitch_shift=1.00))
        self.sounds["breath_panic_2"] = self._mk(self._build_breath(0.32, 0.06, 0.42, panic=True, pitch_shift=1.08))

        self.sounds["elevator_ride"] = self._mk(self._build_elevator_ride())
        self.sounds["elevator_ding"] = self._mk(self._build_elevator_ding())

        # Muffled low-frequency chest heartbeat ("lub-dub")
        thb = np.linspace(0.0, 0.72, int(SR * 0.72), endpoint=False, dtype=np.float32)
        lub = np.sin(2.0 * np.pi * 48.0 * thb) * np.exp(-((thb - 0.06) ** 2) / 0.0012)
        dub = 0.74 * np.sin(2.0 * np.pi * 39.0 * thb) * np.exp(-((thb - 0.25) ** 2) / 0.0015)
        hb_raw = _lp(lub + dub + 0.16 * _lp(self._rng.normal(0.0, 1.0, thb.size).astype(np.float32), 115.0) * (lub + dub), 140.0, 3)
        self.sounds["heartbeat"] = self._mk(_norm(hb_raw, 0.86))

        # 7 new cinematic psychological horror SFX
        self.sounds["shock_sting"] = self._mk(self._build_shock_sting())
        self.sounds["whisper_ghost"] = self._mk(self._build_whisper_ghost())
        self.sounds["light_buzz"] = self._mk(self._build_light_buzz())
        self.sounds["spark_zap"] = self._mk(self._build_spark_zap())
        self.sounds["retina_hum"] = self._mk(self._build_retina_hum())
        self.sounds["elevator_thud"] = self._mk(self._build_elevator_thud())
        self.sounds["static_burst"] = self._mk(self._build_static_burst())

        # 6 new mission, agency & emotional climax SFX
        self.sounds["camera_flash"] = self._mk(self._build_camera_flash())
        self.sounds["gasp_shock"] = self._mk(self._build_gasp_shock())
        self.sounds["radio_beep"] = self._mk(self._build_radio_beep())
        self.sounds["alarm_siren"] = self._mk(self._build_alarm_siren())
        self.sounds["door_slam"] = self._mk(self._build_door_slam())
        self.sounds["relief_sigh"] = self._mk(self._build_relief_sigh())

        # 3 new signature-hook SFX (Echo-Blink + Skill-Check)
        self.sounds["echo_pulse"] = self._mk(self._build_echo_pulse())
        self.sounds["skill_ok"] = self._mk(self._build_skill_ok())
        self.sounds["skill_fail"] = self._mk(self._build_skill_fail())

        # 3 new gameplay overhaul SFX (Stare-Burn + Shadow Pickup + Fuse Slam)
        self.sounds["stare_burn_pop"] = self._mk(self._build_stare_burn_pop())
        self.sounds["item_pickup"] = self._mk(self._build_item_pickup())
        self.sounds["fuse_slam"] = self._mk(self._build_fuse_slam())
        self.sounds["elev_btn"] = self._mk(self._build_elev_btn())

    def set_master_volume(self, volume: float) -> float:
        self.master_volume = float(max(0.0, min(1.0, volume)))
        if self.enabled and not self.muted:
            if self._drone_ch:
                self._drone_ch.set_volume(0.18 * self.master_volume)
            if self._bgm_ch:
                self._bgm_ch.set_volume(0.28 * self.master_volume)
        return self.master_volume

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if not self.enabled:
            return
        mv = 0.0 if muted else self.master_volume
        for ch, vol in ((self._drone_ch, 0.18), (self._bgm_ch, 0.28), (self._breath_ch, 0.0), (self._hb_ch, 0.0)):
            if ch:
                ch.set_volume(vol * mv)

    def play(self, name: str, volume: float = 0.65, pan: float = 0.0) -> None:
        if not self.enabled or self.muted or self.master_volume <= 0.001:
            return
        snd = self.sounds.get(name)
        if snd is None:
            return
        ch = snd.play()
        if ch is not None:
            pan = float(np.clip(pan, -1.0, 1.0))
            v = float(np.clip(volume * self.master_volume, 0.0, 1.0))
            ch.set_volume(min(1.0, v * math.sqrt((1.0 - pan) * 0.5) * 1.4), min(1.0, v * math.sqrt((1.0 + pan) * 0.5) * 1.4))

    def update_tension(self, dt: float, proximity: float, dryness: float, active: bool) -> None:
        if not self.enabled or self.muted:
            return
        mv = self.master_volume
        stress = max(0.0, min(1.0, max(proximity, dryness * 0.8)))
        if self._drone_ch:
            drone_vol = ((0.16 + 0.30 * stress) if (active and proximity > 0.65) else ((0.16 + 0.24 * stress) if active else 0.14))
            self._drone_ch.set_volume(drone_vol * mv)
        if self._bgm_ch:
            if not active:
                bgm_vol = 0.32
            elif stress > 0.55:
                # Silence-Drop: suffocating drop in music when monster is close or power is out
                bgm_vol = max(0.04, 0.28 - (stress - 0.55) * 0.53)
            else:
                bgm_vol = max(0.16, 0.28 - stress * 0.12)
            self._bgm_ch.set_volume(bgm_vol * mv)
        if not active:
            self._breath_timer = 1.5
            self._hb_timer = 1.0
            if self._breath_ch and self._breath_ch.get_busy():
                self._breath_ch.stop()
            if self._hb_ch and self._hb_ch.get_busy():
                self._hb_ch.stop()
            return
        self._hb_timer -= dt
        if stress > 0.36 and self._hb_timer <= 0.0 and self._hb_ch and not self._hb_ch.get_busy():
            pace = max(0.38, 0.86 - (stress - 0.36) * 0.75)
            self._hb_timer = pace
            self._hb_ch.play(self.sounds["heartbeat"])
            self._hb_ch.set_volume(min(0.68, 0.18 + (stress - 0.36) * 0.78) * mv)

        self._breath_timer -= dt
        if self._breath_timer <= 0.0 and self._breath_ch and not self._breath_ch.get_busy():
            jitter = float(self._rng.uniform(0.88, 1.15))
            self._breath_alt = (self._breath_alt + 1) % 2
            if stress > 0.62:
                key = "breath_panic" if self._breath_alt == 0 else "breath_panic_2"
                self._breath_timer = 1.05 * jitter
                self._breath_ch.play(self.sounds[key])
                self._breath_ch.set_volume((0.36 + 0.22 * stress) * mv)
            elif stress > 0.30:
                key = "breath_tense" if self._breath_alt == 0 else "breath_tense_2"
                self._breath_timer = 2.15 * jitter
                self._breath_ch.play(self.sounds[key])
                self._breath_ch.set_volume((0.20 + 0.16 * stress) * mv)
            else:
                self._breath_timer = 2.0

    def stop_sfx(self, name: str) -> None:
        if not self.enabled:
            return
        snd = self.sounds.get(name)
        if snd is not None:
            try:
                snd.stop()
            except Exception:
                pass

    def stop_all(self) -> None:
        if self.enabled:
            try:
                pygame.mixer.stop()
            except Exception:
                pass
