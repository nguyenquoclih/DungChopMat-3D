"""Generate a 3-panel Blink Detection & Eye Tracking PNG chart from a session CSV."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_csv(csv_path: Path, out_png: Path | None = None) -> Path:
    df = pd.read_csv(csv_path)
    out = out_png or csv_path.with_suffix(".png")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.patch.set_facecolor("#0c1116")
    for ax in axes:
        ax.set_facecolor("#121a22")
        ax.tick_params(colors="#c9d4d0")
        ax.grid(alpha=0.18, color="#607880")
        for sp in ax.spines.values():
            sp.set_color("#34464d")

    axes[0].set_ylabel("EAR", color="#60ded6")
    axes[0].set_title("ĐỪNG CHỚP MẮT (3D) — Báo cáo Blink Detection & Eye Tracking", color="#eef0ec", fontsize=13)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_ylabel("Gaze X", color="#f0c056")
    axes[2].set_ylabel("Khoảng cách", color="#eef0ec")
    axes[2].set_xlabel("Thời gian chơi (giây)", color="#c9d4d0")

    if df.empty:
        axes[2].set_ylim(0.0, 10.0)
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "Chưa có dữ liệu mẫu (< 0.1s)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#929e9a",
                fontsize=11,
            )
    else:
        t = df["elapsed_sec"]

        axes[0].plot(t, df["ear_avg"], color="#60ded6", label="EAR", linewidth=1.8)
        axes[0].plot(t, df["ear_threshold"], color="#e44244", linestyle="--", label="Ngưỡng chớp mắt", linewidth=1.4)
        axes[0].legend(loc="upper right", facecolor="#121a22", labelcolor="#eef0ec")

        axes[1].plot(t, df["gaze_x"], color="#f0c056", label="Gaze X (-1 Trái .. +1 Phải)", linewidth=1.8)
        axes[1].axhline(-0.28, color="#506268", linestyle=":", linewidth=1.0)
        axes[1].axhline(0.28, color="#506268", linestyle=":", linewidth=1.0)
        axes[1].legend(loc="upper right", facecolor="#121a22", labelcolor="#eef0ec")

        y_max = float(df["monster_dist"].max())
        if pd.isna(y_max) or y_max <= 0.0:
            y_max = 1.0
        axes[2].plot(t, df["monster_dist"], color="#eef0ec", label="Khoảng cách quái (ô)", linewidth=2.0)
        frozen = df["monster_state"] == "FROZEN"
        hunting = ~frozen
        axes[2].fill_between(t, 0, y_max + 0.5, where=frozen, color="#60ded6", alpha=0.16, label="FROZEN (Đang nhìn)")
        axes[2].fill_between(t, 0, y_max + 0.5, where=hunting, color="#e44244", alpha=0.16, label="DI CHUYỂN (Không nhìn/Chớp)")
        axes[2].legend(loc="upper right", facecolor="#121a22", labelcolor="#eef0ec")

    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_report.py <log.csv> [out.png]")
        raise SystemExit(1)
    print(plot_csv(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) >= 3 else None))
