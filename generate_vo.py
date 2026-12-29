"""Optional helper to synthesize Vietnamese radio/tape voiceovers using edge-tts.

Run manually when online:
    python generate_vo.py

The game works completely offline using subtitles + procedural audio even without these files.
"""

import asyncio
from pathlib import Path

from config import BASE_DIR

VO_DIR = BASE_DIR / "assets" / "vo"

LINES = {
    "intro_pa": (
        "Nhắc lại quy trình cấp bốn cho nhân sự trực đêm. "
        "Tuyệt đối không rời mắt khỏi Mẫu 07. Nếu đèn chớp, hãy...",
        "vi-VN-NamMinhNeural",
        "-8%",
    ),
    "log_01": (
        "Ngày mười bốn. Mẫu 07 không phản ứng với sóng âm hay nhiệt độ. "
        "Nó chỉ dừng lại khi có võng mạc sống hướng thẳng vào nó. "
        "Chúng tôi gọi đó là hiệu ứng quan sát cưỡng bức. "
        "Ai đó đã đề nghị phá hết cửa kính. Tôi đã từ chối. Có lẽ đó là sai lầm.",
        "vi-VN-NamMinhNeural",
        "-10%",
    ),
    "log_02": (
        "Ngày hai mươi chín. Đèn khu B hỏng mạch, cứ hai mươi giây lại sập một nhịp. "
        "Nó học nhanh hơn chúng tôi tưởng. Nó biết mình không thể phá được kính khi camera cũ còn chạy. "
        "Nhưng hôm nay, cả bốn ống kính hành lang đều bị đập nát từ bên trong. Không phải bởi nó.",
        "vi-VN-NamMinhNeural",
        "-10%",
    ),
    "log_03": (
        "Nếu còn ai nghe thấy băng này. Chính tôi đã cắt điện tầng hầm để nhốt nó lại trước khi trời sáng. "
        "Tôi xin lỗi. Thang máy chỉ mở khi cả ba cầu chì sáng. "
        "Mã là bốn, không, bảy. Đừng rời mắt lúc cửa đóng. Nó thích nhất hai giây cuối cùng.",
        "vi-VN-NamMinhNeural",
        "-12%",
    ),
    "true_ending": (
        "Bạn không hề rời mắt khỏi cửa. Nhưng ai đang đứng sau bạn?",
        "vi-VN-NamMinhNeural",
        "-15%",
    ),
}


async def main() -> None:
    try:
        import edge_tts  # type: ignore
    except ImportError:
        print("edge-tts chưa được cài đặt.")
        return

    VO_DIR.mkdir(parents=True, exist_ok=True)
    for name, (text, voice, rate) in LINES.items():
        out = VO_DIR / f"{name}.mp3"
        print(f"Generating {out.name}...")
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await communicate.save(str(out))
    print("Hoàn tất tạo voiceover trong:", VO_DIR)


if __name__ == "__main__":
    asyncio.run(main())
