"""Story acts, Object Detection scan objectives, combat waves, and endings for 72 Giờ Tận Thế."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from config import UI_ACCENT, UI_DANGER, UI_GREEN, UI_WARN


@dataclass(frozen=True)
class ScanTask:
    category: str             # "liquid" | "tech" | "intel" | "tool" | "any"
    title: str
    reward_text: str
    reward_energy: int = 1
    reward_medkits: int = 0
    reward_hp: int = 0
    hours_cost: float = 0.0


@dataclass(frozen=True)
class ActSpec:
    index: int
    day_tag: str
    title: str
    subtitle: str
    start_hours: float
    pre_scans: Tuple[ScanTask, ...]
    waves: Tuple[Tuple[str, ...], ...]
    post_scans: Tuple[ScanTask, ...] = ()
    walk_next_title: str = ""
    walk_next_sub: str = ""


ACT_SPECS: Dict[int, ActSpec] = {
    0: ActSpec(
        index=0,
        day_tag="NGÀY 1",
        title="NGÀY 1 — BỆNH VIỆN DÃ CHIẾN",
        subtitle="72 giờ trước khi thành phố bị xóa sổ",
        start_hours=72.0,
        pre_scans=(
            ScanTask(
                category="liquid",
                title="QUÉT DUNG DỊCH KHỬ KHUẨN",
                reward_text="Mở khóa cửa & +1 Thuốc",
                reward_energy=1,
                reward_medkits=1,
            ),
        ),
        waves=(
            ("STALKER",),
            ("STALKER", "SPITTER"),
        ),
        walk_next_title="NGÀY 2 — THƯ VIỆN & TRẠM TÍN HIỆU",
        walk_next_sub="Đi bộ tới thư viện tìm công thức vắc-xin...",
    ),
    1: ActSpec(
        index=1,
        day_tag="NGÀY 2",
        title="NGÀY 2 — THƯ VIỆN & TRẠM TÍN HIỆU",
        subtitle="48 giờ còn lại — giải mã công thức & gọi trực thăng",
        start_hours=48.0,
        pre_scans=(
            ScanTask(
                category="intel",
                title="QUÉT TÀI LIỆU / SÁCH Y HỌC",
                reward_text="Giải mã công thức & +2 Điện",
                reward_energy=2,
            ),
            ScanTask(
                category="tech",
                title="QUÉT THIẾT BỊ PHÁT TÍN HIỆU",
                reward_text="Bật đài SOS & +1 Thuốc",
                reward_energy=1,
                reward_medkits=1,
            ),
        ),
        waves=(
            ("SPITTER", "STALKER"),
            ("BRUTE",),
        ),
        walk_next_title="NGÀY 3 — PHÒNG LAB VẮC-XIN",
        walk_next_sub="Đi bộ xuống khu phòng thí nghiệm trung tâm...",
    ),
    2: ActSpec(
        index=2,
        day_tag="NGÀY 3",
        title="NGÀY 3 — PHÒNG LAB VẮC-XIN",
        subtitle="24 giờ cuối — pha chế huyết thanh & phá cửa sân thượng",
        start_hours=24.0,
        pre_scans=(
            ScanTask(
                category="liquid",
                title="QUÉT LỌ MẪU HUYẾT THANH",
                reward_text="Nạp huyết thanh & +20 HP",
                reward_energy=2,
                reward_hp=20,
            ),
            ScanTask(
                category="tool",
                title="QUÉT DỤNG CỤ / KÉO CẮT KHÓA",
                reward_text="Mở cửa sân thượng & +1 Thuốc",
                reward_energy=1,
                reward_medkits=1,
            ),
        ),
        waves=(
            ("BRUTE", "SPITTER"),
            ("STALKER", "BRUTE"),
        ),
        walk_next_title="GIỜ CUỐI — SÂN THƯỢNG",
        walk_next_sub="Trực thăng đang tới — đối đầu Bệnh Nhân Số 0!",
    ),
    3: ActSpec(
        index=3,
        day_tag="GIỜ CUỐI",
        title="GIỜ CUỐI — SÂN THƯỢNG",
        subtitle="Đánh bại Bệnh Nhân Số 0 & giơ vật phát sáng gọi trực thăng!",
        start_hours=8.0,
        pre_scans=(),
        waves=(
            ("PATIENT_ZERO",),
        ),
        post_scans=(
            ScanTask(
                category="any",
                title="QUÉT VẬT THỂ BẤT KỲ KÍCH PHÁO SÁNG!",
                reward_text="Trực thăng hạ cánh giải cứu!",
                reward_energy=0,
            ),
        ),
    ),
    4: ActSpec(
        index=4,
        day_tag="VÔ TẬN",
        title="VÔ TẬN — VÙNG CÁCH LY",
        subtitle="Giữ mạng qua từng đợt dị thể & quét đồ tiếp tế",
        start_hours=99.0,
        pre_scans=(),
        waves=(("STALKER", "SPITTER"),),
    ),
}

ENDING_DATA: Dict[str, Dict[str, object]] = {
    "true": {
        "title": "PHƯƠNG THUỐC HY VỌNG",
        "badge": "TRUE ENDING",
        "color": UI_GREEN,
        "lines": [
            "Pháo sáng vút lên giữa cơn mưa xám. Trực thăng cứu hộ hạ cánh đúng phút cuối.",
            "Bạn đã mang đủ tài liệu, mẫu huyết thanh và tiêu diệt Bệnh Nhân Số 0.",
            "Thành phố sẽ được cứu trước khi đồng hồ điểm 00:00.",
        ],
    },
    "good": {
        "title": "THOÁT KHỎI ĐỊA NGỤC",
        "badge": "GOOD ENDING",
        "color": UI_ACCENT,
        "lines": [
            "Bệnh Nhân Số 0 gục ngã trên sân thượng đầy mảnh kính.",
            "Tín hiệu SOS đã đưa bạn rời khỏi khu cách ly an toàn.",
        ],
    },
    "bad_hp": {
        "title": "GỤC NGÃ TRONG ĐÊM",
        "badge": "BAD ENDING",
        "color": UI_DANGER,
        "lines": [
            "Sức lực cạn kiệt giữa vòng vây của lũ dị thể.",
            "Hãy dùng Khiên (Xòe tay) đúng lúc vòng đỏ đầy và Thuốc (Ngón cái lên) để hồi máu.",
        ],
    },
    "bad_time": {
        "title": "HẾT 72 GIỜ",
        "badge": "TIME OUT",
        "color": UI_WARN,
        "lines": [
            "Đồng hồ đã điểm 00:00. Đợt không kích phong tỏa toàn bộ thành phố.",
            "Lần tới hãy giơ vật thể thật nhanh hơn để tiết kiệm thời gian!",
        ],
    },
    "endless": {
        "title": "KẾT THÚC SINH TỒN",
        "badge": "VÔ TẬN",
        "color": (214, 122, 232),
        "lines": [
            "Bạn đã cầm cự kiên cường giữa khu cách ly vô tận.",
        ],
    },
}
