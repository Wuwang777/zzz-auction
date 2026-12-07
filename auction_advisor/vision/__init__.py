"""视觉层：截图 → 识别 → 维护信息，产出 `Observation`。

对外只需要 `VisionAnalyzer.parse_screen(img, ocr) -> dict`，
以及 `MatchSession` 负责把连续帧合并成可信观测。
本层不认识求解器、不认识鼠标。
"""

from . import merge, ocr, parse
from .merge import MatchSession

# 兼容旧代码：`from auction_advisor.vision import VisionAnalyzer` 等写法保持不变。
for _mod in (parse, merge, ocr):
    globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})

__all__ = ["VisionAnalyzer", "MatchSession", "parse", "merge", "ocr", "parse_screen"]
