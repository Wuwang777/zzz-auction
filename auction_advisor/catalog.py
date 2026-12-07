"""藏品目录，由图鉴匹配和估值引擎共同使用。"""

import csv
from dataclasses import dataclass
from pathlib import Path


RARITY_ORDER = {"C": 0, "B": 1, "A": 2, "S": 3, "Z": 4}
CATEGORIES = ("战术装备", "工业物资", "日用服饰", "珠宝饰品", "音像文件", "收藏纪念")
CATALOG_FIELDS = ("idx", "rarity", "type", "value", "w", "h")


class AssetError(ValueError):
    """Required asset data could not be loaded."""


@dataclass(frozen=True)
class CatalogItem:
    idx: int
    rarity: str
    category: str
    value: int
    width: int
    height: int


def load_catalog(path: Path) -> tuple[CatalogItem, ...]:
    items = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not set(CATALOG_FIELDS).issubset(reader.fieldnames or ()):
                raise AssetError(f"{path} 缺少列：{', '.join(CATALOG_FIELDS)}")
            for row in reader:
                try:
                    idx = int(row["idx"])
                    item = CatalogItem(
                        idx,
                        row["rarity"],
                        row["type"],
                        int(row["value"]),
                        int(row["w"]),
                        int(row["h"]),
                    )
                except (TypeError, ValueError) as error:
                    raise AssetError(
                        f"{path}:{reader.line_num} 藏品数值不合法"
                    ) from error
                if idx in items:
                    raise AssetError(f"{path}:{reader.line_num} 藏品编号 {idx} 重复")
                if (
                    idx < 0
                    or item.rarity not in RARITY_ORDER
                    or item.category not in CATEGORIES
                    or item.value < 0
                    or item.width < 1
                    or item.height < 1
                ):
                    raise AssetError(
                        f"{path}:{reader.line_num} 藏品 {idx} 的数据不合法"
                    )
                items[idx] = item
    except (OSError, UnicodeError, csv.Error) as error:
        raise AssetError(f"无法读取藏品目录 {path}：{error}") from error
    if not items:
        raise AssetError(f"{path} 没有藏品记录")
    return tuple(items.values())
