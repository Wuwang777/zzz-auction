"""项目资源的解析与启动校验。"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from .catalog import AssetError, CATEGORIES, CatalogItem, load_catalog
from .vision_features import ART_FEATURE_SIZE, ART_SZ, ICON_SIZE, art_feature, icon_mask


logger = logging.getLogger(__name__)
MODEL_FILES = (
    "ch_PP-OCRv4_det_infer.onnx",
    "ch_PP-OCRv4_rec_infer.onnx",
)
CARD_CROP = (15, 47, 75, 107)


@dataclass(frozen=True)
class OcrModels:
    detector: Path
    recognizer: Path

    def options(self):
        return {
            "det_model_path": str(self.detector),
            "rec_model_path": str(self.recognizer),
        }


@dataclass(frozen=True)
class VisionTemplates:
    icons: dict[str, np.ndarray]
    cards: dict[tuple[str, int, int], list[dict]]


@dataclass(frozen=True)
class AppResources:
    items: tuple[CatalogItem, ...]
    templates: VisionTemplates
    models: OcrModels


def load_resources(assets: Path) -> AppResources:
    assets = assets.resolve()
    model_paths = tuple(assets / "models" / filename for filename in MODEL_FILES)
    for path in model_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise AssetError(f"缺少 OCR 模型或模型为空：{path}")
    items = load_catalog(assets / "catalog" / "items.csv")
    return AppResources(
        items,
        load_templates(assets / "templates", items),
        OcrModels(*model_paths),
    )


def load_templates(directory: Path, items: tuple[CatalogItem, ...]) -> VisionTemplates:
    path = directory / "features.npz"
    try:
        with np.load(path, allow_pickle=False) as archive:
            icon_names = archive["icon_names"].tolist()
            item_ids = archive["item_ids"].tolist()
            icon_rows = archive["icons"]
            card_rows = archive["vectors"]
        if (
            not isinstance(icon_names, list)
            or any(not isinstance(name, str) for name in icon_names)
            or not isinstance(item_ids, list)
            or any(type(idx) is not int for idx in item_ids)
            or len(set(icon_names)) != len(icon_names)
            or len(set(item_ids)) != len(item_ids)
            or icon_rows.shape != (len(icon_names), ICON_SIZE * ICON_SIZE)
            or card_rows.shape != (len(item_ids), ART_FEATURE_SIZE)
            or not np.isfinite(icon_rows).all()
            or not np.isfinite(card_rows).all()
        ):
            raise ValueError("模板键或特征形状不合法")
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        raise AssetError(f"无法读取模板 {path}：{error}") from error

    catalog_ids = {item.idx for item in items}
    unknown_ids = set(item_ids) - catalog_ids
    unknown_icons = set(icon_names) - set(CATEGORIES)
    if unknown_ids or unknown_icons:
        raise AssetError(
            f"{path} 有无法关联的模板键：{sorted(unknown_ids)} {sorted(unknown_icons)}"
        )

    icons = {
        name: row.astype(np.float32).reshape(ICON_SIZE, ICON_SIZE)
        for name, row in zip(icon_names, icon_rows, strict=True)
    }
    vectors = dict(zip(item_ids, card_rows.astype(np.float32), strict=True))
    _apply_png_overrides(
        directory / "icons", icons, {name: name for name in CATEGORIES}, _icon_png
    )
    _apply_png_overrides(
        directory / "cards",
        vectors,
        {f"{item.idx:03d}": item.idx for item in items},
        _card_png,
    )

    cards = defaultdict(list)
    for item in items:
        if item.idx in vectors:
            cards[item.rarity, item.width, item.height].append(
                {
                    "idx": item.idx,
                    "type": item.category,
                    "value": item.value,
                    "vec": vectors[item.idx],
                }
            )
    return VisionTemplates(icons, dict(cards))


def _apply_png_overrides(directory, templates, keys, extract):
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() != ".png":
            continue
        if path.stem not in keys:
            logger.warning("跳过没有对应编号或品类的 PNG：%s", path)
            continue
        try:
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError("文件内容不是 PNG")
                templates[keys[path.stem]] = extract(image.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            logger.warning("无法采用 PNG 模板 %s，保留已有向量：%s", path, error)


def _icon_png(image):
    if image.size != (ICON_SIZE, ICON_SIZE):
        raise ValueError(f"品类图标尺寸须为 {ICON_SIZE}×{ICON_SIZE}")
    mask = icon_mask(np.asarray(image))
    mask -= mask.mean()
    norm = float(np.linalg.norm(mask))
    if norm <= 0.001:
        raise ValueError("没有可匹配的图标轮廓")
    return mask / norm


def _card_png(image):
    if image.width < CARD_CROP[2] or image.height < CARD_CROP[3]:
        raise ValueError("卡片截图无法覆盖图鉴裁切区域")
    patch = image.crop(CARD_CROP).resize((ART_SZ, ART_SZ), Image.BILINEAR)
    vector = art_feature(np.asarray(patch, dtype=np.float32))
    if not np.any(vector):
        raise ValueError("卡面裁切区域没有可匹配的特征")
    return vector
