from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from auction_advisor.catalog import AssetError
from auction_advisor.resources import MODEL_FILES, load_resources
from auction_advisor.valuation import ValuationEngine
from auction_advisor.vision import VisionAnalyzer
from auction_advisor.vision_features import ART_FEATURE_SIZE, ICON_SIZE


class ResourceTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.assets = Path(temp) / "assets"
        self.catalog = self.assets / "catalog" / "items.csv"
        self.catalog.parent.mkdir(parents=True)
        self.cards = self.assets / "templates" / "cards"
        self.cards.mkdir(parents=True)
        self.models = self.assets / "models"
        self.models.mkdir()
        for name in MODEL_FILES:
            (self.models / name).write_bytes(b"model path fixture")
        self.write_catalog(1000)
        self.write_features([0, 1])

    def write_catalog(self, price, second_id=1):
        self.catalog.write_text(
            f"idx,rarity,type,value,w,h\n0,Z,工业物资,{price},1,1\n"
            f"{second_id},B,战术装备,500,2,1\n",
            encoding="utf-8-sig",
        )

    def write_features(self, ids):
        np.savez_compressed(
            self.cards.parent / "features.npz",
            icon_names=np.array([], dtype=str),
            item_ids=np.array(ids),
            icons=np.empty((0, ICON_SIZE * ICON_SIZE), dtype=np.float16),
            vectors=np.zeros((len(ids), ART_FEATURE_SIZE), dtype=np.float16),
        )

    def test_png_override_and_catalog_price_agree_in_matcher_and_valuation(self):
        self.write_catalog(1550)
        pixels = np.random.default_rng(0).integers(0, 255, (60, 60, 3), dtype=np.uint8)
        patch = Image.fromarray(pixels)
        card = Image.new("RGB", (90, 110))
        card.paste(patch, (15, 47))
        card.save(self.cards / "000.png")
        (self.cards / "001.png").write_bytes(b"invalid PNG")

        with self.assertLogs("auction_advisor.resources", level="WARNING") as messages:
            loaded = load_resources(self.assets)
        self.assertIn("001.png", messages.output[0])
        retained = loaded.templates.cards["B", 2, 1][0]
        self.assertFalse(retained["vec"].any())

        frame = Image.new("RGB", (1280, 720))
        frame.paste(patch, (100, 100))
        matched = VisionAnalyzer(loaded.templates)._match_full_artwork(
            frame, np.asarray(frame), "Z", 1, 1, 100, 100, 160, 160
        )
        self.assertEqual(matched["idx"], 0)
        engine = ValuationEngine(loaded.items, lambda: ())
        self.assertEqual(matched["value"], 1550)
        self.assertEqual(matched["value"], engine.all_items[0]["value"])

    def test_invalid_required_assets_are_reported(self):
        model = self.models / MODEL_FILES[0]
        model.unlink()
        with self.assertRaises(AssetError) as error:
            load_resources(self.assets)
        self.assertIn(str(model), str(error.exception))
        model.write_bytes(b"model path fixture")

        self.write_catalog(1000, second_id=0)
        with self.assertRaises(AssetError) as error:
            load_resources(self.assets)
        self.assertIn("编号 0 重复", str(error.exception))
        self.write_catalog(1000)

        self.write_features([0, 99])
        with self.assertRaises(AssetError) as error:
            load_resources(self.assets)
        self.assertIn("features.npz", str(error.exception))
        self.assertIn("99", str(error.exception))
