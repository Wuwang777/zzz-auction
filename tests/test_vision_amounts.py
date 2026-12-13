import unittest

from auction_advisor.vision.parse import _first_int


class AmountParsingTests(unittest.TestCase):
    def test_reference_ranges_from_bid_and_purchase_screens(self):
        for text, expected in (
            ("119.600~3.248,250", (119600, 3248250)),
            ("147.000~3.453.250", (147000, 3453250)),
            ("119,600~3.248,250", (119600, 3248250)),
            ("147,000~3,453.250", (147000, 3453250)),
        ):
            with self.subTest(text=text):
                self.assertEqual(tuple(map(_first_int, text.split("~"))), expected)

    def test_amount_labels_signs_and_plain_digits(self):
        for text, expected in (
            ("我的出价：250，000", 250000),
            ("本局投入 10．400", 10400),
            ("-1.234,500", -1234500),
            ("+ 1,000,000", 1000000),
            ("2P 竞价 2800", 2800),
            ("0", 0),
        ):
            with self.subTest(text=text):
                self.assertEqual(_first_int(text), expected)

    def test_bad_groups_do_not_return_partial_amounts(self):
        for text in ("1.5", "12,34", "12.34.567", "1,234.56", "1..234", "1234,567", "无"):
            with self.subTest(text=text):
                self.assertIsNone(_first_int(text))
