"""Historical price preparation tests. Requires no network."""
import csv
from pathlib import Path
import pickle
import tempfile
import unittest

from scripts import prepare_historical_disjoint_data as hist


class Bars(unittest.TestCase):
    def setUp(self):
        self.good = dict(open=100, high=102, low=99, close=101, adjusted_close=80, volume=234)

    def test_check_price_fields(self):
        self.assertEqual(hist.bar(self.good, "2020-02-03", "EX")["adjusted_close"], 80)
        for k, v in (("volume", 0), ("open", 98), ("close", 110), ("adjusted_close", float("nan")),
                     ("volume", 2.1), ("low", -1), ("high", float("inf"))):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                hist.bar({**self.good, k: v}, "2020-02-03", "EX")

    def test_reject_calendar_and_adjustment_disagreement(self):
        a = {"2020-02-03": self.good}
        with self.assertRaisesRegex(ValueError, "Calendar mismatch"):
            hist.compare(a, {}, "EX")
        with self.assertRaisesRegex(ValueError, "adjusted_close"):
            hist.compare(a, {"2020-02-03": {**self.good, "adjusted_close": 80.001}}, "EX")

    def test_raw_csv_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"sample.csv"
            with p.open("w", newline="") as h:
                w = csv.DictWriter(h, fieldnames=["date","symbol",*hist.FIELDS])
                w.writeheader()
                w.writerow(dict(date="2020-02-03",symbol="EX",**self.good))
            self.assertEqual(hist.read_source(p, ["EX"]), {"EX":{"2020-02-03":self.good}})
            with p.open("a", newline="") as h:
                h.write(p.read_text().splitlines()[1]+"\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                hist.read_source(p, ["EX"])

    def test_no_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"archive.pkl"
            p.write_bytes(pickle.dumps({"2020-02-03":{"price":{"ALT":self.good}}}))
            self.assertEqual(hist.read_source(p, ["EX"]), {"EX":{}})
            with self.assertRaisesRegex(ValueError, "Calendar mismatch"):
                hist.check_grid(hist.read_source(p, ["EX"])["EX"], {"2020-02-03"}, "EX")

    def test_publish_idempotent_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            hist.publish(dst, {"a.csv":b"abc"})
            hist.publish(dst, {"a.csv":b"abc"})
            with self.assertRaises(ValueError):
                hist.publish(dst, {"extra":b"unpublished", "a.csv":b"def"})
            self.assertEqual((dst/"a.csv").read_bytes(), b"abc")
            self.assertFalse((dst/"extra").exists())

    @unittest.skipUnless((hist.ROOT/"data/revision/historical_disjoint_v1/provenance.json").is_file(),
                         "Private local data package absent")
    def test_checked_private_release(self):
        observed = hist.verify_release(hist.ROOT/"data/revision/historical_disjoint_v1",
                       hist.ROOT/"configs/revision/historical_disjoint_panel_v1.json",
                       hist.ROOT/"data/portfolio_5stocks.pkl", hist.ROOT/"data/portfolio_5stocks2.pkl", hist.ROOT)
        self.assertEqual(observed, {"dates":1258, "symbol_dates":6290,
                                    "separate_scored_dates":629, "csv_pickle_fields_compared":37740})


if __name__ == "__main__":
    unittest.main()
