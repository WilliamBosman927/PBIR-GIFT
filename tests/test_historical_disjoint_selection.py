import copy
import hashlib
import json
import unittest

from scripts.select_historical_disjoint_panel import PLAN, OUT, select


class HistoricalDisjointSelection(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_bytes())

    def test_matches_materialized_receipt_and_keeps_slots(self):
        receipt = json.loads(OUT.read_bytes())
        digest = receipt.pop("selection_plan_sha256")
        self.assertEqual(digest, hashlib.sha256(PLAN.read_bytes()).hexdigest())
        self.assertEqual(select(self.plan), receipt)
        self.assertEqual(receipt["new_d2"], ["CSCO", "NKE", "UNH", "XOM", "CAT"])
        self.assertEqual(receipt["new_d2"][3:], self.plan["old_d2"][3:])
        self.assertEqual(len(set(receipt["new_d2"] + receipt["d1"])), 10)

    def test_hash_ranking_does_not_depend_on_input_order(self):
        changed = copy.deepcopy(self.plan)
        changed["djia"].reverse()
        for candidates in changed["djia_by_target_sector"].values():
            candidates.reverse()
        self.assertEqual(select(changed), select(self.plan))

    def test_fails_when_a_sector_has_no_eligible_member(self):
        self.plan["djia_by_target_sector"]["XLK"] = ["MSFT"]
        with self.assertRaises(ValueError):
            select(self.plan)

    def test_rejects_new_unhistorical_candidate(self):
        self.plan["djia_by_target_sector"]["XLK"].append("CRM")
        with self.assertRaises(ValueError):
            select(self.plan)
