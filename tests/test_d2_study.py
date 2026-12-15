import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import yaml

from scripts.d2_intervals import calculate, CONTRASTS
from scripts.d2_study import ROOT, PLAN, prepared


class StudyTests(unittest.TestCase):
    def test_development_selection_matches_archive(self):
        plan=json.loads(PLAN.read_bytes())
        archive=ROOT/"results/stage_a_tuning/portfolio_5stocks/W1/seed_42/selection/selected_ppo.yaml"
        if not (ROOT/"results/stage_a_tuning").exists():
            self.skipTest("Requires the archived Stage A selection")
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),plan["selection_file_sha256"])
        self.assertEqual(yaml.safe_load(archive.read_bytes())["ppo"],plan["selected_ppo"])

    def test_calendar_membership_and_stable_fingerprint(self):
        if not (ROOT/json.loads(PLAN.read_bytes())["input_dir"]).exists():
            self.skipTest("Requires the private D2 input directory")
        windows=[prepared("W"+str(i)) for i in range(1,7)]
        days=[d for w in windows for d in w["scored_dates"]]
        self.assertEqual(len(set(days)),len(days))
        self.assertEqual(len(days),629)
        self.assertEqual(windows[0]["fingerprint"],prepared("W1")["fingerprint"])
        self.assertEqual(len({w["fingerprint"] for w in windows}),6)
        self.assertEqual(windows[0]["model"],"qwen-plus-2025-12-01")
        self.assertEqual(windows[0]["scored_dates"][0],"2021-02-01")

    def test_dates_bootstrapped_in_sync_and_windows_kept_separate(self):
        rng=np.random.default_rng(3)
        data=[]
        for days in (37,45):
            series=rng.normal(0,.01,(3,days))
            data.append({k:np.stack([series,series],axis=1) for k in CONTRASTS})
        means,ci=calculate(data,5,77,42)
        np.testing.assert_array_equal(ci,0)
        np.testing.assert_array_equal(means,0)
        for row in data:
            row["end_to_end"][:,0,:]+=.005
        means,ci=calculate(data,5,77,42)
        self.assertGreater(ci[0,0],0)
        np.testing.assert_array_equal(ci[1:],0)
        self.assertEqual(len(means),3)


if __name__=="__main__": unittest.main()
