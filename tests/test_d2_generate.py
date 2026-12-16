"""Offline D2 generation contract; all prices and provider replies in this file are synthetic."""
import copy
from datetime import date,timedelta
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
from scripts import d2_generate as g

CODE = """import numpy as np
def revise_state(s):
    return np.asarray(s, dtype=np.float64)
def intrinsic_reward(s):
    return float(np.tanh(s[-1] / 200))
"""
RULES = json.dumps(dict(reward_rules=[{"rule":"penalize_concentration"},{"rule":"drawdown_penalty"}],
                        **{"lambda":0.5}))


def fixture(root):
    first=date(2019,1,1)
    dates=[(first+timedelta(days=i)).isoformat() for i in range(120)]
    obj={}
    for i,d in enumerate(dates):
        prices={}
        for j,s in enumerate(g.SYMS):
            c=100+j+(i%11)*0.08+i*0.13
            prices[s]=dict(close=c,adjusted_close=c,high=c+1,low=c-1,volume=1000+i,open=c+0.2)
        obj[d]={"price":prices}
    f=root/"data.pkl"
    f.write_bytes(pickle.dumps(obj))
    splits={k:[dates[a],dates[b]] for k,(a,b) in zip(("train_period","val_period","test_period"),
                                                         ((36,61),(62,88),(89,119)))}
    return dict(window="W1",fingerprint="synthetic-only",model=g.MODEL,source_period=[dates[0],dates[35]],
                data=str(f),splits=splits,cfg={"experiment":{"max_iterations":2,"sample_count":2},
                "data":{"pickle_file":str(f),"tickers":g.SYMS,"observation_splits":{
                    "tickers":g.SYMS,"start":dates[0],"end":dates[-1],"events":[],"volume_basis":"as_supplied"}},
                "llm":{"provider":"bailian","model":g.MODEL,"base_url":g.BASE,"temperature":0.7},
                "ppo":{"max_episodes":1,"hidden_dim":8,"epochs_per_update":1},
                "portfolio":{"transaction_cost":0.001},"pbir":{"enabled":True}})


def provider(req):
    is_code="Python code" in req["messages"][0]["content"]
    return dict(id="fake",model=g.MODEL,total_tokens=1,finish_reason="stop",
                content=CODE if is_code else RULES)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.spec=fixture(self.root)

    def test_physical_separation_and_branch(self):
        s=self.spec
        for mode in ("pbir","pure_gift"):
            cfg, receipt=g.source_cfg(s,mode,self.root)
            source=pickle.loads(Path(cfg["data"]["pickle_file"]).read_bytes())
            self.assertEqual(len(source),36)
            self.assertLess(max(source),s["splits"]["train_period"][0])
            self.assertNotEqual(str(s["data"]),cfg["data"]["pickle_file"])
            self.assertEqual(receipt["last"],max(source))
            self.assertEqual(cfg["pbir"]["enabled"],mode=="pbir")
            for k in s["splits"]:
                self.assertEqual(cfg["experiment"][k],s["source_period"])

    def test_code_and_rule_contract(self):
        self.assertEqual(g.ensure_code(CODE)["state_dim"],120)
        for src in ("import os\n"+CODE, CODE.replace("return float(","return print(")):
            with self.assertRaises(ValueError):
                g.ensure_code(src)
        for bad in ('{}','{"lambda":0.4,"reward_rules":[]}',RULES.replace("drawdown_penalty","unknown")):
            with self.assertRaises((ValueError,KeyError)):
                g.rules_from(bad)

    def test_rule_prompt_matches_runtime_for_both_sources(self):
        from reward_rules import REWARD_RULE_REGISTRY
        requests = []

        def capture(req):
            if "Python code" not in req["messages"][0]["content"]:
                requests.append(req["messages"][0]["content"])
            return provider(req)

        with patch("gift_controller.GIFTController._train_ppo",
                   return_value=dict(sharpe=1., total_return=2., max_drawdown=.5)):
            for source in ("pure_gift", "pbir"):
                g.generate(self.root, self.spec, "W1", source, 42, capture)
        self.assertEqual(len(requests), 4)
        self.assertEqual(len(set(requests)), 1)
        contract = json.loads(requests[0].splitlines()[-1])
        self.assertEqual(set(contract), set(REWARD_RULE_REGISTRY))
        for name, entry in REWARD_RULE_REGISTRY.items():
            self.assertEqual(set(contract[name]), set(entry["default_params"]))
            for key, default in entry["default_params"].items():
                param = contract[name][key]
                self.assertEqual(param["default"], default)
                self.assertEqual(param["range"], list(entry["param_ranges"][key]))
                self.assertEqual(param["type"], type(default).__name__)
        invalid = json.loads(RULES)
        invalid["reward_rules"][0] = {"rule":"reward_diversification", "params":{"min_assets":3}}
        with self.assertRaisesRegex(ValueError, "Unknown reward parameter"):
            g.rules_from(json.dumps(invalid))

    def test_resume_and_selection(self):
        calls=[]
        trained=[]
        def capture(req):
            calls.append(req)
            return provider(req)
        def fit(ctrl,code,rules):
            self.assertLess(max(pickle.loads(Path(ctrl.data_path).read_bytes())),self.spec["splits"]["train_period"][0])
            trained.append(1)
            if len(trained)==2: raise RuntimeError("synthetic interruption")
            return dict(sharpe=float(len(trained)), total_return=2., max_drawdown=0.5)
        with patch("gift_controller.GIFTController._train_ppo",fit):
            with self.assertRaises(RuntimeError):
                g.generate(self.root,self.spec,"W1","pure_gift",42,capture)
            out=g.generate(self.root,self.spec,"W1","pure_gift",42,capture)
            self.assertEqual(len(calls),6)
            self.assertEqual(len(trained),5)
            self.assertIn("direct intrinsic",calls[0]["messages"][0]["content"])
            doc=json.loads(out.read_bytes()); self.assertEqual(doc["source"]["train_sharpe"],5.)
            self.assertEqual(doc["source"]["round"],2)
            self.assertEqual(doc["source"]["slot"],2)
            self.assertEqual(out,g.generate(self.root,self.spec,"W1","pure_gift",42,
                                             lambda req:self.fail("Completed cell billed again")))
            with self.assertRaises(ValueError):
                g.verify_selected(self.root,dict(self.spec,fingerprint="another-study"),"W1","pure_gift",42)
            (out.parent/"code.py").write_text("changed")
            with self.assertRaises(ValueError):
                g.verify_selected(self.root,self.spec,"W1","pure_gift",42)

    def test_invalid_candidates_no_selection(self):
        bad=lambda req:dict(provider(req), content="not code" if "Python code" in req["messages"][0]["content"] else RULES)
        with patch("gift_controller.GIFTController._train_ppo",side_effect=AssertionError("No candidate should train")):
            with self.assertRaisesRegex(ValueError,"No usable"):
                g.generate(self.root,self.spec,"W1","pbir",42,bad)
        self.assertFalse((g.directory(self.root,"W1","pbir",42)/"selection.json").exists())

    def test_real_training_and_finite_feedback_with_fake_transport(self):
        import torch
        spec=copy.deepcopy(self.spec)
        spec["cfg"]["experiment"]={"max_iterations":1,"sample_count":1}
        # The feedback compares the first and second halves of training.
        # A one-episode fixture cannot produce both means. Keep one candidate
        # and one round, with the minimum two episodes for this diagnostic.
        spec["cfg"]["ppo"]["max_episodes"]=2
        old=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with patch("torch.cuda.is_available",return_value=False):
                path=g.generate(self.root,spec,"W1","pbir",42,provider)
                self.assertEqual(json.loads(path.read_bytes())["source"]["method"],"pbir")
                records=list(self.root.rglob("round_01/train_1.json"))
                self.assertEqual(len(records),1)
                stats=json.loads(records[0].read_bytes())["data"]
                self.assertIn("first half avg=", stats["training_diagnostics"])
                self.assertIn("second half avg=", stats["training_diagnostics"])
                self.assertNotRegex(stats["training_diagnostics"].lower(),r"\b(?:nan|inf)\b")
                json.dumps(stats,allow_nan=False)
        finally:
            torch.set_num_threads(old)

    def test_provider_scope_and_unsafe_receipt(self):
        import os
        from unittest.mock import MagicMock
        with patch.dict(os.environ,{"DASHSCOPE_API_KEY":"unit-test-fixture"}),patch("subprocess.Popen",return_value=MagicMock()) as worker:
            with g.Provider():
                self.assertNotIn("DASHSCOPE_API_KEY",os.environ)
                self.assertEqual(worker.call_args.kwargs["env"]["DASHSCOPE_API_KEY"],"unit-test-fixture")
        bad=lambda req:dict(provider(req),content="Bearer "+"abcdefghij"*3)
        with self.assertRaisesRegex(ValueError,"receipt validation"):
            g.request(self.root,"ctx",bad,self.spec,42,1,1,"prompt","system")
        self.assertFalse((self.root/"response_1.json").exists())


if __name__=="__main__":
    unittest.main()
