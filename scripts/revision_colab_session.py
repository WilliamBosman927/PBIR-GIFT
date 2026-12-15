"""Notebook-side interface. Training runs use a fresh Python process."""

import base64
from collections import deque
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from revision_checkpoints import arm_dirs, digest, export_name, merge, pack, verify


class Session:
    def __init__(self, project, bundle_sha, recovered):
        self.project = project
        self.bundle_sha = bundle_sha
        self.root = project.parent / "results"
        self.plan = json.loads((project / "revision_plan.json").read_bytes())
        self.env = dict(os.environ, GIFT_TORCH_DEVICE="cuda", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                        MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        ref = json.loads((project / "reference_packages.json").read_bytes())
        device = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0))"],
                                         text=True).strip()
        if "T4" not in device:
            raise RuntimeError(f"This notebook requests a T4 GPU. Current device: {device}")
        missing = []
        for name, wanted in ref.items():
            try:
                version(name)
            except PackageNotFoundError:
                missing.append(f"{name}=={wanted}")
        if missing:
            subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
        self.runtime = dict(python=platform.python_version(), device=device, packages={n: version(n) for n in ref})
        self.root.mkdir(parents=True, exist_ok=True)
        merge({"runtime.json": json.dumps(self.runtime, sort_keys=True).encode()}, self.root)
        for payload in recovered:
            meta, files = verify(payload, self.plan, bundle_sha)
            if meta["runtime"] != self.runtime:
                raise ValueError("Recovered runs require their original T4 Python and package versions")
            merge(files, self.root)
        print(json.dumps({"runtime": self.runtime, "bundle_sha256": bundle_sha,
                          "recovered_archives": len(recovered)}, indent=2), flush=True)

    def cli(self, args):
        recent = deque(maxlen=35)
        with subprocess.Popen([sys.executable, "-u", *args], cwd=self.project, env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                              errors="replace") as proc:
            try:
                for line in proc.stdout:
                    recent.append(line)
                    if line.startswith(("Completed ", "Reused ", "Verified ", "[")):
                        print(line.rstrip(), flush=True)
            except KeyboardInterrupt:
                proc.terminate()
                raise
            if proc.wait():
                raise RuntimeError("".join(recent))

    def run(self, study, index):
        from IPython.display import HTML, display
        print(f"PBIR_START {study} {index} {datetime.now(timezone.utc).isoformat()}", flush=True)
        opts = [] if index == "report" else ["--batch", str(index)]
        self.cli(["run_revision_experiments.py", study, "report" if index == "report" else "run",
                  "--results-root", str(self.root / study), *opts])
        if index != "report":
            _, dirs = arm_dirs(self.plan, study, index)
            self.cli(["-c", "import sys; from pathlib import Path; from analyze_reward_mechanism import read_arm; "
                      "[read_arm(Path(p)) for p in sys.argv[1:]]", *[str(self.root / d) for d in dirs]])
        meta = dict(schema=1, study=study, batch=index, bundle_sha256=self.bundle_sha, runtime=self.runtime)
        data = pack(self.root, self.plan, meta)
        name = export_name(study, index)
        merge({name: data}, self.root.parent / "exports")
        receipt = dict(name=name, sha256=digest(data), size=len(data), chunk=f"{study}_{index}",
                       runs=0 if index == "report" else 4)
        print("PBIR_CHECKPOINT_V1 " + json.dumps(receipt), flush=True)
        display(HTML(f'<a download="{name}" href="data:application/zip;base64,{base64.b64encode(data).decode()}">'
                     f'Download {name}</a>'))
