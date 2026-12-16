"""Schedule two or three frozen D2 windows on one T4 with at most two workers.

Only the Colab scheduler changes. group(), data, inference requests, training,
checkpoint(), Session and the single-window audit all come from the locked study.
A notebook cell handles at most one unit per window. Only the notebook's main
thread emits a receipt. Pairing never makes one window a dependency of the other.
"""
import argparse
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from build_d2_colab import (SECRET, SETUP, WINDOWS, checkpoint, collect,
                            parse_label, sha, stash)
from build_revision_colab import literal, make_cell, prior_bundle
from d2_window_queue import BUNDLE_ID, check_sources, scope, validate


def windows_ok(windows):
    if (not isinstance(windows, (list, tuple)) or len(windows) not in (2,3)
            or len(set(windows)) != len(windows)):
        raise ValueError("Supply two or three distinct windows")
    if not set(windows) <= set(WINDOWS[1:]):
        raise ValueError("W1 is already finalized separately")
    return tuple(windows)


def partition(blobs, windows):
    """Reject foreign or out-of-order receipts before extracting either side."""
    windows = windows_ok(windows)
    bins = {w: [] for w in windows}
    for b in blobs:
        meta, _ = checkpoint(b, BUNDLE_ID)
        w = parse_label(meta["label"])[0]
        if w not in bins:
            raise ValueError("Unscheduled window")
        bins[w].append(b)
    for w, items in bins.items():
        done, _ = validate(items, w)
        pending = scope(w)[len(done):]
        for b in items:
            meta, _ = checkpoint(b, BUNDLE_ID)
            if meta["label"] not in done and meta["label"] not in pending[:1]:
                raise ValueError("Partial receipt beyond next scheduled unit")
    return bins


def batches(windows, done):
    queues = [[u for u in scope(w) if u not in done] for w in windows_ok(windows)]
    if len(queues)==3 or len(queues[0])!=len(queues[1]):
        return align(queues)
    # Retain the original fresh two-window notebooks byte for byte.
    return [tuple(q[i] for q in queues if i < len(q)) for i in range(max(map(len, queues)))]


def align(queues):
    """Minimize projected elapsed time for synchronous launches of at most two tasks.

    After an interruption, blindly zipping two suffixes can pair every long
    generation with a short evaluation. Use approximate W2 durations in seconds
    solely for scheduling. Never inspect a score, change a trial or reorder a
    window. Ties favour finishing the earlier window and keeping workers busy.
    """
    from functools import lru_cache
    from itertools import combinations

    if len(queues) not in (2,3):
        raise ValueError("Expected two or three task queues")
    costs = {"source":2320, "arms":142, "baseline":19, "traditional":12}
    durations = [[costs[parse_label(u)[2].split("_")[0]] for u in q] for q in queues]
    end = tuple(map(len, queues))
    choices = {}

    @lru_cache(None)
    def solve(pos):
        if pos == end:
            return (0,)*(len(end)+2)
        active = [i for i,n in enumerate(pos) if n<end[i]]
        best = None
        for width in (2,1):
            for pair in combinations(active,width):
                new = tuple(n+int(i in pair) for i,n in enumerate(pos))
                dt = max(durations[i][pos[i]] for i in pair)
                future = solve(new)
                metric = (dt+future[0], *(future[i+1]+(dt if i in active else 0)
                                          for i in range(len(end))), 1+future[-1])
                if best is None or metric<best:
                    best = metric
                    choices[pos] = (new,tuple(queues[i][pos[i]] for i in pair))
        return best

    pos = (0,)*len(end)
    solve(pos)
    order = []
    while pos!=end:
        pos, batch = choices[pos]
        order.append(batch)
    return order


def resources():
    """Colab Linux. Respect the smaller of the physical and cgroup RAM limits."""
    import torch
    try:
        ram = next(int(l.split()[1]) * 1024 for l in Path("/proc/meminfo").read_text().splitlines()
                   if l.startswith("MemAvailable:"))
        for base, limit, current in (("/sys/fs/cgroup", "memory.max", "memory.current"),
                                     ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
            if (Path(base) / limit).is_file():
                cap = (Path(base) / limit).read_text().strip()
                if cap.isdigit():
                    used = int((Path(base) / current).read_text())
                    ram = min(ram, int(cap) - used)
        gpu = torch.cuda.mem_get_info(0)[0]
        return round(ram / 2**30, 2), round(gpu / 2**30, 2)
    except (OSError, ValueError, RuntimeError, StopIteration, AttributeError):
        return None, None


def prepare_pair(s, order, expected_runtime, restored, restore_hashes, probe):
    import os
    import subprocess
    import time
    from datetime import datetime, timezone
    from build_d2_colab import batch_prefix, group, parse_label, sha

    if s.runtime != expected_runtime or set(restored) != s.done:
        raise RuntimeError("Runtime or restored checkpoints differ")
    waiting = list(order)
    all_pending = [k for pair in waiting for k in pair]
    schedule = set(restored) | set(all_pending)
    if len(schedule) != len(restored) + len(all_pending):
        raise RuntimeError("Duplicate work")
    sources = {u for u in all_pending if "__source_" in u}
    for pair in waiting:
        if len(pair) not in (1, 2) or len({parse_label(k)[0] for k in pair}) != len(pair):
            raise RuntimeError("Only one worker per window")
        for k in pair:
            # Never overwrite live or unarchived work on a reused T4.
            for name, data in s.gather(k).items():
                if restore_hashes.get(name) != sha(data):
                    raise RuntimeError("Unarchived data found. Export it first: " + k)
    credential = None
    if sources:
        from google.colab import userdata
        credential = userdata.get("DASHSCOPE_API_KEY")
        if not credential:
            raise RuntimeError("Enable the existing Colab Secret for this notebook")

    def now():
        return datetime.now(timezone.utc).isoformat()

    def start(label):
        cmd, _ = group(label)
        window, fseed, unit = parse_label(label)
        src = unit.startswith("source_")
        if unit.startswith("arms_"):
            need = batch_prefix(window, fseed) + "source_" + cmd[cmd.index("--source") + 1]
            if need not in s.done:
                raise RuntimeError("Missing selected function")
        env = {k:v for k, v in os.environ.items() if k not in
               ("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "QWEN_API_KEY")}
        env.update(GIFT_TORCH_DEVICE="cuda", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
                   PYTHONPATH=str(s.project) + os.pathsep + str(s.project / "scripts"))
        if src:
            if not credential:
                raise RuntimeError("No source credential")
            env["DASHSCOPE_API_KEY"] = credential
        print("QUEUE_BEGIN", label, now(), flush=True)
        try:
            proc = subprocess.Popen([sys.executable, *cmd, "--root" if src else "--results-root", str(s.root)],
                                    cwd=s.project, env=env, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        finally:
            env.pop("DASHSCOPE_API_KEY", None)
        print("D2_START", label, flush=True)
        return proc

    def execute(labels):
        active = {}
        errors = []
        seen = set(restore_hashes)
        def publish_new(label):
            if label in sources:
                new = {k:v for k, v in s.gather(label).items() if k not in seen}
                if new:
                    s.publish(label, False, new)
                    seen.update(new)
        try:
            for label in labels:
                active[label] = start(label)
            last = time.monotonic()
            while active:
                due = time.monotonic() - last >= 18
                for label, proc in list(active.items()):
                    status = proc.poll()
                    if status is None:
                        if due:
                            publish_new(label)
                        continue
                    del active[label]
                    if status:
                        publish_new(label)
                        print("D2_FAILED", label, status, now(), flush=True)
                        errors.append(label)
                        continue
                    files = s.gather(label)
                    if not files:
                        errors.append(label)
                        continue
                    # The original Session validates the complete receipt before export.
                    s.publish(label, True, files)
                    s.done.add(label)
                    print("QUEUE_DONE", label, now(), len(s.done), "/", len(schedule), flush=True)
                if due:
                    last = time.monotonic()
                if active:
                    time.sleep(1)
        finally:
            for proc in active.values():
                if proc.poll() is None:
                    proc.terminate()
            for label, proc in active.items():
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                publish_new(label)
        if errors:
            raise RuntimeError("Worker failed, resume from saved receipts: " + ", ".join(errors))

    stopped = False
    def dispatch(pair):
        nonlocal stopped, credential
        try:
            if (stopped or not waiting or pair != waiting[0] or set(pair) & s.done
                    or s.runtime != expected_runtime):
                raise RuntimeError("Stopped, duplicate, or out of order")
            host, gpu = probe()
            concurrent = len(pair) == 2 and host is not None and gpu is not None and host >= 6 and gpu >= 5
            print("PAIR_START", *pair, "workers", 2 if concurrent else 1,
                  "free_GiB_RAM_GPU", host, gpu, now(), flush=True)
            t0 = time.monotonic()
            if concurrent:
                execute(pair)
            else:
                for key in pair:
                    execute((key,))
            if not set(pair) <= s.done:
                raise RuntimeError("Incomplete pair")
            waiting.pop(0)
            if sources <= s.done:
                credential = None
            print("PAIR_DONE", *pair, "elapsed_s", round(time.monotonic()-t0, 2), now(), flush=True)
        except BaseException:
            stopped = True
            credential = None
            raise
    print("QUEUE_READY", len(all_pending), "pending", len(sources), "sources", flush=True)
    return dispatch


def driver():
    return ("\n" + inspect.getsource(resources) + "\n" + inspect.getsource(prepare_pair)
            + "\nrun_pair = prepare_pair(session, order, expected_runtime, restored_units, restore_hashes, resources)\n")


def build(windows, target, paths=()):
    windows = windows_ok(windows)
    source = check_sources(windows[0])
    if any(check_sources(w) != source for w in windows[1:]):
        raise ValueError("Different frozen packages")
    blobs = collect(paths, BUNDLE_ID)
    bins = partition(blobs, windows)
    done, hashes = set(), {}
    for w in windows:
        units, runtime = validate(bins[w], w)
        done.update(units)
    # Complete receipts already include all preceding response files.
    keep = []
    for b in blobs:
        meta, files = checkpoint(b, BUNDLE_ID)
        if meta["complete"] or meta["label"] not in done:
            keep.append(b)
            for n, data in files.items():
                if hashes.setdefault(n, sha(data)) != sha(data):
                    raise ValueError("Conflicting restore")
    for b in blobs:
        _, fs = checkpoint(b, BUNDLE_ID)
        if any(hashes.get(n) != sha(data) for n, data in fs.items()):
            raise ValueError("Receipt compaction lost evidence")
    order = batches(windows, done)
    if not order:
        raise ValueError("Both windows complete")
    pending = [label for pair in order for label in pair]
    total = 4 * sum("__arms_" in u for u in pending)
    generators = sum("__source_" in u for u in pending)
    tag = "_".join(windows).lower()
    setup = ("#@title 校验 T4 环境、原始程序和回执，授权本次生成进程\n"
             f"BUNDLE_SHA = {BUNDLE_ID!r}\nBUNDLE = " + literal(source) + "\nRESTORE = [\n"
             + "".join(f"({sha(b)!r}, " + literal(b) + "),\n" for b in keep)
             + "]\n" + SETUP + f"\npaired_windows = {windows!r}\norder = {order!r}\n"
             + f"expected_runtime = {runtime!r}\nrestored_units = {sorted(done)!r}\n"
             + f"restore_hashes = {hashes!r}\n" + driver())
    info = (f"# D2 · {' + '.join(windows)} · Tesla T4\n已恢复 {len(done)} 个单元，待完成 {len(pending)} 个。"
            f"其中有 {generators} 份函数和 {total} 条四臂策略。各窗使用原始程序和独立结果目录。"
            "同一 T4 最多并行两个进程。内存不足时改为在原卡上依次执行。请保留输出，"
            "中断后按最新回执构建续跑本，避免重复计算。")
    cells = [make_cell("markdown", tag+"_scope", info), make_cell("code", tag+"_setup", setup)]
    for i, pair in enumerate(order):
        cells.append(make_cell("code", f"{tag}_pair_{i+1:02d}",
                               "#@title " + " / ".join(pair) + f"\nrun_pair({pair!r})\n"))
    complete = sorted(set(pending) | done)
    status_title = "核对两窗回执" if len(windows)==2 else "核对三窗回执"
    cells.append(make_cell("code", tag+"_status", f"#@title {status_title}\n"
                           f"if session.done != set({complete!r}):\n    raise RuntimeError('Incomplete queue')\n"
                           'del run_pair\nprint("QUEUE_VERIFIED", sorted(session.done))\n'))
    for cell in cells:
        cell["metadata"]["id"] = cell["id"]
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={"accelerator":"GPU",
              "colab":{"gpuType":"T4","name":target.name,"provenance":[]},
              "kernelspec":{"name":"python3","display_name":"Python 3"}})
    raw = json.dumps(nb, indent=1, ensure_ascii=False).encode()
    if SECRET.search(raw):
        raise ValueError("Credential-like content")
    stash(target, raw)
    if prior_bundle(target) != source or collect([target], BUNDLE_ID) != keep:
        raise ValueError("Round-trip failed")
    print("Built", windows, sha(raw), "restored", len(done), "remaining", len(pending),
          "functions", generators, "four-arm paths", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", nargs="+", choices=WINDOWS[1:], required=True)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--resume", type=Path, nargs="+", default=[])
    a = p.parse_args()
    build(a.windows, a.template, a.resume)
