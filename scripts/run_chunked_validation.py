"""Run the frozen predictor on its original contiguous batches with resumable outputs.

Run only one validation arm at a time. The normal predictor and grader run from
the specified pinned checkout. Temporary inputs and outputs live under --out.
"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def gpu_readings():
    query = "index,uuid,memory.free,memory.used,utilization.gpu"
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True
    )
    return {
        uid: (idx, int(free), int(used), int(util))
        for idx, uid, free, used, util in csv.reader(io.StringIO(output), skipinitialspace=True)
    }


@contextmanager
def select_card(min_free_gib=56, max_free_gib=None, *, idle_only=False):
    while True:
        readings = []
        for i in range(4):
            if i:
                time.sleep(4)
            readings.append(gpu_readings())
        candidates = []
        for uid, (idx, _, _, _) in readings[-1].items():
            if any(uid not in r for r in readings):
                continue
            values = [r[uid] for r in readings]
            if max_free_gib is not None and max(v[1] for v in values) >= max_free_gib * 1024:
                continue
            utils = [v[3] for v in values]
            idle = all(v[2] < 1000 and v[3] <= 5 for v in values)
            if idle_only and not idle:
                continue
            if min(v[1] for v in values) >= min_free_gib * 1024 and median(utils) <= 35 and max(utils) <= 75:
                candidates.append((not idle, median(utils), idx, uid))
        for shared, _, idx, uid in sorted(candidates):
            claim = Path.home() / "cache" / f"card_{idx}.claim"
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            try:
                yield uid, shared
            finally:
                claim.rmdir()
            return
        time.sleep(20)


def verified_predictions(path, ids):
    with path.open() as f:
        rows = list(map(json.loads, f))
    if [r["id"] for r in rows] != ids or any(not r["text"].strip() for r in rows):
        raise ValueError(f"Prediction coverage or order differs in {path}")
    return rows


def cap_and_run(script):
    import runpy

    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    free, total = torch.cuda.mem_get_info(0)
    cap = min(int(os.environ["GARMENT_CAP_GIB"]) * 1024**3, free - 20 * 1024**3)
    if cap <= 0:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    print(f"CUDA allocator cap {cap / 1024**3:.2f} GiB, initially free {free / 1024**3:.2f} GiB", flush=True)
    sys.argv = [script, *sys.argv[3:]]
    try:
        runpy.run_path(script, run_name="__main__")
    except torch.OutOfMemoryError as exc:
        print(str(exc), flush=True)
        raise SystemExit(75) from exc
    print("Peak CUDA reserved GiB", torch.cuda.max_memory_reserved(0) / 1024**3, flush=True)


def run(args):
    repo = args.repo.resolve()
    out = args.out.resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != args.expected_rev:
        raise ValueError(f"Unexpected predictor revision {revision}")
    with args.records.open() as f:
        records = list(islice(f, args.limit))
    ids = [json.loads(line)["id"] for line in records]
    if len(ids) != args.limit or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or duplicated frozen inputs")
    manifest = {
        "revision": revision,
        "records": str(args.records.resolve()),
        "records_sha256": digest(args.records),
        "adapter": str(args.adapter.resolve()),
        "adapter_sha256": digest(args.adapter / "adapter_model.safetensors"),
        "adapter_config_sha256": digest(args.adapter / "adapter_config.json"),
        "ids": ids,
        "batch_size": args.batch_size,
        "config_sha256": digest(repo / args.config),
    }
    if manifest["records_sha256"] != args.records_sha256:
        raise ValueError("Frozen input digest differs")
    manifest_path = out / "batch_protocol.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Cannot resume under different inputs, adapter or config")
    else:
        if (out / "raw.jsonl").exists() or (out / "batches").exists():
            raise ValueError("Existing outputs lack matching batch protocol")
        with manifest_path.open("x") as f:
            json.dump(manifest, f)
    batches = out / "batches"
    batches.mkdir(exist_ok=True)
    predictions = []
    elapsed = 0.0
    for start in range(0, len(records), args.batch_size):
        lines = records[start : start + args.batch_size]
        batch_ids = ids[start : start + len(lines)]
        dest = batches / f"{start:04d}"
        if not dest.exists():
            with TemporaryDirectory(prefix=".batch-", dir=out) as td:
                stage = Path(td)
                shard = stage / "input.jsonl"
                shard.write_text("".join(lines))
                # At first admission, 28 GiB remain after the 20 GiB reserve.
                for attempt, (cap, min_free) in enumerate(((48, 48), (56, 60), (60, 64))):
                    output = stage / f"outputs-{attempt}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--capped",
                        str(repo / "scripts/predict_sft.py"),
                        "--config",
                        args.config,
                        "--records",
                        str(shard),
                        "--adapter",
                        str(args.adapter),
                        "--out",
                        str(output),
                        "--limit",
                        str(len(lines)),
                        "--batch-size",
                        str(args.batch_size),
                    ]
                    with select_card(min_free) as (uid, shared):
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, GARMENT_CAP_GIB=str(cap))
                        then = time.monotonic()
                        print(
                            f"Starting rows {start + 1}..{start + len(lines)} on {uid}, shared={shared}, attempt={attempt + 1}",
                            flush=True,
                        )
                        proc = subprocess.run(cmd, cwd=repo, env=env, check=False)
                        spent = time.monotonic() - then
                    if proc.returncode == 0:
                        verified_predictions(output / "raw.jsonl", batch_ids)
                        output.rename(dest)
                        break
                    if proc.returncode != 75 or attempt == 2:
                        proc.check_returncode()
                    if shared:
                        time.sleep(spent)
            if shared and start + len(lines) < len(records):
                time.sleep(spent)
        predictions.extend(verified_predictions(dest / "raw.jsonl", batch_ids))
        elapsed += json.loads((dest / "summary.json").read_text())["seconds"]
        for folder in ("pred", "gt"):
            target = out / folder
            target.mkdir(exist_ok=True)
            for file in (dest / folder).glob("*.json"):
                link = target / file.name
                if link.exists():
                    if not link.samefile(file):
                        raise ValueError(f"Conflicting output {link}")
                else:
                    os.link(file, link)
    sys.path.insert(0, str(repo))
    from sewable.gen.data import target_type_set
    from sewable.gen.train import evaluate_generations, load_config

    cfg = load_config(str(repo / args.config))
    scores = evaluate_generations(
        list(map(json.loads, records)),
        [r["text"] for r in predictions],
        types=target_type_set(cfg.get("data_build") or {}),
    )
    with TemporaryDirectory(dir=out) as td:
        part = Path(td) / "raw.jsonl"
        with part.open("w") as f:
            for row in predictions:
                print(json.dumps(row), file=f)
        part.replace(out / "raw.jsonl")
        summary = {
            "n": len(ids),
            "seconds": elapsed,
            "adapter": str(args.adapter),
            "records": str(args.records),
            "config": args.config,
            "eval": scores,
        }
        part = Path(td) / "summary.json"
        part.write_text(json.dumps(summary, indent=1, default=str))
        part.replace(out / "summary.json")


def main():
    if sys.argv[1:2] == ["--capped"]:
        cap_and_run(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "records", "adapter", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("config", "expected-rev", "records-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.limit, args.batch_size) < 1:
        parser.error("Batch size and limit must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
