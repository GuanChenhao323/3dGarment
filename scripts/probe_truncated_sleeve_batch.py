"""Repeat the affected four-record frozen batch with a doubled output allowance."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from grade_frozen_sleeve_profiles import decode
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from run_chunked_validation import verified_predictions
from test_shared_sleeve_reach_families import save


def run(a):
    manifest = json.loads((a.frozen / "pred/batch_protocol.json").read_text())
    protocol = json.loads((a.frozen / "protocol.json").read_text())
    inputs = a.frozen / "queries.jsonl"
    config = a.repo / "configs/sft_qwen3vl_4b_gen_v2.yaml"
    if (
        digest(config) != manifest["config_sha256"]
        or digest(inputs) != protocol["records"]
    ):
        raise ValueError("Frozen config or prompt file changed")
    ids = [f"q{i:03d}" for i in range(36, 40)]
    if manifest["ids"][36:40] != ids or manifest["batch_size"] != 4:
        raise ValueError("Unexpected original batch")
    old = verified_predictions(a.frozen / "pred/batches/0036/raw.jsonl", ids)
    lines = inputs.read_text().splitlines(keepends=True)[36:40]
    if [json.loads(x)["id"] for x in lines] != ids:
        raise ValueError("Unexpected prompt order")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(config.read_text())
    if cfg["eval"]["max_new_tokens"] != 4096:
        raise ValueError("Unexpected original allowance")
    cfg["eval"]["max_new_tokens"] = 8192
    new_config = a.out / "eval_8192.yaml"
    prompts = a.out / "registered_batch.jsonl"
    for p, content in ((new_config, yaml.safe_dump(cfg)), (prompts, "".join(lines))):
        if p.exists() and p.read_text() != content:
            raise ValueError(f"Conflicting registered file {p}")
        if not p.exists():
            p.write_text(content)
    record_json(
        a.out / "registration.json",
        {
            "inputs": digest(prompts),
            "original_config": digest(config),
            "probe_config": digest(new_config),
            "original_outputs": digest(a.frozen / "pred/batches/0036/raw.jsonl"),
            "original_batch": 36,
            "limits": [4096, 8192],
            "ids": ids,
        },
    )
    dest = a.out / "long"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_chunked_validation.py")),
            "--repo",
            str(a.repo),
            "--expected-rev",
            manifest["revision"],
            "--config",
            str(new_config.resolve()),
            "--adapter",
            manifest["adapter"],
            "--records",
            str(prompts),
            "--records-sha256",
            digest(prompts),
            "--out",
            str(dest),
            "--limit",
            "4",
            "--batch-size",
            "4",
        ],
        check=True,
    )
    new = verified_predictions(dest / "raw.jsonl", ids)
    rows = []
    for before, after in zip(old, new, strict=True):
        key = before["id"]
        r = protocol["cases"][key]
        for budget, item in ((4096, before), (8192, after)):
            raw = item["text"]
            try:
                json.loads(raw)
                valid = True
            except ValueError:
                valid = False
            roles = r["roles"]
            names, interval = decode(
                raw, roles, [roles[x]["torso_mm"] for x in ("f", "b")], 1.2
            )
            rows.append(
                {
                    "id": key,
                    "rank": r["rank"],
                    "history": r["history"],
                    "condition": r["condition"],
                    "budget": budget,
                    "characters": len(raw),
                    "full_json": int(valid),
                    "prefix_of_long": int(after["text"].startswith(raw)),
                    "same_output": int(before["text"] == after["text"]),
                    "front": names[0],
                    "back": names[1],
                    "upper": interval[1] if interval else None,
                }
            )
    with TemporaryDirectory(dir=a.out) as td:
        path = Path(td) / "retry_scores.csv"
        save(path, rows)
        path.replace(a.out / "retry_scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("repo", "frozen", "out"):
        p.add_argument(label, type=Path)
    run(p.parse_args())
