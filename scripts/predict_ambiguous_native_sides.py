"""Evaluate the frozen v2 generator once per identical receipt, using a common published front image."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from calibrate_seam_residuals import relations
from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import interval
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from run_chunked_validation import select_card
from test_ambiguous_native_handoff import SIDES, render
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode
from sewable.gen.data import build_messages
from sewable.gen.schema import geometry_text


def decide(raw, geo):
    try:
        ops = relations(raw)
    except (ValueError, KeyError, TypeError, IndexError):
        ops = {}
    flags = []
    evidence = []
    for side in SIDES:
        items = []
        for a, b, _, la, lb in geo["stitches"]:
            for s, t, w in ((a, b, lb), (b, a, la)):
                if s[0] in {side + "_sleeve_f", side + "_sleeve_b"} and t[0].endswith(
                    ("ftorso", "btorso")
                ):
                    name, bounds = interval(ops, {"sleeve": s, "torso": t})
                    items.append((name, bounds, w))
        if not items:
            raise ValueError("Missing native cap")
        flags.append(
            "0"
            if all(n == "seam_equal" for n, _, _ in items)
            else "1"
            if all(n in ("ease", "gather") and v and v[1] > 1 for n, v, _ in items)
            else "?"
        )
        evidence.append(
            sum(
                w * (v[1] - 1)
                for n, v, w in items
                if n in ("ease", "gather") and v and v[1] > 1
            )
            / sum(w for _, _, w in items)
        )
    return (
        "".join(flags),
        SIDES[int(evidence[1] > evidence[0])],
        int(abs(evidence[0] - evidence[1]) < 1e-12),
    )


def worker(a):
    import torch
    from peft import PeftModel

    from sewable.gen.train import (
        generate_texts,
        load_config,
        load_model,
        load_processor,
    )

    free, total = torch.cuda.mem_get_info(0)
    cap = min(16 * 1024**3, free - 20 * 1024**3)
    if cap < 9 * 1024**3:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    ledger = read(a.frozen / "batch_protocol.json")
    config = subprocess.check_output(
        ["git", "show", ledger["revision"] + ":configs/sft_qwen3vl_4b_gen_v2.yaml"]
    )
    if hashlib.sha256(config).hexdigest() != ledger["config_sha256"]:
        raise ValueError("Frozen configuration mismatch")
    cfg = load_config(yaml.safe_load(config))
    adapter = Path(ledger["adapter"])
    if (
        digest(adapter / "adapter_model.safetensors") != ledger["adapter_sha256"]
        or digest(adapter / "adapter_config.json") != ledger["adapter_config_sha256"]
    ):
        raise ValueError("Frozen adapter changed")
    processor = load_processor(cfg)
    model = PeftModel.from_pretrained(
        load_model(cfg, for_training=False), str(adapter)
    ).to("cuda")
    model.eval()
    rows = []
    for item in read(a.out / "inputs.json"):
        dest = a.out / (item["key"] + ".json")
        record = read(a.out / (item["key"] + ".input.json"))
        if digest(a.out / (item["key"] + ".input.json")) != item["sha"]:
            raise ValueError("Prompt changed")
        if not dest.exists():
            raw = generate_texts(model, processor, [record], 4096, batch_size=1)[0]
            flags, forced, tie = decide(raw, json.loads(record["geometry_text"]))
            record_json(
                dest, {"raw": raw, "flags": flags, "forced_side": forced, "tie": tie}
            )
        result = read(dest)
        rows.append(
            {
                **{k: item[k] for k in ("rank", "edition", "receipt")},
                "flags": result["flags"],
                "forced_side": result["forced_side"],
                "tie": result["tie"],
            }
        )
    atomic_table(a.out / "sides.csv", rows)


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(exist_ok=True, parents=True)
    reg = read(a.frozen / "batch_protocol.json")
    with Path(reg["records"]).open() as f:
        frozen_prompt = json.loads(next(f))["messages"][0]["content"][0]["text"]
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rank": a.rank,
            "adapter": reg["adapter_sha256"],
            "config": reg["config_sha256"],
            "code": digest(Path(__file__)),
            "input": "one geometry per edition and receipt state, common published front image for both counterfactual histories; no source-specific drape or side hint",
            "decode": "all matched cap factors, both forward gather/ease with nonzero upper excess or seam_equal; forced unilateral uses greater receiving-length-weighted positive upper excess, ties left; greedy batch size one, 4096 tokens",
        },
    )
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    img = folder / (folder.name + "_render_front.png")
    if (
        not img.is_file()
        or digest(folder / (folder.name + "_design_params.yaml")) != item["design"]
    ):
        raise ValueError("Missing registered design or shared image")
    if not (a.out / "inputs.json").exists():
        current = render(gid, folder)
        with TemporaryDirectory(dir=a.out) as tmp:
            dest = Path(tmp) / "old.json"
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("test_ambiguous_native_handoff.py"),
                    "render",
                    gid,
                    folder,
                    dest,
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": str(a.overlay)
                    + os.pathsep
                    + os.environ["PYTHONPATH"],
                },
                check=True,
            )
            older = read(dest)
        inputs = []
        for edition in (current, older):
            for receipt in ("plain", "both"):
                geo = geometry_text(
                    load_garmentcode(edition[receipt]),
                    include_roles=True,
                    include_placement=True,
                    stitch_lengths=True,
                )
                key = edition["scipy"] + "_" + receipt
                path = a.out / (key + ".input.json")
                record_json(
                    path,
                    {
                        "geometry_text": geo,
                        "messages": build_messages(
                            "geo2con",
                            image=str(img),
                            geometry=geo,
                            system=frozen_prompt,
                            target="",
                        ),
                        "images": [str(img)],
                    },
                )
                inputs.append(
                    {
                        "key": key,
                        "rank": a.rank,
                        "edition": edition["scipy"],
                        "receipt": receipt,
                        "sha": digest(path),
                        "image": digest(img),
                    }
                )
        record_json(a.out / "inputs.json", inputs)
    if not (a.out / "sides.csv").exists():
        for threshold in (30, 40):
            with select_card(min_free_gib=threshold) as (gpu, _):
                ret = subprocess.run(
                    [sys.executable, __file__, *sys.argv[1:], "--worker"],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                    check=False,
                ).returncode
            if ret == 0:
                break
            if ret != 75:
                raise RuntimeError(f"Frozen inference failed with status {ret}")
        else:
            raise RuntimeError("Insufficient GPU memory for frozen generation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "overlay", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--worker", action="store_true")
    a = p.parse_args()
    if a.worker:
        import torch

        try:
            worker(a)
        except torch.OutOfMemoryError:
            raise SystemExit(75)
    else:
        run(a)
