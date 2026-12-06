"""Execute the sparse receiver without an input label or a private length."""

import argparse
import subprocess
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from decode_native_six_bit_file import receipt_hash
from decode_sparse_sleeve_file import execute
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from replay_native_six_bit_files import audit_opens, write
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_measured_seam_budget import SLEEVE_SOURCE, sleeves
from test_published_single_gather_edits import atomic_table
from test_sparse_sleeve_intent_marks import MASKS, targets


def audited(work, public, body, doc, mark):
    with TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp).resolve()
        write(tmp / "public.json", public)
        write(tmp / "receipt.json", doc)
        (tmp / "body.yaml").symlink_to(body)
        (tmp / "record.bin").write_bytes(mark)
        result = tmp / "result.json"
        trace = tmp / "trace.log"
        subprocess.run(
            [
                "strace",
                "-f",
                "-qq",
                "-y",
                "-e",
                "trace=open,openat,openat2",
                "-o",
                trace,
                sys.executable,
                Path(__file__).with_name("decode_sparse_sleeve_file.py").resolve(),
                "public.json",
                "body.yaml",
                "receipt.json",
                "record.bin",
                result,
            ],
            cwd=tmp,
            check=True,
        )
        return read(result), audit_opens(trace, tmp, body)


def evaluate(a, rank, item, baseline, lengths):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    name = folder.name
    path = folder / (name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed public design")
    cfg = load_yaml(path)["design"]
    scrub = deepcopy(cfg)
    for slot in (
        scrub["left"]["sleeve"]["length"],
        scrub["left"]["sleeve"]["connect_ruffle"],
        scrub["sleeve"]["connect_ruffle"],
    ):
        del slot["v"]
    body = folder / (name + "_body_measurements.yaml")

    @cache
    def native(mask, value, edit):
        return draft_design(gid, folder, targets(cfg, mask, value, edit))

    rows = []
    subset = [r for r in baseline if r["method"] == "mask" and int(r["rank"]) == rank]
    if len(subset) != 24:
        raise ValueError("Incomplete rank")
    for r in subset:
        h = int(r["half"])
        value = lengths[rank, h]
        doc = native(r["receipt"], value, False)
        mark = bytes([MASKS.index(r["truth"])])
        manifest = {
            "format": "sleeve-mask-ruler-v1",
            "edition": scipy.__version__,
            "gid": gid,
            "design": scrub,
            "body_sha256": digest(body),
            "receipt_sha256": receipt_hash(doc),
        }
        # Two predetermined disk replays per garment, spanning both lengths and all receipt states.
        rx = (rank - 1 + 2 * h) % 4
        original = rx ^ (1 if h == 0 else 2)
        if r["receipt"] == MASKS[rx] and r["truth"] == MASKS[original]:
            got, opened = audited(a.out, manifest, body, doc, mark)
        else:
            got = execute(manifest, body, doc, mark)
            opened = 0
        grades = []
        if got["length"] is not None:
            grades = [
                score(got[s], native(r["truth"], value, e))
                for e, s in ((False, "repair"), (True, "edit"))
            ]
        rows.append(
            {
                "rank": rank,
                "half": h,
                "truth": r["truth"],
                "receipt": r["receipt"],
                "changed": r["changed"],
                "mark": mark[0],
                "private": value,
                "estimated": got["length"],
                "audited_inputs": opened,
                "repair_mm": grades[0][2] if grades else None,
                "edit_mm": grades[1][2] if grades else None,
                "joint": int(
                    bool(grades)
                    and all(ok and mm is not None and mm <= 3 for ok, _, mm in grades)
                ),
            }
        )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    base = a.sparse / "scores.csv"
    rec = a.recovery / "scores.csv"
    if (
        digest(plan) != ROSTER
        or read(a.sparse / "protocol.json")["prior"] != digest(rec)
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Changed sparse study or drafting edition")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "receiver": digest(
                Path(__file__).with_name("decode_sparse_sleeve_file.py")
            ),
            "cohort": ROSTER,
            "sparse": digest(base),
            "previous": digest(rec),
            "rule": "32 clean and 64 single-side changes. No incoming mask, true length or gathered amount in the receiver manifest. Original side flags only. Use geometric ruler at receipt time. Two file-open audits per garment.",
        },
    )
    lengths = {}
    for r in table(rec):
        k = int(r["rank"]), int(r["half"])
        v = float(r["private"])
        if lengths.setdefault(k, v) != v:
            raise ValueError("Conflicting previous lengths")
    rows = []
    baseline = table(base)
    for rank, item in enumerate(read(plan)["roster"], 1):
        path = a.out / f"rank_{rank}.csv"
        if not path.exists():
            atomic_table(path, evaluate(a, rank, item, baseline, lengths))
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "sparse", "recovery", "out"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    run(p.parse_args())
