"""Confirm pre-damage ruler precision on new designs with deleted and spurious gathers."""

import argparse
from collections import Counter
from pathlib import Path

from edit_matched_cap_intents import read
from enroll_independent_unilateral_gathers import split_candidates
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from resolve_mixed_gather_failures import encode_reading
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_unilateral_hidden_gather_amount import observed


def enroll(a):
    hashes, ordered = split_candidates(a.freeze)
    prev = read(a.previous / "protocol.json")
    if hashes != prev["manifests"] or len(ordered) < 384:
        raise ValueError("Different test manifest or incomplete second window")
    first = set(ordered[:192])
    if not {r["gid"] for r in prev["roster"]} <= first:
        raise ValueError("Previous cohort outside first window")
    roster = []
    for gid in ordered[192:384]:
        folder = a.data.joinpath(*gid.split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        d = load_yaml(cfg)["design"]
        if not d["left"]["enable_asym"]["v"]:
            continue
        qs = [v["sleeve"]["connect_ruffle"]["v"] for v in (d["left"], d)]
        if min(qs) < 1 or gid in first:
            raise ValueError("Unsupported or overlapping design")
        roster.append(
            dict(gid=gid, design=digest(cfg), mask="".join(str(int(q > 1)) for q in qs))
        )
    return dict(
        manifests=hashes,
        first_window=digest(a.previous / "protocol.json"),
        positions=[193, 384],
        roster=roster,
    )


def evaluate(data, rank, item):
    rows = []
    for arm, current in (("plain", (1.0, 1.0)), ("full", (1.4, 1.4))):
        case = prepare_actions(data, item, received=current)
        ratios, flags = observed(case.source)
        mask = "".join(str(int(v)) for v in flags)
        options = {
            "keep": (current, None),
            "flatten": ((1.0, 1.0), None),
            "declared": (case.declared, None),
            "ruler": (encode_reading(mask, ratios, case.bounds, None), None),
        }
        for bits in (4, 6, 8):
            options[f"ruler_{bits}bit"] = (
                encode_reading(mask, ratios, case.bounds, bits),
                2 + bits * mask.count("1"),
            )
        for method, (planned, bits) in options.items():
            rp, ep = case.grade(planned)
            rows.append(
                dict(
                    rank=rank,
                    source=item["mask"],
                    arm=arm,
                    method=method,
                    receipt_available=int(case.incoming is not None),
                    ruler_mask=mask,
                    added_plain=sum(
                        v == 1 and q > 1
                        for v, q in zip(case.declared, current, strict=True)
                    ),
                    removed_gather=sum(
                        v > 1 and q == 1
                        for v, q in zip(case.declared, current, strict=True)
                    ),
                    changed_gather=sum(
                        v > 1 and q > 1 and v != q
                        for v, q in zip(case.declared, current, strict=True)
                    ),
                    intact=int(case.declared == current),
                    record_bits=bits,
                    left_q=planned[0],
                    right_q=planned[1],
                    repair=rp["full"],
                    edit=ep["full"],
                    joint=rp["full"] * ep["full"],
                    repair_mm=rp["sleeve_mm"],
                    edit_mm=ep["sleeve_mm"],
                )
            )
    return rows


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    plan = a.out / "protocol.json"
    versions = {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "test_mixed_missing_gathers.py",
            "enroll_independent_unilateral_gathers.py",
            "resolve_mixed_gather_failures.py",
            Path(__file__).name,
        )
    }
    if not plan.exists():
        record_json(plan, dict(**enroll(a), versions=versions))
    cohort = read(plan)
    if (
        versions != cohort["versions"]
        or digest(a.previous / "protocol.json") != cohort["first_window"]
    ):
        raise ValueError("Registered implementation or enrollment changed")
    roster = cohort["roster"]
    print("Enrolled", len(roster), dict(Counter(r["mask"] for r in roster)), flush=True)
    if not roster:
        raise ValueError("No eligible asymmetric design")
    rows = []
    for rank, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, evaluate(a.data, rank, item))
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("freeze", "data", "previous", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
