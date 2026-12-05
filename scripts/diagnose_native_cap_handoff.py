"""Localize failed native handoffs with evaluator-only replacements on frozen outputs."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from edit_matched_cap_intents import read
from exchange_blind_sleeves import apply, pack_controls, shared
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

SLEEVES = {f"{side}_sleeve_{half}" for side in ("left", "right") for half in ("f", "b")}


def restore(candidate, target, group):
    cut = deepcopy(candidate)
    for name, panel in target["pattern"]["panels"].items():
        sleeve = name in SLEEVES
        if (
            (group == "back_sleeves" and sleeve and name.endswith("_b"))
            or (group == "all_sleeves" and sleeve)
            or (group == "other_panels" and not sleeve)
        ):
            cut["pattern"]["panels"][name] = panel
    return cut


def trial(a, rank, item, failures, root):
    act = prepare_actions(a.data, item)
    redraft = act.draft(act.declared)
    docs = {"release": act.source, "redraft": redraft}
    goals = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
    sample = a.data.joinpath(*item["gid"].split("__"))
    design = sample / (sample.name + "_design_params.yaml")
    body = sample / (sample.name + "_body_measurements.yaml")
    shared_file = root / "shared.json"
    shared(SimpleNamespace(gid=item["gid"], design=design, out=shared_file))
    files = {}
    for k, doc in docs.items():
        files[k] = root / (k + ".json")
        files[k].write_text(json.dumps(doc, allow_nan=False))
    rows = []
    for old in failures:
        src, receipt = old["source"], old["receipt"]
        key = src + receipt
        packet = root / (key + ".bin")
        result = root / key
        pack_controls(
            SimpleNamespace(
                source=files[src],
                design=design,
                shared=shared_file,
                body=body,
                out=packet,
            )
        )
        apply(
            SimpleNamespace(
                incoming=files[receipt],
                packet=packet,
                shared=shared_file,
                body=body,
                out=result,
            )
        )
        for stage, target in (("repair", docs[src]), ("edit", goals[src])):
            cand = read(result / (stage + ".json"))
            for mode in ("decoded", "back_sleeves", "all_sleeves", "other_panels"):
                checked = cand if mode == "decoded" else restore(cand, target, mode)
                g = metric(checked, target)
                if mode == "decoded" and (
                    int(old[stage]) != int(g["full"])
                    or abs(float(old[stage + "_mm"]) - g["sleeve_mm"]) > 1e-7
                ):
                    raise ValueError("Different native replay grade")
                rows.append(
                    {
                        "rank": rank,
                        "source": src,
                        "receipt": receipt,
                        "stage": stage,
                        "oracle": mode,
                        **{
                            k: g[k]
                            for k in ("full", "sleeve_mm", "other_mm", "cap_mm", "lost")
                        },
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Changed pair roster")
    previous = a.previous / "scores.csv"
    failures = [
        r
        for r in table(previous)
        if r["joint"] == "0" and r["method"] == "sparse_controls"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "grades": digest(previous),
            "code": digest(Path(__file__)),
            "selection": "every failed paired task of the supplemental control receiver, both stages; replace named panels only for attribution",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        group = [r for r in failures if int(r["rank"]) == rank]
        if group:
            dest = a.out / f"r{rank:03}.csv"
            if not dest.exists():
                with TemporaryDirectory(dir=a.out) as tmp:
                    atomic_table(dest, trial(a, rank, item, group, Path(tmp)))
            rows.extend(table(dest))
    if rows:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
