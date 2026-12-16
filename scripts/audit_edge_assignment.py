"""Audit paired development drawings only where incidence agrees and matching fails."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from edge_assignment_gap import inspect
from grade_conditional_links import STRATA
from match_witness import BUDGET, EPS
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from trace_plan_rules import STAGES, owners
from train_mask_degrees import ARMS

from sewable.gen.stitch_program import compact

SOURCES = {k: v for k, v in STAGES.items() if k != "controls"}
SOURCES["intent_degrees"] = "trace_plan_rules"
FIELDS = ("wrong", "complete", "limited", "panel", "edge", "tied")


def classify(v, z):
    if not v["incidence"]:
        return "wrong"
    if v["complete"]:
        return "complete"
    if z["matched"] != v["matched"]:
        raise ValueError("Different initial assignment")
    if z["limited"]:
        return "limited"
    if z["panel_gap"] > EPS:
        return "panel"
    return "edge" if z["edge_gap"] > EPS else "tied"


def results(data, ref):
    outcomes = data["intent_degrees"]["results"]
    cache = {}
    results = {}
    gt = None
    for k in ARMS:
        v = outcomes[k]
        z = None
        if v["incidence"] and not v["complete"]:
            if not v["valid"]:
                raise ValueError("No geometry to inspect")
            if gt is None:
                gt = reference(ref)[0]
            d, _, _ = owners(data, "degrees", k)
            obj = compact(d["drawing"]["geometry"])
            if obj not in cache:
                cache[obj] = inspect(parse_output(obj, "geometry")[0], gt)
            z = cache[obj]
        reason = classify(v, z)
        stats = {f: int(reason == f) for f in FIELDS}
        resolved = reason in ("tied", "panel", "edge")
        stats.update(
            original=int(bool(z and z["original"])),
            close=int(resolved and max(z["panel_gap"], z["edge_gap"]) <= BUDGET + EPS),
            above_panel=int(resolved and z["panel_gap"] > BUDGET + EPS),
            above_edge=int(resolved and z["edge_gap"] > BUDGET + EPS),
            exact_miss=int(v["exact"] and not v["complete"]),
            exact_tied=int(v["exact"] and reason == "tied"),
        )
        results[k] = {"reason": reason, "stats": stats, "proof": z}
    return results


def summary(rows):
    scores = []
    for tag in STRATA:
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in ARMS:
            for other in (None, "joint", "weight") if k == "degree" else (None,):
                selected = [
                    a[k]["stats"]
                    for a in g
                    if not other
                    or (a[other]["stats"]["wrong"] and not a[k]["stats"]["wrong"])
                ]
                counts = {f: sum(s[f] for s in selected) for f in g[0][k]["stats"]}
                if sum(counts[f] for f in FIELDS) != len(selected):
                    raise ValueError("Lost designs")
                scores.append(
                    dict(
                        support=tag,
                        method=k,
                        control=other or "none",
                        n=len(selected),
                        **counts,
                    )
                )
    return {"scores.csv": scores}


def run(paired, refs, root, first):
    private(root)
    meta = {}
    files = {}
    for k, name in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", name)
    info = meta["intent_degrees"]
    if not (
        info["mode"] == "degrees"
        and info["paired"] == digest(paired / "paired.json")
        and info["refs"] == digest(refs)
        and all(
            v == digest(root / k / "all/done.json") for k, v in info["sources"].items()
        )
    ):
        raise ValueError("Wrong archive")
    out = root / "edge_gap_v2"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/edge-assignment-gap.md")),
            "helpers": {
                **info["helpers"],
                **signature(
                    ("edge_assignment_gap", "match_witness", "trace_plan_rules")
                ),
            },
            "modules": {
                **info["modules"],
                "eval/metrics": digest(Path("sewable/eval/metrics.py")),
            },
            "source": digest(root / "intent_degrees/all/done.json"),
            "refs": info["refs"],
            "paired": info["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "audit_edge_assignment")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        prev = data["intent_degrees"]
        if not all(files[k][name] == sig for k, sig in prev["input"].items()):
            raise ValueError("Archive drift")
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "tags": prev["tags"],
                    "input": files["intent_degrees"][name],
                    "results": results(data, truth[i - 1]),
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print("graph", i, flush=True)
    finish(out, "first" if first else "all", saved, summary(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
