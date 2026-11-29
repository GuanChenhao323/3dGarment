"""Increase sleeve fullness on opposite-intent twins and compare both edits to native redrafts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from anchor_cap_repairs import anchored
from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, native_draft, program_twins
from probe_program_cap_ambiguity import canonical, declared
from replay_native_gather_edits import topology
from score_repair_geometry import samples
from sewable.gen.schema import constraints_text, text_to_pattern
from transfer_sleeve_witnesses import cap_edges


def read(path):
    return json.loads(path.read_text())


def decode(pat, label='{"constraints":[],"quantities":[]}'):
    out, graph, issues = text_to_pattern(label, geometry_text=json.dumps(canonical(pat)))
    if out.meta.get("rejected"):
        raise ValueError(issues)
    return out, graph


def trial(row, model, frozen, dataset):
    plain, _, gathered, _, damaged = program_twins(row, dataset)
    results = {}
    for i, (name, observed, start) in enumerate((("gather", gathered, 1.2), ("error", damaged, 1.0))):
        wanted = 1.10 * start
        reference, graph = native_draft(row, dataset, wanted)
        if topology(reference) != topology(plain):
            return {"excluded": "native edit changed topology", "history": name}
        raw, _ = decode(observed)
        clean, score_graph = decode(reference, constraints_text(reference, graph))
        caps = list(cap_edges(canonical(observed)).values())
        expected, _ = valid_seams(clean, score_graph)
        targets = {pair(*e) for e in caps}
        if len(targets) != 4:
            raise ValueError("Wrong bilateral interface")
        for e in caps:
            c = declared(reference, graph, e)
            if c[:3] != ["gather", list(e[0]), list(e[1])] or abs(c[3] - wanted) > 1e-4:
                return {"excluded": "native edit changed directed declaration", "history": name}
        if not targets.issubset(expected):
            return {"excluded": "redrafted target itself fails seam tolerance", "history": name}
        placement = alignment(canonical(observed))
        decision = int(((placement - model["center"]) / model["scale"]) @ model["weights"] + model["bias"] > 0)
        if decision != frozen[i]:
            raise ValueError("Frozen placement decision changed")
        truth = samples(clean)
        initial = samples(raw)
        steady = np.linalg.norm(truth - initial, axis=1) <= 1e-6
        cached = {}
        results[name] = {}
        for method, (keep, anchors) in {
            "observed_ratio": (True, True), "equal": (False, True),
            "placement_mid": (bool(decision), False), "placement": (bool(decision), True),
            "known_intent": (name == "gather", True),
        }.items():
            if (keep, anchors) not in cached:
                lengths = {s: 1.10 * raw.edge(s if keep else t).length() for s, t in caps}
                out = anchored(raw, caps, anchors, anchors, target_lengths=lengths)
                valid, _ = valid_seams(out, score_graph)
                errors = [abs(out.edge(s).length() - clean.edge(s).length()) for s, _ in caps]
                points = samples(out)
                cached[keep, anchors] = {
                    "target_max_mm": max(errors), "target_all_3mm": max(errors) <= 3,
                    "target_program_passes": len(targets & valid),
                    "other_missing": len(expected - targets - valid),
                    "boundary_mae_mm": float(np.linalg.norm(points - truth, axis=1).mean()),
                    "unchanged_moved": int((np.linalg.norm(points - initial, axis=1)[steady] > 1).sum()),
                }
            results[name][method] = cached[keep, anchors]
    return {"histories": results}


def run(a):
    model = read(a.placement / "model.json")
    test = read(a.placement / "test.json")["rows"]
    if set(test) & set(model["ids"]):
        raise ValueError("Training overlap")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "model": digest(a.placement / "model.json"),
        "decisions": digest(a.placement / "test.json"), "inputs": digest(a.cohort / "summary.json"),
        "request": "multiply intended long-to-short sleeve cap fullness by 1.10 on both sides",
        "endpoint": "all four long edges within 3 mm of native redraft in both histories",
    })
    totals, excluded = {}, Counter()
    for gid, decisions in test.items():
        file = gid.split("__")[-1] + ".json"
        dst = a.out / file
        if not dst.exists():
            record_json(dst, {"id": gid, **trial(read(a.cohort / file), model, decisions, a.dataset)})
        rec = read(dst)
        if rec["id"] != gid:
            raise ValueError("Wrong cached design")
        if "excluded" in rec:
            excluded[rec["excluded"]] += 1
            continue
        pos, neg = (rec["histories"][s] for s in ("gather", "error"))
        for method, x in pos.items():
            y = neg[method]
            v = totals.setdefault(method, Counter())
            v["eligible"] += 1
            v["gather_targets"] += x["target_all_3mm"]
            v["error_targets"] += y["target_all_3mm"]
            both = x["target_all_3mm"] and y["target_all_3mm"]
            v["both"] += both
            v["both_preserved"] += both and not any(
                r["other_missing"] or r["unchanged_moved"] for r in (x, y))
            v["other_missing"] += x["other_missing"] + y["other_missing"]
            v["boundary_mae_sum_mm"] += (x["boundary_mae_mm"] + y["boundary_mae_mm"]) / 2
    record_json(a.out / "summary.json", {"pairs": len(test), "outcomes": totals, "excluded": excluded})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("placement", "cohort", "dataset", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
