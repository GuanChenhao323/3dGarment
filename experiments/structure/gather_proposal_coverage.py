"""Trace exact sites, donors and amounts on signed witnesses in existing image lists."""

import argparse
import json
from pathlib import Path

from experiments.structure import count_frontier as source
from experiments.structure import gather_separation as sep
from experiments.structure import pair_magnitude as mag

old = source.old
model = source.model
dc = source.dc
core = dc.core
SPEC = Path("docs/gather-proposal-coverage.md")
STUDY = "gather_proposal_coverage"
ARCHIVES = {
    "degree_coverage/predict": source.ARCHIVES["degree_coverage/predict"],
    "degree_coverage/grade": old.ARCHIVES["degree_coverage/grade"],
    sep.STUDY: mag.ARCHIVES[sep.STUDY],
}
STAGES = ("order", "count", "sites", "donors", "amounts", "program")
ARMS = ("first", "original", "presence", "degree")


def focus(annot):
    sizes, links = annot
    flat = ("seam_equal", False, None, None)
    return sizes, {
        u: (v, flip, mark if mark[0] == "gather" else flat)
        for u, (v, flip, mark) in links.items()
    }


def number(annot):
    return sum(int(mark[0] == "gather" and mark[1]) for _, _, mark in annot[1].values())


def levels(annot, truth):
    full = core.match(core.rings(annot, True), core.rings(truth, True))
    g = core.match(core.rings(focus(annot), True), core.rings(focus(truth), True))
    if g < full or bool(g) != bool(full):
        raise ValueError("Mask changed signed correspondence")
    hits = [
        g >= 1,
        g >= 1 and number(annot) == number(truth),
        g >= 2,
        g >= 3,
        g == 4,
        full == 4,
    ]
    if hits != sorted(hits, reverse=True):
        raise ValueError("Unordered checks")
    return full, dict(zip(STAGES, map(int, hits), strict=True))


def evaluate(plans, grades, group, ref):
    truth = dc.expected(*dc.reference(ref))
    target = dc.annotated(old.structure(json.loads(ref["geometry_text"])), truth=truth)
    actual = sep.demand([(r, y) for k, _, r, y in truth.values() if k == "gather"])
    if actual != group["group"]:
        raise ValueError("Changed definition")
    out = {
        "separated": int(actual == "separated"),
        "unseen": grades["unseen"],
        "novel": grades["novel"],
        "scores": {},
    }
    first = plans["outputs"]["original"]["items"][0]
    cache = {}
    for arm in ARMS:
        items = [first] if arm == "first" else plans["outputs"][arm]["items"]
        if items[0] != first or len(items) != (1 if arm == "first" else 4):
            raise ValueError("Proposal list mismatch")
        orig = grades["outputs"][arm]
        cases = []
        for t, b in zip(items, orig["items"], strict=True):
            plan = t["plan"]
            key = json.dumps(
                [plan["graph"], plan["votes"]["named"]["ops"]], sort_keys=True
            )
            if key not in cache:
                cache[key] = levels(core.policy(plan, "named"), target)
            level, z = cache[key]
            if (level, z["order"], z["program"]) != (
                b["level"],
                b["sewn"],
                b["program"],
            ):
                raise ValueError("Prior proposal grade mismatch")
            cases.append(z)
        totals = {k: max(s[k] for s in cases) for k in STAGES}
        if (totals["order"], totals["program"]) != (
            orig["scores"]["sewn"],
            orig["scores"]["program"],
        ):
            raise ValueError("List drift")
        out["scores"][arm] = totals
    if out["scores"]["first"]["order"] != group["order"]:
        raise ValueError("S209 order changed")
    return out


def gate(z, u):
    d = z["new_donors"]
    return {
        "ten": int(d >= 10),
        "third": int(3 * d >= z["new_order"] and z["new_order"] > 0),
        "transfer": int(u["new_donors"] >= 1),
        "draw": int(d >= 10 and 3 * d >= z["new_order"] and u["new_donors"] >= 1),
        "priority": "count"
        if z["no_count"] > z["misplaced"]
        else "placement"
        if z["no_count"] < z["misplaced"]
        else "tie",
    }


def tables(rows):
    result = []
    lookup = {}
    for group, n in (("all", 500), ("separated", 296), ("unseen", 111), ("novel", 42)):
        seq = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed group")
        for arm in ARMS:
            z = {"group": group, "arm": arm, "n": n}
            for k in STAGES:
                if any(v["first"][k] > v[arm][k] for v in seq):
                    raise ValueError("First witness missing")
                z[k] = sum(v[arm][k] for v in seq)
                z["new_" + k] = sum(v[arm][k] for v in seq if not v["first"]["order"])
                z["prior_" + k] = sum(
                    v[arm][k] - v["first"][k] for v in seq if v["first"]["order"]
                )
            z.update(
                no_count=z["order"] - z["count"], misplaced=z["count"] - z["sites"]
            )
            result.append(z)
            lookup[group, arm] = z
    if [lookup["all", k]["order"] for k in ARMS] != [301, 350, 352, 353] or lookup[
        "separated", "first"
    ]["order"] != 143:
        raise ValueError("Wrong controls")
    return {
        "gather_proposal_counts.csv": result,
        "gather_proposal_gate.csv": [
            gate(lookup["separated", "original"], lookup["unseen", "original"])
        ],
    }


def run(root, paired, refs, published):
    old.private(root)
    tag = old.read(root / mag.prior.STUDY / "protocol.json")
    if tag["paired"] != old.digest(paired / "paired.json") or tag["refs"] != old.digest(
        refs
    ):
        raise ValueError("Cohort changed")
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [old.digest(Path(m.__file__)) for m in (dc, core, sep, model, old)],
        "helpers": model.signature(
            (
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            plans, grades, group = [old.checked(p, idx, i) for p, idx in arc]
            if grades["input"] != sig[0]:
                raise ValueError("Grade provenance")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **evaluate(plans, grades, group, cohort[i - 1]),
                }
            )
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
