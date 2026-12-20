"""Target-assisted certificates for anonymous recombinations. No deployment decisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import merge_stars as core
from experiments.structure import study_merge_stars as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/star-assignment.md")
EXEC = "e4a8b60bc3599f259e32a83fb63fa5b85992f14cf1052a74985926044bfb06dc"
GRADE = "d29d42bfd84139aea1026fb5a0657224a3ab63e9136ad4870f904ec8f0ec17a0"
LEVELS = ("presence", "degree", "contacts")


def descriptor(s, level):
    if not s.size:
        return None
    if level == "presence":
        return True
    if level == "degree":
        return s.degree()
    if level != "contacts":
        raise ValueError("Unknown level")
    return (len(s.loops), tuple(sorted(len(ix) for _, ix, _ in s.ports)))


def hall(domains, targets):
    """Zero-cost matches witness attainability. Alternating reachability proves the deficit."""
    n = len(targets)
    if n != len(domains) or not n:
        raise ValueError("Bad assignment size")
    costs = np.array([[int(t not in d) for t in targets] for d in domains], dtype=int)
    rows, cols = linear_sum_assignment(costs)
    assignment = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    left = {i for i, j in assignment.items() if costs[i, j]}
    deficit = len(left)
    right = set()
    while True:
        right = {j for i in left for j in range(n) if not costs[i, j]}
        add = {
            i for i, j in assignment.items() if j in right and not costs[i, j]
        } - left
        if not add:
            break
        left.update(add)
    if len(left) - len(right) != deficit:
        raise ValueError("Bad deficiency witness")
    return {
        "miss": deficit,
        "matching": cols.tolist(),
        "slots": sorted(left),
        "available": sorted(right),
    }


def certificates(drafts, target):
    options = core.options(drafts)
    n = max(len(options), len(target))
    slots = [list(options[k].values()) for k in sorted(options)] + [[core.ABSENT]] * (
        n - len(options)
    )
    truth = [target[k] for k in sorted(target)] + [core.ABSENT] * (n - len(target))
    return {
        level: hall(
            [{descriptor(s, level) for s in domain} for domain in slots],
            [descriptor(s, level) for s in truth],
        )
        for level in LEVELS
    }


def graph(parts):
    g = nx.MultiGraph()
    for p, s in parts.items():
        if not s.size:
            continue
        g.add_node(p)
        for _ in s.loops:
            g.add_edge(p, p)
        for q, ix, _ in s.ports:
            if p < q:
                for _ in ix:
                    g.add_edge(p, q)
    return g


def find(drafts, target, loose=False):
    """Project away boundary indices only after forming both ordered signatures."""
    choices = core.options(drafts)
    if len(target) > len(choices):
        return None
    gt = graph(target)
    remaining = Counter(descriptor(v, "contacts") for v in target.values())
    remaining[None] = len(choices) - len(target)
    domains = {}
    for p, arms in choices.items():
        unique = {}
        for a, s in arms.items():
            k = descriptor(s, "contacts")
            if not remaining[k]:
                continue
            v = {q: (len(sig) if loose else sig) for q, _, sig in s.ports}
            unique.setdefault((k, tuple(sorted(v.items()))), (a, s, k, v))
        domains[p] = list(unique.values())
        if not domains[p]:
            return None
    order = sorted(
        domains,
        key=lambda p: (len(domains[p]), -max(len(v) for _, _, _, v in domains[p]), p),
    )
    selected = {}

    def visit(j):
        if j == len(order):
            parts = {p: t[1] for p, t in selected.items()}
            if not nx.is_isomorphic(graph(parts), gt):
                return None
            if not loose:
                core.assemble(parts)
            return {p: t[0] for p, t in selected.items()}
        p = order[j]
        for entry in domains[p]:
            _, _, k, v = entry
            if not remaining[k] or any(
                v.get(q) != t[3].get(p) for q, t in selected.items()
            ):
                continue
            selected[p] = entry
            remaining[k] -= 1
            result = visit(j + 1)
            if result is not None:
                return result
            remaining[k] += 1
            del selected[p]
        return None

    return visit(0)


def evaluate(drafts, target):
    proof = certificates(drafts, target)
    row = {k: int(not proof[k]["miss"]) for k in LEVELS}
    hits = {}
    if row["contacts"]:
        gt = graph(target)
        hits["intact"] = next(
            (a for a, d in drafts.items() if nx.is_isomorphic(graph(d), gt)), None
        )
        pick = None
        if hits["intact"]:
            pick = dict.fromkeys(core.options(drafts), hits["intact"])
        hits["strict"] = pick or find(drafts, target)
        hits["loose"] = hits["strict"] or find(drafts, target, True)
    for k in ("loose", "strict", "intact"):
        row[k] = int(bool(hits.get(k)))
    if list(row.values()) != sorted(row.values(), reverse=True):
        raise ValueError("Impossible ordering")
    return {"counts": row, "certificates": proof, "hits": hits}


def stream(root, paired, refs, ids):
    pred = root / "merge_stars/execute"
    grade = root / "merge_stars/grade"
    plans = root / "slot_development/predict"
    idx = src.index(pred, EXEC)
    ev = src.index(grade, GRADE)
    candidates = src.index(plans, src.PLANS)
    truth = cohort(paired, refs)
    for i in ids:
        p = checked(pred, idx, i)
        g = checked(grade, ev, i)
        old = g["same"]
        cs = checked(plans, candidates, i)["proposals"]
        if (
            len(cs) != 4
            or p["input"] != candidates[f"case_{i:03d}.json"]
            or g["input"] != idx[f"case_{i:03d}.json"]
        ):
            raise ValueError("Inconsistent inputs")
        target = core.extract(structure(json.loads(truth[i - 1]["geometry_text"])))
        drafts = {k: core.extract(v) for k, v in p["same"]["graphs"].items()}
        if drafts["joint"] != src.stars(cs[0]["graph"]):
            raise ValueError("Different first plan")
        r = evaluate(drafts, target)
        counts = r["counts"]
        if (
            counts["intact"] != old["intact"]["graph"]
            or counts["strict"] < old["union"]["graph"]
            or (not old["stop"] and counts["strict"] != old["union"]["graph"])
        ):
            raise ValueError("Search disagreement")
        more = {
            **drafts,
            **{f"extra{j}": src.stars(v["graph"]) for j, v in enumerate(cs[1:])},
        }
        extra = evaluate(more, target)
        if any(v > extra["counts"][k] for k, v in counts.items()):
            raise ValueError("Larger domain lost solution")
        yield {
            "rank": i,
            "input": ev[f"case_{i:03d}.json"],
            "novel": g["novel"],
            "unseen": g["unseen"],
            "capped": old["union"]["graph"],
            "original": r,
            "expanded": extra,
        }


def tables(rows):
    totals = []
    gate = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing cohort")
        for mode in ("original", "expanded"):
            rec = {
                "support": tag,
                "mode": mode,
                "n": n,
                "capped": sum(r["capped"] for r in sub),
            }
            for k in (*LEVELS, "loose", "strict", "intact"):
                rec[k] = sum(r[mode]["counts"][k] for r in sub)
            for k in ("one", "two", "more"):
                rec[k] = sum(
                    min(3, r[mode]["certificates"]["degree"]["miss"])
                    == ("zero", "one", "two", "more").index(k)
                    for r in sub
                )
            totals.append(rec)
            if tag == "novel" and mode == "expanded":
                if rec["capped"] != 6:
                    raise ValueError("Changed novel cases")
                gate.append(
                    {
                        "signed": int(rec["strict"] - rec["intact"] >= 4),
                        "new_degrees": int(n - rec["degree"] >= 18),
                    }
                )
    return {"starhall_counts.csv": totals, "starhall_gate.csv": gate}


def run(root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    out = root / "star_assignment"
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    ids = range(1, 9) if first else range(1, 501)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "pred": EXEC,
        "grade": GRADE,
        "plans": src.PLANS,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "implementation": [digest(Path(m.__file__)) for m in (base, core, src)],
        "helpers": signature(
            ("score_coupled_images", "stitch_topology", "draw_port_stream")
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream(root, paired, refs, ids), strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = json.loads(compact({**r, "source": source}))
        if j % 100 == 0:
            print(j, flush=True)
        if published or not first and j in range(1, 9):
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
