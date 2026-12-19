"""Upper bounds on complete local sewing operations under relaxed correspondence."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import quality
from audit_panel_stars import ALL, ARMS, SOURCES
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

SPEC = Path("docs/panel-star-limits.md")
SEAL = "d2b6109ac5ec55b4a7520103e34b163d5273f29e270e09c6d4d36eb23600b0d6"


def group(items):
    out = defaultdict(lambda: defaultdict(list))
    for x, y, kind, donor, value, length in items:
        for a, b in ((x, y),) if x == y else ((x, y), (y, x)):
            out[a][None if a == b else b].append((kind, a == donor, value, length))
    return {k: dict(v) for k, v in out.items()}


def maximum(matrix):
    if not matrix.size:
        return []
    a, b = linear_sum_assignment(matrix.astype(np.int8), maximize=True)
    return [(int(i), int(j)) for i, j in zip(a, b, strict=True) if matrix[i, j]]


def perfect(left, right, ok):
    if len(left) != len(right):
        return False
    if not left:
        return True
    if len(left) == 1:
        return bool(ok(left[0], right[0]))
    m = np.array([[ok(a, b) for b in right] for a in left], dtype=bool)
    return len(maximum(m)) == len(left)


def fits(a, b):
    return quality(a, b) == 4


def level(pred, ref):
    if sum(map(len, pred.values())) != sum(map(len, ref.values())):
        return 0
    p = pred.get(None, [])
    q = ref.get(None, [])
    a = [v for k, v in pred.items() if k is not None]
    b = [v for k, v in ref.items() if k is not None]
    if len(p) != len(q) or sorted(map(len, a)) != sorted(map(len, b)):
        return 1
    # At a loop both donors coincide with the center and either order is allowed.
    if not perfect(p, q, fits) or not perfect(a, b, lambda u, v: perfect(u, v, fits)):
        return 2
    return 3


def bounds(pred, ref, subsets, observed, mapping):
    ids = list(ref)
    choices = list(pred)
    matrix = np.array(
        [[level(pred[q], ref[p]) for q in choices] for p in ids], dtype=np.int8
    ).reshape(len(ids), len(choices))
    for f, gate in (("initial", 2), ("requests", 3)):
        for p in observed[f]:
            if matrix[ids.index(p), choices.index(mapping[p])] < gate:
                raise ValueError("Actual assignment violates a necessary condition")
    results = {}
    for part, targets in subsets.items():
        take = [ids.index(i) for i in targets]
        chosen = {}
        for gate, k in enumerate(("count", "structure", "commands"), 1):
            pairs = maximum(matrix[take] >= gate)
            chosen[k] = [[targets[i], choices[j]] for i, j in pairs]
        totals = {k: len(v) for k, v in chosen.items()}
        totals.update(
            {
                f: len(set(targets).intersection(observed[f]))
                for f in ("initial", "stable", "requests", "passed")
            }
        )
        if not (
            len(take)
            >= totals["count"]
            >= totals["structure"]
            >= max(totals["initial"], totals["commands"])
            and totals["commands"] >= totals["requests"]
        ):
            raise ValueError("Invalid upper bound")
        results[part] = {"counts": totals, "witness": chosen}
    return results


def evaluate(ref, d, o, b, prior):
    truth = expected(*reference(ref))
    target = group(
        (a[0], z[0], kind, donor[0], v, l)
        for (a, z), (kind, donor, v, l) in truth.items()
    )
    subsets = {k: prior[k] for k in ("panels", "directed")}
    if sorted(target) != subsets["panels"]:
        raise ValueError("Changed panels")
    entries = d["entries"] + b["fresh"]
    out = {}
    cache = {}
    for s in ALL:
        out[s] = {}
        for arm in ARMS:
            j = (b if arm == "joint" else d)["runs"][s][arm]
            if j not in cache:
                e = entries[j]
                u = e["draft"]
                obj = d["drawings"][u]["geometry"]
                ops = expand(obj, e["rules"])
                pred = group(
                    (
                        r[1][0],
                        r[2][0],
                        r[0],
                        r[1][0],
                        r[3] if len(r) > 3 else None,
                        None,
                    )
                    for r in ops
                )
                trace = o["proofs"][u]["initial"]["correspondence"]
                mapping = {}
                for stitch, link in zip(obj["stitches"], trace, strict=True):
                    if link["gt"] is not None:
                        for a, t in zip(stitch[:2], link["gt"], strict=True):
                            if mapping.setdefault(t[0], a[0]) != a[0]:
                                raise ValueError("Different mapping")
                cache[j] = bounds(
                    pred, target, subsets, prior["results"][s][arm], mapping
                )
            out[s][arm] = cache[j]
    return out


def tables(rows, first):
    result = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed population")
        if not g:
            continue
        for part in ("panels", "directed"):
            for s in ALL:
                for k in ARMS:
                    group = [r["runs"][s][k][part]["counts"] for r in g]
                    total = {f: sum(row[f] for row in group) for f in group[0]}
                    result.append(
                        dict(
                            support=tag,
                            subset=part,
                            n=len(g),
                            seed=s,
                            reader=k,
                            target=sum(r[part] for r in g),
                            **total,
                        )
                    )
    return {"panelbound_scores.csv": result}


def run(root, paired, refs, first, published):
    private(root)
    names = {k: v for k, v in SOURCES.items() if k != "interval_verification"} | {
        "panel_stars_v2": "audit_panel_stars"
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["panel_stars_v2"][0]
    if not (
        hashes["panel_stars_v2"] == SEAL
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and all(
            meta["inputs"][k] == h for k, h in hashes.items() if k != "panel_stars_v2"
        )
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": hashes,
        "paired": meta["paired"],
        "refs": meta["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, o, b, prev = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(prev["input"][k] != h for k, h in ids.items() if k != "panel_stars_v2"):
            raise ValueError("Changed reference")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": evaluate(truth[i - 1], d, o, b, prev),
                "panels": len(prev["panels"]),
                "directed": len(prev["directed"]),
                "unseen": prev["unseen"],
                "novel": prev["novel"],
            }
        )
    out = root / "panel_limits"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
