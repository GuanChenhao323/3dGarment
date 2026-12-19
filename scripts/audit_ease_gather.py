"""Test the effects of swapped permissions without changing the generated drawings."""

import argparse
from math import isclose
from pathlib import Path

from audit_panel_stars import ALL, resolve
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/ease-gather-confusion.md")
PRIOR = "b797c3539d0ce885fac42c075366707054a2f68cfc1d5fdb89f7401ea4de007f"
TYPES = ("ease", "gather")


def bounds(kind, v, y, reverse=False):
    if y <= 0 or v < 1 or kind not in TYPES:
        raise ValueError("Bad permission")
    if reverse:
        return max(0, y / v - 3), (y if kind == "ease" else y / v) + 3
    return max(0, (1 if kind == "ease" else v) * (y - 3)), v * (y + 3)


def compare(a, b):
    diff = max(a[0], b[0]) - min(a[1], b[1])
    shared = max(-diff, 0)
    return {
        "disjoint": diff > 1e-8,
        "gap": diff > 3 + 1e-8,
        "reference_extra": a[1] - a[0] - shared > 3 + 1e-8,
        "prediction_extra": b[1] - b[0] - shared > 3 + 1e-8,
    }


def select(panels):
    return {
        p: e[0][0]
        for p, v in panels.items()
        if len(e := v["errors"]) == 1 and set(e[0]) == set(TYPES)
    }


def measure(q, a, b, y):
    kind, pred = a[0], b[0]
    if {kind, pred} != set(TYPES):
        raise ValueError("Unexpected confusion")
    flip = tuple(a[1]) != tuple(b[1])
    u, v = [op[3] + int(op[0] == "ease") for op in (a, b)]
    values = compare(bounds(kind, u, y), bounds(pred, v, y, flip))
    x, z = [q.edge(tuple(edge)).length() for edge in a[1:3]]
    ref, own = [residual(q, op) <= 3 for op in (a, b)]
    for ok, (lo, hi) in [(ref, bounds(kind, u, z)), (own, bounds(pred, v, z, flip))]:
        if ok != (lo <= x <= hi) and min(abs(lo - x), abs(hi - x)) > 1e-8:
            raise ValueError("Scalar mismatch")
    return dict(
        **values,
        reverse=flip,
        at_boundary=abs((v if pred == "gather" else u) - 1.1) <= 1e-6,
        near=all(abs(t - 1.1) * y / t <= 3 for t in (u, v)),
        both=ref and own,
        neither=not ref and not own,
        only_reference=ref and not own,
        only_prediction=own and not ref,
        priority=values["disjoint"] or (own and not ref),
    )


def evaluate(truth, d, o, panels, panels_seed):
    selected = select(panels)
    result = {"panels": selected, "seams": {}}
    if not selected:
        return result
    entry = d["entries"][d["runs"][panels_seed]["original"]]
    u = entry["draft"]
    obj = d["drawings"][u]["geometry"]
    initial = o["proofs"][u]["initial"]
    final = resolve(o["proofs"][u]["final"], d["runs"][panels_seed]["original"])
    q = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    oracle = {pair(*op[1:3]): (i, op) for i, op in enumerate(initial["ops"])}
    seen = set()
    for i, (s, b, pre, post) in enumerate(
        zip(
            obj["stitches"],
            expand(obj, entry["rules"]),
            initial["correspondence"],
            final["rematch"]["correspondence"],
            strict=True,
        )
    ):
        if pre["gt"] is None:
            continue
        ga, gb = pre["gt"]
        active = {ga[0], gb[0]} & selected.keys()
        if not active:
            continue
        kind, donor, val, length = truth[pair(ga, gb)]
        if pre["gt"] != post["gt"] or i != pre["stitch"] or i != post["stitch"]:
            raise ValueError("Unstable match")
        if kind == b[0]:
            continue
        j, a = oracle[pair(*s[:2])]
        if not (
            kind == a[0]
            and all(selected[p] == kind for p in active)
            and tuple(a[1]) == tuple(s[int(tuple(ga) != donor)])
            and isclose(val, a[3], abs_tol=1e-7)
        ):
            raise ValueError("Wrong address or request")
        seen.update(active)
        metrics = measure(q, a, b, length)
        if (j in final["over"]) != (metrics["neither"] or metrics["only_prediction"]):
            raise ValueError("Changed reference residual")
        result["seams"][str(i)] = dict(truth=kind, **metrics)
    if seen != set(selected):
        raise ValueError("Unaccounted panel")
    return result


FIELDS = [
    "disjoint",
    "gap",
    "reference_extra",
    "prediction_extra",
    "reverse",
    "at_boundary",
    "near",
    "both",
    "neither",
    "only_reference",
    "only_prediction",
    "priority",
]


def tables(rows, first):
    scores = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        if not g:
            continue
        for seed in ALL:
            runs = [r["runs"][seed] for r in g]
            for k in TYPES:
                panel_counts = [list(r["panels"].values()).count(k) for r in runs]
                seams = [
                    x for r in runs for x in r["seams"].values() if x["truth"] == k
                ]
                scores.append(
                    dict(
                        support=tag,
                        seed=seed,
                        truth=k,
                        n=len(g),
                        designs=sum(c > 0 for c in panel_counts),
                        panels=sum(panel_counts),
                        seams=len(seams),
                        **{k: sum(x[k] for x in seams) for k in FIELDS},
                    )
                )
    return {"easeflip_scores.csv": scores}


def run(root, paired, refs, first, published):
    private(root)
    names = {
        "forest_patterns": "draw_forest_programs",
        "forest_verification": "grade_forest_programs",
        "panel_kind_errors": "audit_panel_kind_errors",
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["panel_kind_errors"][0]
    if not (
        hashes["panel_kind_errors"] == PRIOR
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and all(meta["inputs"][k] == hashes[k] for k in list(names)[:2])
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "audit_panel_stars",
                "free_boundary_lengths",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
                "repair_rectangular_panels",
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
        d, o, prev = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(prev["input"][k] != ids[k] for k in list(names)[:2]):
            raise ValueError("Changed inputs")
        target = expected(*reference(truth[i - 1]))
        runs = {s: evaluate(target, d, o, prev["runs"][s], s) for s in ALL}
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": runs,
                "unseen": prev["unseen"],
                "novel": prev["novel"],
            }
        )
    out = root / "ease_gather"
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
