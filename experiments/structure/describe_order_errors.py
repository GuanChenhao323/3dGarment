"""Classify the misses of the archived minimum-type witness without changing its map."""

import argparse
import json
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import order_command_distance as cost

SEALED = "4afc0a9fcc9cfd1547f52806c87c15cc28a950c6fb47cfaef61b89f826bdc3dd"
KINDS = ("seam_equal", "ease", "gather")


def describe(z, record, target):
    item = record["outputs"][z["mode"]]["items"][z["index"]]["plan"]
    a, b = [cost.core.policy(item, m)[1] for m in cost.core.READERS]
    m = {tuple(x): tuple(y) for x, y in z["map"]}
    if (
        len(set(m.values())) != len(m)
        or set(a) != set(b)
        or set(target[1]) != {m[x] for x in a}
    ):
        raise ValueError("Not a bijection")
    t = Counter()
    bad = []
    for u, (v, f, op) in sorted(a.items()):
        if u > v:
            continue
        y, flip, truth = target[1][m[u]]
        if (y, flip) != (m[v], f) or b[u][:2] != (v, f):
            raise ValueError("Flip or mate mismatch")
        k = truth[0]
        named = op[0]
        other = b[u][2][0]
        if not {k, named, other} <= set(KINDS):
            raise ValueError("Unknown kind")
        t[k, "total"] += 1
        if k in (named, other):
            t[k, "both" if k == named == other else "only_one"] += 1
        else:
            t[k, "miss"] += 1
            t[k, "same_" + named if named == other else "different"] += 1
            bad.append(list(u))
    if bad != z["bad"] or len(bad) != z["cost"]:
        raise ValueError("Wrong attribution")
    return t


def run(root, paired, refs, published):
    private(root)
    folder = root / "order_command_distance"
    pred = root / "degree_coverage/predict"
    cfg = read(folder / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["pred"] != cost.PRED
        or cfg["code"] != digest(Path(cost.__file__))
    ):
        raise ValueError("Unexpected sources")
    files = cost.index(folder, SEALED)
    drawings = cost.index(pred, cost.PRED)
    truth = cohort(paired, refs)
    data = []
    for i in range(1, 501):
        row = checked(folder, files, i)
        if not row["results"]:
            continue
        z = row["results"]["switch"]["kind"]
        ref = truth[i - 1]
        target = cost.annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        t = describe(z, checked(pred, drawings, i), target)
        if sum(t[k, "total"] for k in KINDS) != row["seams"]:
            raise ValueError("Incomplete seam denominator")
        data.append((row, t, z["cost"]))
    rows = []
    fields = (
        "total",
        "both",
        "only_one",
        "miss",
        "same_seam_equal",
        "same_ease",
        "same_gather",
        "different",
    )
    for tag, n in SUPPORT.items():
        sub = [(t, d) for r, t, d in data if tag == "all" or r[tag]]
        for k in KINDS:
            rows.append(
                {
                    "support": tag,
                    "n": n,
                    "matched_designs": len(sub),
                    "kind": k,
                    "min_errors_per_design": min(d for t, d in sub),
                    "max_errors_per_design": max(d for t, d in sub),
                    "affected": sum(t[k, "miss"] > 0 for t, d in sub),
                    **{j: sum(t[k, j] for t, d in sub) for j in fields},
                }
            )
    out = root / "order_types" / "all"
    name = "ordererrors_types.csv"
    f = out / name
    if not published:
        out.mkdir(exist_ok=True, parents=True)
        if not f.exists():
            with f.open("xb") as h:
                h.write(render(rows))
            record_json(
                out / "done.json",
                {"code": digest(Path(__file__)), "source": SEALED, "table": digest(f)},
            )
    if (
        read(out / "done.json")
        != {"code": digest(Path(__file__)), "source": SEALED, "table": digest(f)}
        or render(rows) != f.read_bytes()
        or published
        and f.read_bytes() != Path("reports", name).read_bytes()
    ):
        raise ValueError("Table drift")
    print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
