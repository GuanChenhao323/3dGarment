"""Separate graph changes from command recovery on identical development inputs."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from check_port_invariance import DRAW
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest
from report_assignment_prior import save
from score_anonymous_beam import shape
from score_coupled_images import cohort
from stitch_topology import structure

GRADE = "3d7710e5921f5381dd48cbf626c57e9497bc8f23e142de5ce637c4517ad46dbf"


def trace(old, z, order):
    return {
        "unsigned": order,
        "signed": z["oriented"],
        "graph_new": int(z["incidence"] and not old["incidence"]),
        "graph_new_order": int(z["oriented"] and not old["incidence"]),
        "graph_new_type": int(z["kind"] and not old["incidence"]),
        "graph_new_full": int(z["full"] and not old["incidence"]),
        "graph_lost": int(old["incidence"] and not z["incidence"]),
        "graph_lost_full": int(old["full"] and not z["incidence"]),
        "shared_graph_gain": int(z["full"] and not old["full"] and old["incidence"]),
        "shared_graph_loss": int(old["full"] and not z["full"] and z["incidence"]),
        "first_count": 1 - z["both"],
        "first_pair": z["both"] - z["incidence"],
        "first_order": z["incidence"] - order,
        "first_flip": order - z["oriented"],
        "first_type": z["oriented"] - z["kind"],
        "first_donor": z["kind"] - z["donor"],
        "first_amount": z["donor"] - z["full"],
        "pass": z["full"],
    }


def run(root, paired, refs, published):
    private(root)
    folder = root / "port_price_grade"
    plans = root / "port_price_draw"
    m, idx = inputs(folder, "all", "grade_port_prices")
    _, files = inputs(plans, "all", "plan_port_prices")
    if not (
        digest(folder / "all/done.json") == GRADE
        and digest(plans / "all/done.json") == DRAW
        and digest(paired / "paired.json") == m["paired"]
        and digest(refs) == m["refs"]
    ):
        raise ValueError("Study")
    truth = cohort(paired, refs)
    rows = []
    for i in range(1, 501):
        r = checked(folder, idx, i)
        p = checked(plans, files, i)
        if r["input"]["port_price_draw"] != files[f"case_{i:03d}.json"]:
            raise ValueError("Pair")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        old = r["scores"]["base_typed"]
        stats = {}
        for k, z in r["scores"].items():
            v = levels(shape(p["plans"][k]["actions"]), target)
            if any(v[name] != z[name] for name in ("incidence", "oriented", "exact")):
                raise ValueError("Order drift")
            t = trace(old, z, v["sewn_order"])
            if (
                min(t.values()) < 0
                or sum(x for a, x in t.items() if a.startswith("first_")) + z["full"]
                != 1
            ):
                raise ValueError("Bad partition")
            stats[k] = t
        rows.append({**r, "transitions": stats})
    table = []
    for group, n in SUPPORT.items():
        g = [r for r in rows if group == "all" or r[group]]
        if len(g) != n:
            raise ValueError("Population")
        for k in g[0]["scores"]:
            records = [r["transitions"][k] for r in g]
            table.append(
                {
                    "support": group,
                    "method": k,
                    "n": n,
                    **{a: sum(t[a] for t in records) for a in records[0]},
                }
            )
    save(folder / "all", {"price_stages.csv": table}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
