"""Cross the panel and pair logits of frozen visual predictors without seeing labels."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from decode_quadrant_plans import evidence
from draw_port_stream import checked
from factor_crossings import menu
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

PRIOR = "64523e77bd61435ba70d0f2e5808a28819e984908e6329386b85f1104c83c07e"
SPEC = Path("docs/panel-score-exchange.md")
MIX = {
    "degree_panels": ("degree", "flat"),
    "degree_links": ("flat", "degree"),
    "random_panels": ("random", "flat"),
    "random_links": ("flat", "random"),
}


def crossed(dec, z, method):
    a, b = MIX[method]
    u = np.asarray(z[a], float)
    v = np.asarray(z[b], float)
    if (
        u.shape != dec.is_panel.shape
        or v.shape != u.shape
        or not np.isfinite([u, v]).all()
    ):
        raise ValueError("Changed score dimensions or values")
    return np.where(dec.is_panel, u, v)


def verify(dec, z, p):
    evidence(dec, z, p)
    if "actions" not in p:
        if p.get("failure") not in (
            "infeasible",
            "node_limit",
            "Too many actions",
            "Too many open seams",
        ):
            raise ValueError("Unexpected failure")
        return
    ids = dec.offsets[:-1] + np.asarray(p["picks"])
    replay = dec.unpack(ids, *dec.costs(z))
    if replay["actions"] != p["actions"]:
        raise ValueError("Changed plan")


def run(root, first):
    private(root)
    src = root / "hierarchy_plans"
    meta, idx = inputs(src, "all", "plan_panel_hierarchy")
    if digest(src / "all/done.json") != PRIOR or meta["fit"] != digest(
        root / "hierarchy_fit/all/done.json"
    ):
        raise ValueError("Stale input")
    d, _, _ = menu(root)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **meta["helpers"],
            **signature(("plan_panel_hierarchy", "propose_bundle_graphs")),
        },
        "pred": PRIOR,
        "spec": digest(SPEC),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        rec = checked(src, idx, i)
        z = rec["logits"]
        for k in ("flat", "degree", "random"):
            verify(d, np.array(z[k]), rec["plans"][k])
        plans = {}
        for k in MIX:
            w = crossed(d, z, k)
            plans[k] = d.decode(w)["joint"]
            verify(d, w, plans[k])
        rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "plans": plans})
        if i % 100 == 0:
            print("decoded", i, flush=True)
    seal(root / "hierarchy_exchange", stamp, rows, first)
    print("compiled", {k: sum("actions" in r["plans"][k] for r in rows) for k in MIX})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
