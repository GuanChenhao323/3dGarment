"""Bound all matching signed orders with one extra design against free competitors."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from audit_option_distance import choices
from audit_ordered_instructions import annotated, rings
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_edge_budgets import hidden
from grade_borrow_options import PRED
from option_distance import Model, prepare
from option_sources import columns, demand
from ordered_dictionary import Library
from plan_conditional_links import private
from predict_borrow_options import NEIGHBORS
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csc_matrix
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

GRADE = "cd98ad73564546f276c2161c0a6c8a93eb3832669fc3a246f8d83c3e11d71d81"
SPEC = Path("docs/borrow-obstruction.md")
MODES = ("mean", "visual", "frequency", "flex")


class Problem:
    def __init__(self, model, truth, menu, bank):
        self.model, self.truth, self.menu, self.bank = model, truth, menu, bank
        s = model.lib.dec
        need, const, mat = demand(model, menu)
        support = bank[:, s.groups[need]] == need
        self.a = bmat(
            [
                [model.a, None],
                [mat, -csc_matrix(support.T, dtype=float)],
                [None, csc_matrix(np.ones((1, len(bank))))],
            ],
            format="csc",
        )
        self.lo = np.r_[model.lo, np.full(len(need), -np.inf), 1.0]
        self.hi = np.r_[model.hi, -const, 1.0]

    def maximize(self, adv):
        m = self.model
        s = m.lib.dec
        absent = s.offsets[:-1]
        bias = adv[absent].sum()
        delta = adv[m.cols] - adv[absent[s.groups[m.cols]]]
        cost = np.r_[-delta, np.zeros(len(self.bank))]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            res = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.a, self.lo, self.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "time_limit": 45.0},
            )
        if not res.success or abs(res.mip_dual_bound - res.fun) > 1e-6:
            raise RuntimeError(res.message)
        x = np.rint(res.x).astype(int)
        z = self.a @ x
        if (
            not np.allclose(x, res.x, atol=1e-6)
            or np.any(z < self.lo)
            or np.any(z > self.hi)
        ):
            raise ValueError("Bad assignment")
        assign = {u: v for u, opts in m.x.items() for v, j in opts.items() if x[j]}
        picks = [a for j, a in m.y.items() if x[j]]
        witness = m.lib.materialize(assign, picks, self.truth, "sewn", 1)
        full = columns(s, witness)
        value = float(adv[full].sum())
        source = int(np.argmax(x[len(m.cols) :]))
        if (
            abs(value - (bias - res.fun)) > 1e-6
            or not (self.menu[full] | (full == self.bank[source])).all()
        ):
            raise ValueError("Score or source mismatch")
        upper = float(bias - res.mip_dual_bound + 1e-5)
        return {
            "source_position": source,
            "witness": witness,
            "achieved": value,
            "upper": upper,
            "excluded": int(upper < -1e-4),
        }


def audit(lib, z, bank, pool, pred, ref):
    s = lib.dec
    menu = choices(s, pool)
    q = np.exp(-s.costs(z)[0])
    q = q / np.add.reduceat(q, s.offsets[:-1])[s.groups]
    f = np.bincount(bank.flatten(), minlength=len(q)) / len(bank)
    mean = (q + f) * 0.5
    free = [s.offsets[:-1] + p["picks"] for p in pool["candidates"]]
    closed = pred["plans"]["closed"]
    base = s.offsets[:-1] + closed["picks"]
    for opt in [*free, base]:
        if not menu[opt].all() or mean[opt].sum() > closed["agreement"] + 1e-6:
            raise ValueError("Wrong free candidate")
    if abs(mean[base].sum() - closed["agreement"]) > 1e-6 or closed["extra"]:
        raise ValueError("Wrong closed score")
    for k in ("one", "visual", "many"):
        v = pred["plans"][k]
        t = s.offsets[:-1] + v["picks"]
        if abs((q if k == "visual" else mean)[t].sum() - v["agreement"]) > 1e-6:
            raise ValueError("Different blind score")
    if not any(np.array_equal(t, base) for t in free):
        free.append(base)
    tgt = annotated(
        structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
    )
    problem = Problem(
        Model(lib, prepare(lib, tgt), 1),
        (rings(tgt, False), rings(tgt, True)),
        menu,
        bank,
    )
    report = {}
    for k, w in zip(MODES[:-1], (mean, q, f), strict=True):
        r = base if k == "mean" else max(free, key=lambda u: w[u].sum())
        report[k] = problem.maximize(w - w[r[s.groups]])
    checks = [
        problem.maximize(np.maximum(q - q[r[s.groups]], f - f[r[s.groups]]))
        for r in free
    ]
    report["flex"] = min(checks, key=lambda v: v["upper"])
    if report["flex"]["achieved"] + 1e-6 < max(
        report[k]["achieved"] for k in MODES[:-1]
    ):
        raise ValueError("Inconsistent relaxation")
    return {
        "results": report,
        "flex": checks,
        "competitors": [(r - s.offsets[:-1]).tolist() for r in free],
    }


def tables(rows):
    counts = []
    for tag, n in (("all", 85), ("unseen", 28), ("novel", 9)):
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Wrong support")
        for m in MODES:
            values = [r["results"][m] for r in g]
            gaps = [-v["upper"] for v in values if v["excluded"]]
            counts.append(
                {
                    "support": tag,
                    "measure": m,
                    "n": n,
                    "excluded": len(gaps),
                    "not_excluded": n - len(gaps),
                    "min_margin_micro": int(1e6 * min(gaps, default=0)),
                }
            )
    return {"borrowbound_counts.csv": counts}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, refs, published):
    private(root)
    sources = {
        "edge_budget_plans": ("rank_edge_budgets", PLANS),
        "port_components": ("draw_port_components", NEIGHBORS),
        "borrow_options": ("predict_borrow_options", PRED),
        "borrow_options_grade": ("grade_borrow_options", GRADE),
    }
    files = {}
    helpers = {}
    for k, (script, sha) in sources.items():
        m, files[k] = inputs(root / k, "all", script)
        if digest(root / k / "all/done.json") != sha:
            raise ValueError("Source mismatch")
        helpers.update(m["helpers"])
    fit = root / "typed_fit/all/done.json"
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if (
        digest(fit) != ORIGINAL
        or cfg["paired"] != digest(paired / "paired.json")
        or digest(refs) != read(root / "seam_mass_grade/protocol.json")["refs"]
    ):
        raise ValueError("Inputs")
    ks, vs, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([ks, vs]) != compact([keys, vocab]):
        raise ValueError("Dictionary")
    # named_keys checks tuple membership. Use the tuple-valued training
    # vocabulary after checking its serialized identity against the fit.
    lib = Library(Search(ks, vs), read(fit)["bank"])
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PLANS, NEIGHBORS, PRED, GRADE, ORIGINAL],
        "helpers": {
            **helpers,
            **signature(
                (
                    "grade_borrow_options",
                    "predict_borrow_options",
                    "option_distance",
                    "option_sources",
                    "direct_gather_mode",
                )
            ),
        },
    }
    out = root / "borrow_obstruction"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Stale grades")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    truth = cohort(paired, refs)
    eligible = {}
    for i in range(1, 501):
        grade = checked(root / "borrow_options_grade", files["borrow_options_grade"], i)
        if grade["missing"] and grade["scores"]["one"]["available"]:
            eligible[i] = grade
    for first in [False] if published else [True, False]:
        rows = []
        saved = {}
        part = "first" if first else "all"
        for i in list(eligible)[:2] if first else eligible:
            g = eligible[i]
            p, n, v = [checked(root / k, files[k], i) for k in list(sources)[:3]]
            key = f"case_{i:03d}.json"
            hashes = [f[key] for f in files.values()]
            if g["input"][0] != hashes[2] or v["input"][:2] != hashes[:2]:
                raise ValueError("Image pairing")
            item = audit(lib, z[i - 1], y.numpy()[n["neighbors"]], p, v, truth[i - 1])
            if any(
                g["scores"][k]["oriented"] and item["results"][m]["excluded"]
                for k, m in (
                    ("one", "mean"),
                    ("one", "flex"),
                    ("visual", "visual"),
                    ("visual", "flex"),
                )
            ):
                raise ValueError("Excluded correct prediction")
            row = json.loads(
                compact(
                    {
                        "rank": i,
                        "input": hashes,
                        "source": digest(out / "protocol.json"),
                        "unseen": g["unseen"],
                        "novel": g["novel"],
                        **item,
                    }
                )
            )
            if published:
                if checked(out, idx, i) != row:
                    raise ValueError("Audit drift")
            else:
                record_json(out / key, row)
                saved[key] = digest(out / key)
            rows.append(row)
        t = {} if first else tables(rows)
        if published:
            for k, v in t.items():
                if (
                    not render(v)
                    == (Path("reports") / k).read_bytes()
                    == (out / "all" / k).read_bytes()
                ):
                    raise ValueError("Changed outcomes")
            print("Replayed all 85 score bounds")
            return
        finish(out, part, saved, t)
        for k in t:
            print(k, digest(out / part / k))
        print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
