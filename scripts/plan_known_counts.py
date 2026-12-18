"""Privileged regional count interventions under the original fine image objective."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from audit_design_cues import CUES
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_caption_blocks import sparse
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from probe_design_cues import WIDTH, contributions, counts, parents
from propose_bundle_graphs import Search
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, vstack
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

GRADE = "37c02b91b29978021e029f1312cedd3219fff09e4c599bdf04d1bbd1fe99f7bc"
SPEC = Path("docs/known-counts.md")
PANEL = tuple(range(0, WIDTH, 4))
SEAM = tuple(i for i in range(WIDTH) if i % 4)
GROUPS = {"panels": PANEL, "seams": SEAM, "all": tuple(range(WIDTH))}
TESTS = {**{str(j): (j,) for j in range(WIDTH)}, **GROUPS}


class Constrained(Search):
    def __init__(self, vocab):
        super().__init__(list(vocab), list(vocab.values()))
        self.table = vocab
        mat = np.zeros((WIDTH, len(self.ind)))
        for a, (k, opts) in zip(self.offsets[:-1], vocab.items(), strict=True):
            for i, v in enumerate(opts):
                for j, m in contributions(k, v):
                    mat[j, a + i] = m
        self.measure = csc_matrix(mat)
        self.system = {}

    def fixed(self, objective, ids, truth):
        cost, broad = objective
        if ids not in self.system:
            self.system[ids] = vstack([self.A, self.measure[list(ids)]], format="csc")
        mat = self.system[ids]
        rhs = np.asarray(truth)[list(ids)]
        lo = np.r_[self.lo, rhs]
        hi = np.r_[self.hi, rhs]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat, lo, hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if sol.status in (1, 2):
            return {"failure": "limit" if sol.status == 1 else "infeasible"}
        if not sol.success:
            raise ValueError(sol.message)
        x = np.rint(sol.x)
        val = mat @ x
        if np.any(val < lo) or np.any(val > hi) or abs(cost @ x - sol.fun) > 1.0e-5:
            raise ValueError("Inconsistent optimizer")
        try:
            z = self.unpack(np.flatnonzero(x), cost, broad)
        except ValueError as e:
            if str(e) not in ("Too many actions", "Too many open seams"):
                raise
            return {"failure": "compile"}
        measured = counts(sparse(self.table, z))
        if any(measured[j] != truth[j] for j in ids):
            raise ValueError("Missed requested count")
        return z


def score(v, t, actions):
    z = tally(v, t, actions)
    return {m: z[m] for m in (*METRICS, "changed")}


def perform(model, src, graded, t):
    truth = graded["truth"]
    j = src["plans"]["joint"]
    start = counts(sparse(model.table, j))
    obj = model.costs(src["joint"])
    initial = model.unpack(model.offsets[:-1] + j["picks"], *obj)
    if (
        initial["actions"] != j["actions"]
        or abs(initial["fine"] - j["regret"]) > 1.0e-5
    ):
        raise ValueError("Stale Joint score")
    outcomes = {"joint": score(initial, t, j["actions"])}
    assignments = {}
    for k, ids in TESTS.items():
        if all(start[h] == truth[h] for h in ids):
            outcomes[k] = outcomes["joint"]
            continue
        plan = model.fixed(obj, ids, truth)
        if "actions" in plan and plan["fine"] + 1.0e-5 < initial["fine"]:
            raise ValueError("Lower cost under restriction")
        assignments[k] = plan
        outcomes[k] = score(plan, t, j["actions"])
    if outcomes["joint"]["incidence"] > graded["any_graph"]:
        raise ValueError("Incorrect baseline")
    return dict(
        assignments=assignments,
        outcomes=outcomes,
        **{k: graded[k] for k in ("excluded", "tag", "available", "any_graph")},
    )


def sources(root):
    p, _, f, _, vocab, _, _ = parents(root)
    q = root / "design_cue_grade"
    m, g = inputs(q, "all", "audit_design_cues")
    u = root / "design_cues"
    _, h = inputs(u, "all", "probe_design_cues")
    if not (
        m["plans"] == digest(u / "all/done.json") == CUES
        and digest(q / "all/done.json") == GRADE
    ):
        raise ValueError("Wrong sources")
    return p, q, u, m, f, g, h, vocab


def run(root, paired, refs, first, replay):
    private(root)
    p, q, u, m, f, g, h, vocab = sources(root)
    out = root / "known_counts"
    if (
        m["refs"] != digest(refs)
        or digest(paired / "paired.json")
        != inputs(p, "all", "plan_silent_caption")[0]["paired"]
    ):
        raise ValueError("Wrong validation")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "audit_design_cues",
                    "probe_design_cues",
                    "plan_caption_blocks",
                    "grade_conditional_links",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                )
            ),
        },
        "grade": GRADE,
        "refs": digest(refs),
        "spec": digest(SPEC),
    }
    if replay:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed diagnostic")
    model = Constrained(vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src = checked(p, f, i)
        grade = checked(q, g, i)
        cue = checked(u, h, i)
        if grade["input"][0] != h[name] or cue["input"][0] != f[name]:
            raise ValueError("Stale record")
        t = structure(json.loads(truth[i - 1]["geometry_text"]))
        r = dict(
            rank=i, input=[f[name], g[name], h[name]], **perform(model, src, grade, t)
        )
        if replay and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Reoptimization changed")
        rows.append(r)
    if not replay:
        seal(out, meta, rows, first)
    print(
        sum(len(r["assignments"]) for r in rows),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
