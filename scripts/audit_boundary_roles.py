"""Can any label assignment realize a fixed named boundary and stitching?"""

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from boundary_bundles import encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_boundary_roles import SOURCES, SUPPORT
from marginal_draw import seal
from plan_boundary_roles import RoleSearch
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from scipy.optimize import Bounds, LinearConstraint, milp
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact

SPEC = Path("docs/boundary-role-support.md")


def code(a, b, entry):
    kind, donor, _, _ = entry
    if donor not in (a, b):
        raise ValueError("Bad donor")
    if kind == "seam_equal":
        return 0
    return {"ease": 1, "gather": 3}[kind] + int(donor == b)


def required(obj, truth):
    masks = encode({"panels": obj["panels"], "stitches": structure(obj)[1]})
    edge = {}
    for (a, b), v in truth.items():
        edge[a] = code(a, b, v)
        edge[b] = code(b, a, v)
    labels = {}
    for key, choice in masks.items():
        if len(key) == 1:
            labels[key] = tuple(edge[key[0], j] for j, t in enumerate(choice) if t)
        else:
            labels[key] = tuple(edge[key[f // 2], (i, j)[f // 2]] for i, j, f in choice)
    if sum(len(v) for k, v in labels.items() if len(k) == 2) != len(truth):
        raise ValueError("Different target")
    return masks, labels


class Fixed:
    def __init__(self, keys, vocab, menu):
        self.s = RoleSearch(keys, vocab, menu)
        self.keys = keys
        self.options = {
            k: {compact(v): j for j, v in enumerate(vs)}
            for k, vs in zip(keys, vocab, strict=True)
        }
        self.index = defaultdict(dict)
        for j, (p, t, _, _) in enumerate(menu):
            if tuple(t) in self.index[p]:
                raise ValueError("Duplicate")
            self.index[p][tuple(t)] = j
        self.cache = {}

    def feasible(self, picks):
        key = tuple(picks)
        if key not in self.cache:
            self.cache[key] = self.solve(picks)
        return self.cache[key]

    def solve(self, picks):
        if len(picks) != len(self.keys):
            raise ValueError("Incomplete structure")
        cols = []
        for g, j in enumerate(picks):
            if j < 0 or j >= len(self.options[self.keys[g]]):
                raise ValueError("Changed choice")
            cols.extend(self.index[self.s.starts[g] + j].values())
        mat = self.s.A[:, cols]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            result = milp(
                np.zeros(len(cols)),
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat, self.s.lo, self.s.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if result.status == 2:
            return "impossible"
        if result.status == 1:
            return "limit"
        if not result.success:
            raise RuntimeError(result.message)
        ids = np.array(cols)[np.flatnonzero(np.rint(result.x))]
        cost = np.zeros(len(self.s.menu))
        witness = self.s.describe(ids, cost, cost)
        if witness["picks"] != picks or witness["conflicts"]:
            raise ValueError("Wrong witness")
        return "possible"

    def target(self, truth, masks, labels):
        supported = {
            k: all(
                key in self.options and compact(v) in self.options[key]
                for key, v in masks.items()
                if len(key) == k
            )
            for k in (1, 2)
        }
        stats = {
            "masks": int(supported[1]),
            "bundles": int(supported[2]),
            "structure": int(all(supported.values())),
            "panel_roles": 0,
            "link_roles": 0,
            "exact_roles": 0,
            "amounts": 0,
        }
        if not stats["structure"]:
            return dict(**stats, status="outside")
        picks = []
        chosen = []
        found = {1: True, 2: True}
        amounts = True
        for g, key in enumerate(self.keys):
            j = self.options[key][compact(masks.get(key, ()))]
            picks.append(j)
            idx = self.index[self.s.starts[g] + j].get(labels.get(key, ()))
            if idx is None:
                found[len(key)] = False
                continue
            chosen.append(idx)
            if len(key) == 1 or j == 0:
                continue
            _, roles, logs, _ = self.s.menu[idx]
            for (i, jj, flag), c, log in zip(masks[key], roles, logs, strict=True):
                a, b = (key[0], i), (key[1], jj)
                if flag >= 2:
                    a, b = b, a
                kind, donor, val, length = truth[pair(a, b)]
                pred = emit((c, log), 0)
                if pred:
                    k, r, t = pred
                    op = [k, (a, b)[r], (b, a)[r], t]
                else:
                    op = ["seam_equal", a, b]
                hits = agreement(kind, val, length, op, donor)
                if not hits.get("side"):
                    raise ValueError("Inconsistent donor")
                amounts = amounts and bool(hits.get("three"))
        exact = all(found.values())
        stats.update(
            panel_roles=int(found[1]),
            link_roles=int(found[2]),
            exact_roles=int(exact),
            amounts=int(exact and amounts),
        )
        if exact:
            zero = np.zeros(len(self.s.menu))
            if self.s.describe(np.asarray(chosen), zero, zero)["conflicts"]:
                raise ValueError("Wrong labels")
            status = "possible"
        else:
            status = self.feasible(picks)
        return dict(**stats, status=status)


def examine(s, pred, grade, target):
    soft, hard = pred
    if "actions" not in soft:
        status = "failed"
    elif not soft["conflicts"] or hard.get("picks") == soft["picks"]:
        status = "possible"
    else:
        status = s.feasible(soft["picks"])
    if status == "impossible" and not grade["named"] and "actions" in hard:
        raise ValueError("Missed witness")
    return {
        "target": s.target(*target),
        "status": status,
        "changed": grade["named"],
        "conflict": grade["affected"],
    }


def tables(rows):
    targets = []
    changes = []
    for support, n in SUPPORT.items():
        g = [r for r in rows if support == "all" or r[support]]
        if len(g) != n:
            raise ValueError("Cohort mismatch")
        for m in SOURCES:
            a = [r[m] for r in g]
            info = {"support": support, "method": m, "n": n}
            targets.append(
                {
                    **info,
                    **{
                        k: sum(r["target"][k] for r in a)
                        for k in a[0]["target"]
                        if k != "status"
                    },
                    **{
                        k: sum(r["target"]["status"] == k for r in a)
                        for k in ("possible", "impossible", "limit", "outside")
                    },
                }
            )
            for status in ("possible", "impossible", "limit", "failed"):
                b = [r for r in a if r["status"] == status]
                changes.append(
                    dict(
                        **info,
                        status=status,
                        plans=len(b),
                        conflicts=sum(r["conflict"] for r in b),
                        changed=sum(r["changed"] for r in b),
                        **{
                            k + "_" + tag: sum(r["delta"][k] == v for r in b)
                            for k in ("incidence", "exact", "full_rule")
                            for tag, v in (("gain", 1), ("loss", -1))
                        },
                    )
                )
    return {"role_space_targets.csv": targets, "role_space_choices.csv": changes}


def run(root, paired, refs, first, published):
    private(root)
    p = root / "boundary_role_plans"
    q = root / "boundary_role_grade"
    out = root / "boundary_role_support"
    f = root / "boundary_role_fit/all/done.json"
    plan, pf = inputs(p, "all", "plan_boundary_roles")
    grade, gf = inputs(q, "all", "grade_boundary_roles")
    if not (
        plan["fit"] == digest(f)
        and plan["paired"] == digest(paired / "paired.json")
        and grade["plans"] == digest(p / "all/done.json")
        and grade["refs"] == digest(refs)
    ):
        raise ValueError("Different cohort")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **grade["helpers"],
            **signature(
                (
                    "grade_boundary_roles",
                    "boundary_bundles",
                    "stitch_topology",
                    "read_bundle_roles",
                )
            ),
        },
        "plans": grade["plans"],
        "grades": digest(q / "all/done.json"),
        "spec": digest(SPEC),
    }
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Stale diagnostic")
    fit = read(f)
    solvers = {
        m: Fixed(list(map(tuple, fit["keys"])), fit["vocab"], fit["menus"][m])
        for m in SOURCES
    }
    refs = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        v = checked(p, pf, i)
        w = checked(q, gf, i)
        if w["input"][0] != pf[name]:
            raise ValueError("Mismatched records")
        obj = json.loads(refs[i - 1]["geometry_text"])
        truth = expected(*reference(refs[i - 1]))
        target = (truth, *required(obj, truth))
        r = {
            "rank": i,
            "input": [pf[name], gf[name]],
            "novel": w["novel"],
            "unseen": w["unseen"],
        }
        for m, s in solvers.items():
            pair_names = (m + "_loose", m)
            r[m] = examine(
                s, [v["plans"][k] for k in pair_names], w["changes"][m], target
            )
            a, b = [w["scores"][k] for k in pair_names]
            r[m]["delta"] = {
                k: b[k] - a[k] for k in ("incidence", "exact", "full_rule")
            }
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed diagnosis")
        rows.append(r)
    data = {} if first else tables(rows)
    if published:
        for k, v in data.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Table mismatch")
        print("Verified support, witnesses and both tables")
        return
    seal(out, meta, rows, first, data)
    for k in data:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
