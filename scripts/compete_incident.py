"""Compare the cheapest correct anonymous graph to a frozen feasible rival."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from anonymous_cover import Rows, bind, check
from check_plan_evidence import render
from check_slot_incidence import signature_key
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from incident_groups import Context
from incident_votes import BASE
from measure_recombination import menus
from plan_conditional_links import private
from predict_incident import archived
from predict_stitch_program import digest, record_json
from profile_conditioning import profile
from propose_bundle_graphs import Search
from scipy.optimize import Bounds, LinearConstraint, milp
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_incident import READOUTS, Fields

from sewable.gen.stitch_program import compact

GROUPS = "f5eba4c33ddc1b242a00db9fec03b883b96c817e33008454d2e8dc3e4f78b950"
EPS = 1e-4


class Catalog(Context):
    def __init__(self, m):
        keys = list(map(tuple, m["keys"]))
        vocab = [
            [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
            for k, choices in zip(keys, m["vocab"], strict=True)
        ]
        self.s = s = Search(keys, vocab)
        self.code = np.where(s.is_panel, s.ind, s.classes)
        self.patterns = [(np.asarray(ix), np.asarray(a)) for ix, a in m["dict"]]
        panels = [k[0] for k in keys if len(k) == 1]
        self.indices = []
        self.n = 0
        for (ix, a), p in zip(self.patterns, panels, strict=True):
            if list(ix) != [i for i, k in enumerate(keys) if p in k] or a.shape[
                1
            ] != len(ix):
                raise ValueError("Changed fields")
            self.indices.append({tuple(r): self.n + j for j, r in enumerate(a)})
            self.n += len(a)

    def locations(self, ids):
        values = self.code[ids]
        return np.array(
            [
                lookup[tuple(values[ix])]
                for lookup, (ix, _) in zip(self.indices, self.patterns, strict=True)
            ]
        )

    def system(self, keep, target=None):
        s = self.s
        model = s if target is None else profile(s, signature_key(target))
        rows = Rows(len(keep)) if target is None else bind(s, keep, target, False)
        if rows is None:
            return None
        # Build the mapping between catalog scores and auxiliary choice variables.
        start = rows.n
        if not self.attach(rows, keep):
            return None
        g = s.groups[keep]
        z = self.code[keep]
        mapping = []
        for lookup, (ix, a) in zip(self.indices, self.patterns, strict=True):
            ok = np.ones(len(a), dtype=bool)
            for j, k in enumerate(ix):
                ok &= np.isin(a[:, j], z[g == k])
            mapping.extend(lookup[tuple(v)] for v in a[ok])
        if len(mapping) + start != rows.n:
            raise ValueError("Different auxiliary variables")
        mat, lo, hi = rows.stack(model.A[:, keep], model.lo, model.hi)
        return mat, lo, hi, np.array(mapping)


def optimize(sys, objective, allow_missing=False):
    a, lo, hi = sys[:3]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            objective,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return "limit"
    if sol.status == 2 and allow_missing:
        return "infeasible"
    if not sol.success:
        raise ValueError(sol.message)
    x = np.rint(sol.x)
    loss = float(objective @ x)
    dual = float(sol.mip_dual_bound)
    if (
        not np.isfinite([loss, dual]).all()
        or abs(loss - dual) > 1e-5
        or abs(loss - sol.fun) > 1e-5
        or np.any(a @ x < lo)
        or np.any(a @ x > hi)
        or not np.isin(x, [0, 1]).all()
    ):
        raise ValueError("Unresolved optimum")
    return x, loss, dual


def costs(m, logits, indices):
    fields = Fields(m["dict"])
    outputs = {}
    for k in READOUTS:
        raw = logits["marginal" if k == "marginal" else "joint"][indices]
        outputs[k] = fields.cost(
            torch.tensor(raw, dtype=torch.double), k == "joint"
        ).numpy()
        if not np.isfinite(outputs[k]).all() or outputs[k].min() < -1e-8:
            raise ValueError("Invalid log probability")
    return outputs


def objective(sys, cost):
    obj = np.zeros(sys[0].shape[1])
    obj[-len(sys[3]) :] = cost[sys[3]]
    return obj


def replay(ctx, keep, sys, x, cost):
    ids = keep[x[: len(keep)] == 1]
    plan = ctx.s.unpack(ids, ctx.s.ind, ctx.s.ind)
    allocated = sys[3][x[-len(sys[3]) :] == 1]
    if not np.array_equal(ctx.locations(ids), allocated):
        raise ValueError("Different mask or partner multiplicities")
    return ids, plan, float(cost[allocated].sum())


def compete(ctx, keep, target, plans, old):
    rival = ctx.s.offsets[:-1] + old["picks"]
    if (
        not np.isin(rival, keep).all()
        or ctx.s.unpack(rival, ctx.s.ind, ctx.s.ind)["actions"] != old["actions"]
    ):
        raise ValueError("Changed Sum")
    columns = ctx.locations(rival)
    correct = compare(shape(old["actions"]), target)["incidence"]
    sys = ctx.system(keep, target)
    if sys is None:
        raise ValueError("Lost feasible target")
    results = {}
    for k, cost in plans.items():
        competitor = float(cost[columns].sum())
        sol = optimize(sys, objective(sys, cost))
        if isinstance(sol, str):
            results[k] = {"status": sol, "rival": competitor}
            continue
        x, loss, dual = sol
        _, plan, total = replay(ctx, keep, sys, x, cost)
        check(plan["actions"], target, "incidence")
        if abs(loss - total) > 1e-6 or (correct and total > competitor + 1e-5):
            raise ValueError("Different target cost")
        status = (
            "win"
            if total < competitor - EPS
            else "loss"
            if dual > competitor + EPS
            else "tie"
        )
        results[k] = {
            "status": status,
            "rival": competitor,
            "cost": total,
            "dual": dual,
            "picks": plan["picks"],
        }
    return correct, results


def table(rows):
    out = []
    for group in ("all", "prior", "added", "wrong"):
        r = [
            v
            for v in rows
            if group == "all"
            or (group == "wrong" and not v["correct"])
            or (group == "prior" and not v["added"])
            or (group == "added" and v["added"])
        ]
        for k in READOUTS:
            counts = {
                t: sum(v["results"][k]["status"] == t for v in r)
                for t in ("win", "loss", "tie", "limit")
            }
            if sum(counts.values()) != len(r):
                raise ValueError("Invalid status")
            out.append(
                {
                    "support": group,
                    "method": k,
                    "n": len(r),
                    "sum_correct": sum(v["correct"] for v in r),
                    **counts,
                }
            )
    return out


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pred, fit, logits = archived(root)
    sources = [
        root / k
        for k in (
            "local_choices",
            "second_choice",
            "incident_groups_v2",
            "local_recombination",
        )
    ]
    scripts = (
        "local_choices",
        "second_choice",
        "incident_groups",
        "measure_recombination",
    )
    src = [inputs(p, "all", s) for p, s in zip(sources, scripts, strict=True)]
    (a, ai), (b, bi), (c, ci), (d, di) = src
    hashes = [digest(p / "all/done.json") for p in sources]
    if not (
        hashes[0] == d["inputs"] == b["sources"][2]
        and hashes[1] == BASE == c["images"]
        and hashes[2] == GROUPS
        and hashes[3] == c["source"]
        and pred["paired"] == digest(paired / "paired.json") == a["paired"]
        and d["refs"] == digest(refs)
    ):
        raise ValueError("Wrong sources")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **pred["helpers"],
            **c["helpers"],
            **signature(
                (
                    *scripts,
                    "predict_incident",
                    "incident_votes",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "stitch_topology",
                )
            ),
        },
        "plan": pred["plan"],
        "sources": hashes,
        "scores": digest(root / "incident_predictions/all/done.json"),
    }
    out = root / "incident_competition"
    order = []
    for name in sorted(ci):
        if name.startswith("case_"):
            i = int(name[5:8])
            order.append((not checked(sources[2], ci, i)["added"], i))
    indices = [i for _, i in sorted(order)]
    if (
        len(indices) != 23
        or len(set(indices)) != 23
        or sum(not r for r, _ in order) != 12
    ):
        raise ValueError("Different split")
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        buf = render(table([checked(out, idx, i) for i in indices]))
        if (
            prev != stamp
            or buf != (out / "all/incident_competition.csv").read_bytes()
            or buf != Path("reports/incident_competition.csv").read_bytes()
        ):
            raise ValueError("Stale report")
        print("Verified local classifier competition")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    ctx = Catalog(fit)
    truth = cohort(paired, refs)
    costs_by_method = costs(fit, logits, np.array(indices) - 1)
    rows = []
    saved = {}
    for j, i in enumerate(indices[:2] if first else indices):
        name = f"case_{i:03d}.json"
        v, w, u = [
            checked(p, f, i) for p, (_, f) in zip(sources[:3], src[:3], strict=True)
        ]
        if (
            w["input"][-1] != ai[name]
            or u["input"] != [ai[name], di[name], bi[name]]
            or u["checks"]["mask"]["status"] != "feasible"
            or u["checks"]["mask"]["misses"]
        ):
            raise ValueError("Inconsistent support")
        keep = dict(menus(ctx.s, v["choices"]))["top_two"]
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        correct, res = compete(
            ctx,
            keep,
            target,
            {k: z[j] for k, z in costs_by_method.items()},
            w["plans"]["sum"],
        )
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "input": [ai[name], bi[name], ci[name]],
                    "source": digest(out / "protocol.json"),
                    "correct": correct,
                    "added": u["added"],
                    "results": res,
                }
            )
        )
        if pilot and j < 2 and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
    if not first and (
        sum(r["correct"] for r in rows) != 7
        or any(r["added"] and r["correct"] for r in rows)
    ):
        raise ValueError("Changed control")
    t = table(rows)
    finish(out, "first" if first else "all", saved, {"incident_competition.csv": t})
    print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
