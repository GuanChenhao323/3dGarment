"""Can any nonnegative classifier mixture pick the required anonymous graph?"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from anonymous_cover import bind, check
from check_plan_evidence import render
from check_slot_incidence import signature_key
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from local_choices import FROZEN, recover
from measure_recombination import menus
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from profile_conditioning import profile
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_typed_links import Slots, backbone, pool

from sewable.gen.stitch_program import compact

FROZEN_INPUT = (
    *FROZEN,
    "2efb016609a047637542d6c5b4d7a38d0998a0f18c857dc8d4f84fa4ec74c59f",
    "fa7972ab59309b4630492d13ed119cd7aa78263915700f5c9e9069f610319b1c",
)
THRESHOLD = 1e-4


def separate(lower, rivals):
    """Find a distribution over feasible rivals beating every coordinate bound."""
    if (
        not np.isfinite(lower).all()
        or not np.isfinite(rivals).all()
        or len(lower) != rivals.shape[1]
    ):
        raise ValueError("Invalid cost table")
    n = len(rivals)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        lp = linprog(
            np.r_[np.zeros(n), -1.0],
            A_ub=np.column_stack((rivals.T, np.ones(len(lower)))),
            b_ub=lower,
            A_eq=np.r_[np.ones(n), 0.0][None, :],
            b_eq=[1.0],
            bounds=[(0, 1)] * n + [(None, None)],
            method="highs",
            options={"threads": 1},
        )
    if not lp.success:
        raise ValueError(lp.message)
    w = np.clip(lp.x[:-1], 0, 1)
    w /= w.sum()
    slack = lower - w @ rivals
    if abs(float(slack.min()) + lp.fun) > 1e-6:
        raise ValueError("Mixture mismatch")
    return {
        "weights": w.tolist(),
        "slack": slack.tolist(),
        "excluded": int(slack.min() > THRESHOLD),
    }


def optimum(search, keep, target, system, cost):
    a, lo, hi = system
    obj = np.zeros(a.shape[1])
    obj[: len(keep)] = cost[keep]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            obj,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return {"status": "unknown"}
    if not sol.success:
        raise ValueError(sol.message)
    x = np.rint(sol.x)
    ids = keep[x[: len(keep)] == 1]
    witness = search.unpack(ids, cost, cost)
    check(witness["actions"], target, "incidence")
    dual = float(sol.mip_dual_bound)
    loss = float(cost[ids].sum())
    if (
        not np.isfinite(dual)
        or abs(dual - loss) > 1e-5
        or np.any(a @ x < lo)
        or np.any(a @ x > hi)
    ):
        raise ValueError("Different minimum")
    return {
        "status": "ok",
        "picks": witness["picks"],
        "cost": loss,
        "dual": dual,
        "lower": min(dual, loss) - 1e-5 * (1 + abs(loss)),
    }


def family(search, keep, target, system, costs, ids):
    rivals = np.array([[float(c[p].sum()) for c in costs] for p in ids])
    opt = [optimum(search, keep, target, system, c) for c in costs]
    result = {"rivals": rivals.tolist(), "minima": opt}
    if any(m["status"] != "ok" for m in opt):
        return {**result, "excluded": 0, "unknown": 1}
    lower = np.array([m["lower"] for m in opt])
    return {**result, **separate(lower, rivals), "unknown": 0}


def audit(search, keep, target, costs, plans):
    allowed = set(keep)
    ids = []
    for v in plans:
        p = search.offsets[:-1] + np.array(v["picks"])
        if (
            not set(p) <= allowed
            or search.unpack(p, costs[0], costs[0])["actions"] != v["actions"]
        ):
            raise ValueError("Wrong competitor")
        ids.append(p)
    base = profile(search, signature_key(target))
    binding = bind(search, keep, target, False)
    if binding is None:
        raise ValueError("A known witness was lost")
    system = binding.stack(base.A[:, keep], base.lo, base.hi)
    split = [c * t for c in costs for t in (search.is_panel, ~search.is_panel)]
    return {
        "whole": family(search, keep, target, system, costs, ids),
        "split": family(search, keep, target, system, split, ids),
    }


def summarize(rows):
    result = []
    for k in ("whole", "split"):
        g = [r["analysis"][k] for r in rows]
        margins = []
        single = 0
        for item in g:
            if item["unknown"]:
                continue
            rivals = np.asarray(item["rivals"])
            w = np.asarray(item["weights"])
            mins = np.array([t["lower"] for t in item["minima"]])
            delta = mins - w @ rivals
            if not (
                abs(w.sum() - 1) < 1e-9
                and min(w) >= 0
                and np.allclose(delta, item["slack"], rtol=0, atol=1e-9)
                and int(min(delta) > THRESHOLD) == item["excluded"]
            ):
                raise ValueError("Certificate replay failed")
            if item["excluded"]:
                single += int(np.max(np.min(mins - rivals, axis=1)) > THRESHOLD)
                margins.append(float(min(delta)))
        result.append(
            {
                "family": k,
                "n": len(g),
                "excluded": len(margins),
                "one_rival_sufficient": single,
                "unknown": sum(v["unknown"] for v in g),
                "open": len(g) - len(margins),
                "minimum_margin_micro": int(min(margins, default=0) * 1e6),
            }
        )
    return result


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    paths = [
        root / k
        for k in (
            "typed_draw",
            "typed_repeat_draw",
            "second_choice",
            "required_choices",
            "local_choices",
        )
    ]
    scripts = (
        "plan_typed_links",
        "repeat_typed_draw",
        "second_choice",
        "required_choices",
        "local_choices",
    )
    sources = [inputs(p, "all", s) for p, s in zip(paths, scripts, strict=True)]
    hashes = [digest(p / "all/done.json") for p in paths]
    meta = sources[2][0]
    if not (
        hashes[:4] == list(FROZEN_INPUT)
        and meta["sources"] == [hashes[j] for j in (0, 1, 4)]
        and meta["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Changed predictions")
    ranks = sorted(int(k[5:8]) for k in sources[3][1] if k.startswith("case_"))
    if len(ranks) != 12:
        raise ValueError("Wrong number of opportunities")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {
            **meta["helpers"],
            **sources[3][0]["helpers"],
            **signature(scripts),
        },
        "plan": digest(Path("docs/choice-separation.md")),
        "sources": hashes,
        "refs": digest(refs),
    }
    out = root / "choice_separation"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        report = render(summarize([checked(out, idx, i) for i in ranks]))
        if (
            old != stamp
            or report != (out / "all/choice_separation.csv").read_bytes()
            or report != Path("reports/choice_separation.csv").read_bytes()
        ):
            raise ValueError("Changed certificates")
        print("Verified mixture exclusions")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    prior = None if first else inputs(out, "first", Path(__file__).stem)[1]
    _, x, cfg = backbone(features, data, serial, plain, "val")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    fit = root / "typed_fit/all"
    if (
        digest(fit / "done.json") != sources[4][0]["fit"]
        or cfg["paired"] != meta["paired"]
    ):
        raise ValueError("Wrong classifier bank")
    m = read(fit / "done.json")
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Wrong checkpoint")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in ranks[:2] if first else ranks:
        filename = f"case_{i:03d}.json"
        a, b, c, q, d = [
            checked(p, f, i) for p, (_, f) in zip(paths, sources, strict=True)
        ]
        names = [f[filename] for _, f in sources]
        if (
            c["input"] != names[:2] + [names[-1]]
            or d["input"] != names[:2]
            or q["rank"] != i
        ):
            raise ValueError("Wrong input")
        runs = {str(SEED): {k: a["plans"][k] for k in ARMS}, **b["plans"]}
        if recover(search, bank, runs, scores, i) != d["choices"]:
            raise ValueError("Different scores")
        keep = dict(menus(search, d["choices"]))["top_two"]
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        plans = [runs[str(s)][k] for s, k in sorted(scores)] + list(c["plans"].values())
        costs = [search.costs(scores[key][1][i - 1])[0] for key in sorted(scores)]
        report = audit(search, keep, target, costs, plans)
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "input": names,
                    "analysis": report,
                }
            )
        )
        if prior and i in ranks[:2] and checked(out, prior, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / filename, row)
        saved[filename] = digest(out / filename)
        rows.append(row)
        print("checked", len(rows), flush=True)
    table = summarize(rows)
    finish(out, "first" if first else "all", saved, {"choice_separation.csv": table})
    print(render(table).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
