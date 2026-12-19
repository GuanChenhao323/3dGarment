"""Diagnose score gaps for named targets with the original exact-cover constraints."""

import argparse
import json
import math
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import DRAW, vocabulary
from boundary_bundles import compile_actions
from bundle_covers import FIT, domains, graph
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_cover_votes import LOCK, STRATA
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL
from train_typed_links import Slots, backbone, pool

GRADE = "918307d2af2e59bc09dfc689f0e2973d60ef7c0329ef011f636d17172e9b5463"


def best(dec, z, base, target, cap):
    # Variables outside the generated panel set stay empty. Scores there cancel.
    ub = np.zeros(len(z))
    incumbent, relaxed, upper = np.zeros((3, len(dec.keys)))
    cost = np.zeros(len(z))
    for g, choices in domains(dec, z, base, False, cap):
        ix = int(dec.offsets[g])
        c = dec.vocab[g]
        incumbent[g] = z[ix + base[g]]
        if dec.panels[g]:
            want = prior = choices
        else:
            want = [j for j in choices if len(c[j]) == target.get(g, 0)]
            prior = [j for j in choices if len(c[j]) == len(c[base[g]])]
        if not want:
            return {"status": "no_option"}
        upper[g] = max(z[ix + j] for j in want)
        relaxed[g] = max(z[ix + j] for j in prior)
        for j in want:
            ub[ix + j] = 1
            cost[ix + j] = upper[g] - z[ix + j]
    for g in range(len(dec.keys)):
        a, b = dec.offsets[g : g + 2]
        if not ub[a:b].any():
            if base[g] or target.get(g):
                raise ValueError("Changed roster")
            ub[a] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        res = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, ub),
            constraints=LinearConstraint(dec.A, dec.lo, dec.hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if res.status in (1, 2):
        return {"status": "limit" if res.status == 1 else "infeasible"}
    if not res.success:
        raise ValueError(res.message)
    b = np.rint(res.x)
    verify = dec.A @ b
    if not (
        np.max(abs(res.x - b)) <= 1e-5
        and (b <= ub).all()
        and (b >= 0).all()
        and (verify >= dec.lo).all()
        and (verify <= dec.hi).all()
        and abs(cost @ b - res.fun) < 1e-5
        and abs(res.fun - res.mip_dual_bound) < 1e-5
    ):
        raise ValueError("Invalid witness")
    ix = np.flatnonzero(b)
    ids = (ix - dec.offsets[:-1]).tolist()
    if dict(graph(dec, ids)) != target:
        raise ValueError("Changed multiplicities")
    try:
        compile_actions(
            {k: c[t] for k, c, t in zip(dec.keys, dec.vocab, ids, strict=True) if t}
        )
    except ValueError:
        return {"status": "invalid"}
    local = float((relaxed - upper).sum())
    old = float((relaxed - incumbent).sum())
    penalty = float(cost @ b)
    gap = float((z[dec.offsets[:-1] + base] - z[ix]).sum())
    if min(gap, old, penalty) < -1.0e-5 or abs(gap - local - penalty + old) > 1.0e-5:
        raise ValueError("Score decomposition fails")
    lower = float((incumbent - upper).sum() + res.mip_dual_bound)
    return {
        "status": "ok",
        "ids": ids,
        "gap": gap,
        "lower": lower,
        "local": local,
        "prior_penalty": old,
        "penalty": penalty,
    }


def assess(dec, z, row, prior, ref):
    orig = row["plans"]["original"]
    names, links = structure(json.loads(ref["geometry_text"]))
    if set(names) != set(orig["slots"]):
        return {"status": "wrong_set"}
    idx = {k: i for i, k in enumerate(dec.keys)}
    target = dict(Counter(idx[tuple(sorted((a[0], b[0])))] for a, b, _ in links))
    base = orig["picks"]
    match = target == dict(graph(dec, base))
    if match != bool(prior["search"]["open"]["named_original"]):
        raise ValueError("Wrong starting graph")
    if match:
        return {"status": "match"}
    found = []
    for r in row["search"]["open"]["menu"]:
        ids = base.copy()
        for g, t in r["moves"]:
            ids[g] = t
        if dict(graph(dec, ids)) == target:
            d = float((z[dec.offsets[:-1] + base] - z[dec.offsets[:-1] + ids]).sum())
            if abs(d - r["cost"]) > 1.0e-5:
                raise ValueError("Regret drift")
            found.append(d)
    if bool(found) != bool(prior["search"]["open"]["named_support"]):
        raise ValueError("Wrong support")
    result = {"status": "error", "hits": len(found), "best": min(found, default=None)}
    for k, cap in (("full", len(z)), ("pruned", 8)):
        s = best(dec, z, base, target, cap)
        if found and (
            s["status"] in ("no_option", "infeasible")
            or s.get("gap", 0) > min(found) + 1e-5
        ):
            raise ValueError("Missed witness")
        result[k] = s
    if result["pruned"]["status"] == "ok" and (
        result["full"]["status"] in ("infeasible", "no_option")
        or result["full"].get("gap", 0) > result["pruned"]["gap"] + 1.0e-5
    ):
        raise ValueError("Nesting error")
    return result


def tables(rows):
    result = []
    for tag, n in STRATA.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Wrong population")
        if not group:
            continue
        for subset in ("named_errors", "also_anon_errors"):
            seq = [
                r["detail"]
                for r in group
                if r["detail"]["status"] == "error"
                and (subset == "named_errors" or not r["incidence"])
            ]
            for k in ("full", "pruned"):
                out = Counter(r[k]["status"] for r in seq)
                ok = [r[k] for r in seq if r[k]["status"] == "ok"]
                miss = [r[k] for r in seq if not r["hits"] and r[k]["status"] == "ok"]
                result.append(
                    {
                        "support": tag,
                        "subset": subset,
                        "space": k,
                        "n": len(group),
                        "errors": len(seq),
                        "in_list": sum(bool(r["hits"]) for r in seq),
                        **{
                            t: out[t]
                            for t in (
                                "ok",
                                "no_option",
                                "infeasible",
                                "limit",
                                "invalid",
                            )
                        },
                        "bound1": sum(r["lower"] > math.log(128) + 0.0001 for r in ok),
                        "bound3": sum(
                            r["lower"] > 3 * math.log(128) + 0.0001 for r in ok
                        ),
                        "reversal": sum(
                            r["local"] < -0.0001 and r["gap"] > 0.0001 for r in ok
                        ),
                        "local_loses": sum(r["local"] > 0.0001 for r in ok),
                        "missing_ok": len(miss),
                        "missing_competitive": sum(
                            r["lower"] <= math.log(128) + 0.0001 for r in miss
                        ),
                        "median_gap_milli": round(
                            1000 * np.median([r["gap"] for r in ok])
                        )
                        if ok
                        else -1,
                    }
                )
    return {"cover_score_bounds.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = root / "panel_rebalance_draw"
    meta, files = inputs(src, "all", "plan_panel_rebalance")
    model_path = root / "panel_rebalance_fit/all"
    fit = read(model_path / "done.json")
    f = model_path / "typed.pt"
    spec = root / "typed_fit/all/done.json"
    if not (
        len(x) == 500
        and digest(spec) == ORIGINAL
        and digest(src / "all/done.json") == DRAW
        and digest(model_path / "done.json") == meta["fit"] == FIT
        and cfg["paired"] == meta["paired"]
        and fit["fits"]["typed"]["hash"] == digest(f)
    ):
        raise ValueError("Changed upstream")
    m = read(spec)
    dec = Decoder(*vocabulary(m))
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    model.eval()
    raw = torch.cat([model.net(x[:112]), model.net(x[112:])])
    parent = torch.tensor(m["parent"])
    if not np.array_equal(dec.groups[parent.numpy()], model.group.numpy()):
        raise ValueError("Different groups")
    merged = pool(raw, parent, len(m["bank"])).numpy()
    a = root / "cover_votes"
    b = root / "cover_vote_grade"
    p, df = inputs(a, "all", "plan_cover_votes")
    g, gf = inputs(b, "all", "grade_cover_votes")
    if not (
        digest(a / "all/done.json") == LOCK
        and digest(b / "all/done.json") == GRADE
        and g["sources"][0] == LOCK
        and p["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Changed search")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, GRADE],
        "refs": digest(refs),
        "spec": digest(Path("docs/cover-score-bound.md")),
        "helpers": {
            **g["helpers"],
            **signature(("grade_cover_votes", "plan_cover_votes")),
        },
    }
    ref = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(a, df, i)
        old = checked(b, gf, i)
        if old["input"][0] != df[name] or row["input"] != files[name]:
            raise ValueError("Different inputs")
        detail = assess(dec, merged[i - 1].astype(float), row, old, ref[i - 1])
        rows.append(
            {
                "rank": i,
                "input": [df[name], gf[name]],
                "incidence": old["scores"]["original"]["incidence"],
                **{k: old[k] for k in STRATA if k != "all"},
                "detail": detail,
            }
        )
    out = root / "cover_score_bound"
    t = tables(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, idx = inputs(out, part, Path(__file__).stem)
    if stamp != meta or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed grade")
    for k, summary in t.items():
        p = out / part / k
        if (
            render(summary) != p.read_bytes()
            or published
            and p.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
