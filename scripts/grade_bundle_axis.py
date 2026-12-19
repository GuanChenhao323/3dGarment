"""Check numerical predictions at named seams and under unrestricted geometric relabeling."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import name as anonymous_name
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_bundle_axis import grid
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import POLICIES, addresses, code
from predict_bundle_axis import SOURCES as DRAW
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from resolve_program_symmetry import align
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval
from typed_capacity import op, solve

SOURCES = {
    **DRAW,
    "typed_capacity": "typed_capacity",
    "axis_numbers": "predict_bundle_axis",
}
PAIRS = (("axis", "median"), ("axis", "shift"), ("full", "axis"), ("axis", "mean"))


def make_grid(bank, weights):
    data = {}
    for h, rows in enumerate(bank):
        for j, (roles, median, _) in enumerate(rows):
            w = weights.get(f"{h}_{j}")
            if any(roles) != (w is not None):
                raise ValueError("Missing weight")
            values = [median]
            if w is not None and w[-3].any():
                values.extend(grid(w))
            data[h, j] = [
                [code(c, x) for c, x in zip(roles, row, strict=True)] for row in values
            ]
    return data


def envelope(v, slots, truth, bank, values, old):
    base = old["operations_three"]
    fixed, free = base, old["bundle_three"]
    if fixed == old["operations_side"] and free == old["bundle_side"]:
        return fixed, free
    choices = {}
    for (a, b, _), (h, j, t), pred in zip(
        v["stitches"], slots, v["operations"], strict=True
    ):
        a, b = tuple(a), tuple(b)
        codes = [[op(a, b, l[t]) for l in values[h, r]] for r in range(len(bank[h]))]
        choices[pair(a, b)] = (
            [op(a, b, pred)],
            codes[j],
            [x for row in codes for x in row],
        )
    z = solve(choices, truth)
    if not z or int(z["operations"][2] == 0) != base:
        raise ValueError("Changed baseline")
    fixed = int(z["mode"][2] == 0)
    free = int(z["bundle"][2] == 0)
    if not (
        base <= fixed <= old["operations_side"]
        and fixed <= free <= old["bundle_side"]
        and old["bundle_three"] <= free
    ):
        raise ValueError("Non-nested grid")
    return fixed, free


def check(v, old, pred, truth, model, values):
    slots = addresses(v, model)
    if [list(t) for t in slots] != pred["slots"] or pred["codes"]["median"] != v[
        "operations"
    ]:
        raise ValueError("Selection changed")
    rename = {anonymous_name(j): k for j, k in enumerate(v["slots"])}
    ops = {}
    hits = {}
    scores = {}
    for k in POLICIES:
        cmds = {}
        matched = correct = directed = 0
        ok = []
        for i, ((a, b, _), z, base) in enumerate(
            zip(v["stitches"], pred["codes"][k], v["operations"], strict=True)
        ):
            if bool(z) != bool(base) or z and z[:2] != base[:2]:
                raise ValueError("Role change")
            cmds[pair(a, b)] = op(tuple(a), tuple(b), z)
            x, y = [(rename[p], e) for p, e in (a, b)]
            target = truth.get(pair(x, y))
            if target is not None:
                matched += 1
                kind, donor, value, length = target
                w = agreement(kind, value, length, op(x, y, z), donor)
                correct += int(bool(w.get("three")))
                if z and w.get("side"):
                    directed += 1
                    if w.get("three"):
                        ok.append(i)
        ops[k] = cmds
        hits[k] = ok
        scores[k] = {
            "directed": directed,
            "hit": len(ok),
            "named": int(correct == len(truth) == len(cmds)),
            "matched": matched,
        }
    if len({z["directed"] for z in scores.values()}) != 1:
        raise ValueError("Different named denominator")
    if old["mapped"]:
        res = align(list(ops["median"]), ops, truth)["methods"]
        for k in POLICIES:
            scores[k]["possible"] = int(res[k]["reason"] == "possible")
            if res[k]["edits"][0:2] != old["edits"]["operations"][0:2]:
                raise ValueError("Changed direction support")
    else:
        for k in POLICIES:
            scores[k]["possible"] = 0
    if (
        any(t["named"] > t["possible"] for t in scores.values())
        or scores["median"]["possible"] != old["operations_three"]
        or scores["median"]["named"] != old["operations_named"]
    ):
        raise ValueError("Different whole program")
    a, b = envelope(v, slots, truth, model["bank"], values, old)
    return {
        "scores": scores,
        "hits": hits,
        "capacity": {
            "mapped": old["mapped"],
            "predicted_side": old["operations_side"],
            "median": old["operations_three"],
            "fixed_grid": a,
            "vocabulary_side": old["bundle_side"],
            "vocabulary": old["bundle_three"],
            "free_grid": b,
        },
    }


def tables(rows, first):
    totals = []
    moves = []
    bounds = []
    means = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Denominator")
        if not g:
            continue
        cols = {}
        for s in ALL:
            run = [r["runs"][s] for r in g]
            key = {"support": tag, "seed": s, "n": len(g)}
            bounds.append(
                {
                    **key,
                    **{
                        k: sum(x["capacity"][k] for x in run)
                        for k in run[0]["capacity"]
                    },
                }
            )
            for m in POLICIES:
                items = [x["scores"][m] for x in run]
                totals.append(
                    {
                        **key,
                        "method": m,
                        **{k: sum(x[k] for x in items) for k in items[0]},
                    }
                )
            for m, c in PAIRS:
                for k in ("possible", "named", "hit"):
                    diff = np.array(
                        [r["scores"][m][k] - r["scores"][c][k] for r in run]
                    )
                    cols.setdefault((m, c, k), []).append(diff)
                    if k == "hit":
                        gain = sum(
                            len(set(r["hits"][m]) - set(r["hits"][c])) for r in run
                        )
                        loss = sum(
                            len(set(r["hits"][c]) - set(r["hits"][m])) for r in run
                        )
                    else:
                        gain = int(sum(diff > 0))
                        loss = int(sum(diff < 0))
                    moves.append(
                        {
                            **key,
                            "method": m,
                            "control": c,
                            "metric": k,
                            "gain": gain,
                            "loss": loss,
                        }
                    )
        if not first:
            delta = np.stack([np.mean(t, axis=0) for t in cols.values()], axis=1)
            groups = cluster([r["group"] for r in g], delta)
            for (m, c, k), (v, lo, hi), t in zip(
                cols, interval(delta), groups, strict=True
            ):
                means.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": c,
                        "metric": k,
                        "n": len(g),
                        "delta_ppm": v,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "group_lo": t["lo_ppm"],
                        "group_hi": t["hi_ppm"],
                    }
                )
    out = {
        "axisgrade_scores.csv": totals,
        "axisgrade_pairs.csv": moves,
        "axisgrade_bounds.csv": bounds,
    }
    if means:
        out["axisgrade_mean.csv"] = means
    return out


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    fit = root / "axis_fit"
    bank = root / "typed_fit/all/done.json"
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "fit_bundle_axis",
                "score_rule_recovery",
                "resolve_program_symmetry",
                "program_relabeling",
                "marginal_draw",
            )
        ),
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "origin": {k: digest(root / k / "all/done.json") for k in src},
        "plan": digest(Path("docs/bundle-axis.md")),
    }
    p = src["axis_numbers"][0]
    q = src["typed_capacity"][0]
    if not (
        meta["paired"] == p["paired"] == q["paired"]
        and q["refs"] == meta["refs"]
        and p["spec"] == meta["plan"]
        and p["fit"] == digest(fit / "full.json")
        and read(fit / "full.json")["fit"] == digest(fit / "full.npz")
        and digest(bank) == src["typed_draw"][0]["fit"]
        and all(meta["origin"][k] == p["origin"][k] == q["origin"][k] for k in DRAW)
    ):
        raise ValueError("Changed inputs")
    model = read(bank)
    with np.load(fit / "full.npz", allow_pickle=False) as z:
        values = make_grid(model["bank"], {k: z[k] for k in z.files})
    truth = cohort(paired, refs)
    rows = []
    out = root / "axis_grade"
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        sig = {k: v[f] for k, (_, v) in src.items()}
        a, b, old, d = (checked(root / k, v, i) for k, (_, v) in src.items())
        if any(d["input"][k] != sig[k] or old["input"][k] != sig[k] for k in DRAW):
            raise ValueError("Unpaired predictions")
        req = expected(*reference(truth[i - 1]))
        runs = {
            s: check(
                (a["plans"] if s == ALL[0] else b["plans"][s])["typed"],
                old["runs"][s]["typed"],
                d["runs"][s],
                req,
                model,
                values,
            )
            for s in ALL
        }
        rows.append(
            {
                "rank": i,
                "input": sig,
                "runs": runs,
                **{k: old[k] for k in ("group", "unseen", "novel")},
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    t = tables(rows, first)
    part = "first" if first else "all"
    if not published:
        seal(out, meta, rows, first, t)
    old, index = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed experiment")
    for row in rows:
        if {**row, "source": digest(out / "protocol.json")} != checked(
            out, index, row["rank"]
        ):
            raise ValueError("Inconsistent cross")
    for name, data in t.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != render(data)
        ):
            raise ValueError("Different result")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
