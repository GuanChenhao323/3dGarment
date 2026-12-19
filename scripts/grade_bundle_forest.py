"""Score dependence-aware roles and bound changes reachable through linked nodes."""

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
from grade_bundle_axis import make_grid
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import SOURCES as DRAW
from predict_bundle_axis import addresses
from predict_bundle_forest import METHODS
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
    "forest_draw": "predict_bundle_forest",
    "axis_grade": "grade_bundle_axis",
}

PAIRS = [("forest", m) for m in METHODS if m != "forest"]


def check(v, old, pred, truth, model, values, archive):
    slots = addresses(v, model)
    links = pred["links"]
    active = {i for edge in links for i in edge}
    rename = {anonymous_name(j): k for j, k in enumerate(v["slots"])}
    choices = pred["choices"]
    if choices["original"] != [j for _, j, _ in slots]:
        raise ValueError("Changed addresses")
    scores = {}
    hits = {}
    edits = {}
    ops = {}
    options = {}
    cache = {}
    for m in METHODS:
        seen = {}
        cmds = {}
        correct = matched = 0
        ok = []
        for i, ((a, b, _), (h, j, t), r) in enumerate(
            zip(v["stitches"], slots, choices[m], strict=True)
        ):
            if seen.setdefault(h, r) != r or (
                m == "forest" and h not in active and j != r
            ):
                raise ValueError("Invalid intervention")
            z = values[h, r][0][t]
            if m == "original" and z != v["operations"][i]:
                raise ValueError("Changed commands")
            cmds[pair(a, b)] = op(tuple(a), tuple(b), z)
            x, y = [(rename[p], e) for p, e in (a, b)]
            target = truth.get(pair(x, y))
            if target is not None:
                matched += 1
                kind, donor, value, length = target
                w = agreement(kind, value, length, op(x, y, z), donor)
                correct += int(bool(w.get("three")))
                if w.get("side"):
                    ok.append(i)
        ops[m] = cmds
        hits[m] = ok
        options[m] = seen
        scores[m] = {
            "changed": len({h for h, j, _ in slots if seen[h] != j}),
            "matched": matched,
            "hit": len(ok),
            "named": int(correct == len(truth) == len(cmds)),
            "side": 0,
            "possible": 0,
            "grid": 0,
        }
    cap = archive["capacity"]
    reach = old["operations_side"]
    if old["mapped"]:
        result = align(list(ops["original"]), ops, truth)["methods"]
        for m in METHODS:
            edits[m] = result[m]["edits"]
            s = scores[m]
            s["possible"] = int(edits[m][2] == 0)
            s["side"] = int(edits[m][1] == 0)
            s["grid"] = s["possible"]
            key = tuple(choices[m])
            if s["possible"] < s["side"]:
                if key not in cache:
                    candidates = {}
                    for (a, b, _), (h, _, t) in zip(v["stitches"], slots, strict=True):
                        p = pair(a, b)
                        one = [ops[m][p]]
                        candidates[p] = (
                            one,
                            one,
                            [
                                op(tuple(a), tuple(b), vec[t])
                                for vec in values[h, options[m][h]]
                            ],
                        )
                    z = solve(candidates, truth)
                    if z["operations"] != edits[m]:
                        raise ValueError("Different assignments")
                    cache[key] = int(z["bundle"][2] == 0)
                s["grid"] = cache[key]
        if active and not reach and old["bundle_side"]:
            # Reference can choose any training vector, but only at linked nodes.
            candidates = {}
            for (a, b, _), (h, j, t) in zip(v["stitches"], slots, strict=True):
                p = pair(a, b)
                eligible = range(len(model["bank"][h])) if h in active else [j]
                candidates[p] = (
                    [ops["original"][p]],
                    [ops["forest"][p]],
                    [op(tuple(a), tuple(b), values[h, r][0][t]) for r in eligible],
                )
            z = solve(candidates, truth)
            reach = int(z["bundle"][1] == 0)
    if not (
        scores["original"]["side"] == old["operations_side"]
        and scores["original"]["named"] == old["operations_named"]
        and scores["original"]["possible"] == old["operations_three"]
        and scores["original"]["grid"] == cap["fixed_grid"]
        and scores["forest"]["side"] <= reach <= old["bundle_side"]
        and all(
            s["named"] <= s["possible"] <= s["grid"] <= min(s["side"], cap["free_grid"])
            for s in scores.values()
        )
    ):
        raise ValueError("Changed baseline or inconsistent bounds")
    return {
        "scores": scores,
        "hits": hits,
        "edits": edits,
        "capacity": {
            "linked": int(bool(links)),
            "edges": len(links),
            "ambiguous": pred["nodes"],
            "active": len(active),
            "changed": int(bool(scores["forest"]["changed"])),
            "mapped": old["mapped"],
            "original": old["operations_side"],
            "linked_oracle": reach,
            "full_oracle": old["bundle_side"],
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
            for m in METHODS:
                items = [x["scores"][m] for x in run]
                totals.append(
                    {
                        **key,
                        "method": m,
                        **{k: sum(x[k] for x in items) for k in items[0]},
                    }
                )
            for m, c in PAIRS:
                for k in ("side", "possible", "named", "hit", "grid"):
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
        "forestgrade_scores.csv": totals,
        "forestgrade_pairs.csv": moves,
        "forestgrade_bounds.csv": bounds,
    }
    if means:
        out["forestgrade_mean.csv"] = means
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
        "plan": digest(Path("docs/bundle-forest.md")),
    }
    p = src["forest_draw"][0]
    q = src["typed_capacity"][0]
    if not (
        meta["paired"] == p["paired"] == q["paired"]
        and q["refs"] == meta["refs"]
        and p["spec"] == meta["plan"]
        and p["fit"] == digest(root / "forest_draw/links.json")
        and p["base"] == digest(bank)
        and src["axis_grade"][0]["refs"] == meta["refs"]
        and src["axis_grade"][0]["origin"]["typed_capacity"]
        == meta["origin"]["typed_capacity"]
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
    out = root / "forest_grade"
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        sig = {k: v[f] for k, (_, v) in src.items()}
        a, b, old, d, archive = (checked(root / k, v, i) for k, (_, v) in src.items())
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
                archive["runs"][s],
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
