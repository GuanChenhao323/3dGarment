"""Compare joint command commitment with structural marginalization at fixed image logits."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_joint_commands import ARMS, SPEC
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

PRIOR = "b90a1790b9000d2c1bf2e18d95222d085110ee65b8c13b9141710d177e420a1a"
OUTCOMES = (
    "incidence",
    "oriented",
    "exact",
    "donor",
    "full",
    "exact_full",
    "mode_full",
)
STAGES = ("kind", "donor", "full", "exact_kind", "exact_donor", "exact_full")


def readers(v, goals, t):
    if not t["oriented"]:
        return {p + f: 0 for p in ("", "mode_") for f in STAGES}
    data = named(v)
    result = {}
    for prefix, key in (("", "operations"), ("mode_", "mode")):
        a = annotated(data, ops=v[key])
        x = match(rings(a, True), goals[True])
        y = match(rings(a, False), goals[False]) if t["exact"] else 0
        if x < 1 or bool(y) != bool(t["exact"]) or y > x:
            raise ValueError("Changed correspondence")
        result.update(
            {
                prefix + f: int(k >= j)
                for f, (k, j) in zip(
                    STAGES,
                    [(level, j) for level in (x, y) for j in range(2, 5)],
                    strict=True,
                )
            }
        )
    return result


def selected(picks, m):
    if len(picks) != len(m["vocab"]):
        raise ValueError("Bad plan length")
    offset = 0
    ambiguous = 0
    variable = 0
    for j, options in zip(picks, m["vocab"], strict=True):
        if not 0 <= j < len(options):
            raise ValueError("Option outside menu")
        if len(m["bank"][offset + j]) > 1:
            ambiguous += 1
            variable += len(options[j])
        offset += len(options)
    return ambiguous, variable


def evaluate(pred, old, ref, model):
    target = structure(json.loads(ref["geometry_text"]))
    a = annotated(target, truth=expected(*reference(ref)))
    goals = {s: rings(a, s) for s in (True, False)}
    structural = {}
    ops = {}
    results = {}
    moves = {}
    for s in ALL:
        scores = {}
        edits = {}
        for arm in ARMS:
            group = pred["runs"][s][arm]
            if set(group) != (
                {"base", "joint", "shift"} if arm == "typed" else {"base", "joint"}
            ):
                raise ValueError("Missing arm")
            before = group["base"]
            for policy, v in group.items():
                name = arm + "_" + policy
                key = tuple(v.get("actions", []))
                if key not in structural:
                    values = tally(v, target, before["actions"])
                    structural[key] = {k: values[k] for k in METRICS}
                t = structural[key]
                if policy == "base" and t != old["runs"][s]["scores"][arm]:
                    raise ValueError("Changed baseline verdict")
                if t["valid"] and v.get("mismatch"):
                    raise ValueError("Incomplete cover")
                opkey = (key, json.dumps([v.get("operations"), v.get("mode")]))
                if opkey not in ops:
                    ops[opkey] = readers(v, goals, t)
                scores[name] = {**t, **ops[opkey]}
                if policy == "base":
                    continue
                valid = bool(t["valid"])
                changed = valid and before["picks"] != v["picks"]
                if (
                    valid
                    and not changed
                    and any(
                        v[k] != before[k] for k in ("actions", "operations", "mode")
                    )
                ):
                    raise ValueError("Fixed structure, changed instruction")
                start = selected(before["picks"], model)
                end = selected(v["picks"], model) if valid else start
                dp, ds = [
                    len(v[k]) - len(before[k]) if valid else 0
                    for k in ("slots", "stitches")
                ]
                loss, gain = v["trade"] if valid else (0, 0)
                edits[name] = {
                    "failed": int(not valid),
                    "changed": int(changed),
                    "panel_up": int(dp > 0),
                    "panel_down": int(dp < 0),
                    "seam_up": int(ds > 0),
                    "seam_down": int(ds < 0),
                    "net_panels": dp,
                    "net_seams": ds,
                    "ambiguous_before": start[0],
                    "ambiguous_after": end[0],
                    "seams_in_ambiguous_before": start[1],
                    "seams_in_ambiguous_after": end[1],
                    "loss": loss,
                    "gain": gain,
                }
        results[s] = scores
        moves[s] = edits
    return {
        "runs": results,
        "moves": moves,
        **{k: old[k] for k in ("group", "novel", "unseen")},
    }


# Signed differences at the same image and seed, then averaged across fits.
TESTS = {
    "commit": ("typed_joint", "typed_base"),
    "specific": ("typed_joint", "typed_shift"),
    "train": ("typed_base", "marginal_base"),
    "labels": ("typed_base", "shuffled_base"),
    "commit_vs_marginal": ("typed_joint", "marginal_joint"),
    "commit_vs_shuffle": ("typed_joint", "shuffled_joint"),
    "interaction_marginal": (
        "typed_joint",
        "typed_base",
        "marginal_joint",
        "marginal_base",
    ),
    "interaction_shuffle": (
        "typed_joint",
        "typed_base",
        "shuffled_joint",
        "shuffled_base",
    ),
    "combined": ("typed_joint", "marginal_base"),
}


def interval(x, groups):
    """Resample entire designs or whole reference contour groups. Weight all designs equally."""
    ids, inverse = np.unique([json.dumps(v) for v in groups], return_inverse=True)
    n = len(ids)
    if n < 2:
        raise ValueError("Need two groups")
    net = np.zeros((n, x.shape[1]))
    np.add.at(net, inverse, x)
    w = np.random.default_rng(1212).multinomial(n, np.full(n, 1.0 / n), size=10000)
    v = (w @ net) / (w @ np.bincount(inverse))[:, None]
    return n, np.percentile(100 * v, [2.5, 97.5], axis=0)


def difference(run, keys, metric):
    def value(k):
        # Whole-pipeline control uses the modal instruction on the unsupervised split.
        f = (
            "mode_" + metric
            if keys == TESTS["combined"]
            and k == "marginal_base"
            and metric in ("donor", "full", "exact_full")
            else metric
        )
        return run[k][f]

    delta = value(keys[0]) - value(keys[1])
    if len(keys) == 4:
        delta -= value(keys[2]) - value(keys[3])
    return delta


def contrasts(group, subset):
    headings = [(key, metric) for key in TESTS for metric in OUTCOMES]
    arr = np.array(
        [
            [[difference(r["runs"][s], TESTS[k], f) for k, f in headings] for s in ALL]
            for r in group
        ],
        dtype=float,
    )
    means = arr.mean(axis=1)
    _, (low, high) = interval(means, range(len(group)))
    clusters, (lo_c, hi_c) = interval(means, [r["group"] for r in group])
    scores = []
    for j, (key, metric) in enumerate(headings):
        sample = arr[:, :, j]
        scores.append(
            {
                "subset": subset,
                "n": len(group),
                "groups": clusters,
                "contrast": key,
                "metric": metric,
                **{"net_" + s: int(v) for s, v in zip(ALL, sample.sum(0), strict=True)},
                "positive_designs": int((means[:, j] > 0).sum()),
                "negative_designs": int((means[:, j] < 0).sum()),
                "mean_net": round(float(means[:, j].sum()), 4),
                "pp": round(float(100 * means[:, j].mean()), 5),
                "low": round(float(low[j]), 5),
                "high": round(float(high[j]), 5),
                "cluster_low": round(float(lo_c[j]), 5),
                "cluster_high": round(float(hi_c[j]), 5),
            }
        )
    return scores


def gate(table):
    idx = {(v["subset"], v["contrast"], v["metric"]): v for v in table}
    p = idx["all", "commit", "full"]
    return {
        "programs": p["mean_net"],
        "positive_seeds": sum(p["net_" + s] > 0 for s in ALL),
        "programs_vs_shift": idx["all", "specific", "full"]["mean_net"],
        "graphs": idx["all", "commit", "incidence"]["mean_net"],
        "unseen_roles": idx["unseen", "commit", "donor"]["mean_net"],
    }


def tables(rows, first):
    scores = []
    pairs = []
    moves = []
    for sub, n in SUPPORT.items():
        g = [r for r in rows if sub == "all" or r[sub]]
        if not g:
            continue
        if not first:
            if len(g) != n:
                raise ValueError("Wrong sample count")
            pairs.extend(contrasts(g, sub))
        for s in ALL:
            for k in g[0]["runs"][s]:
                meta = {"subset": sub, "n": len(g), "seed": s, "method": k}
                z = [r["runs"][s][k] for r in g]
                scores.append({**meta, **{f: sum(v[f] for v in z) for f in z[0]}})
                if k not in g[0]["moves"][s]:
                    continue
                m = [r["moves"][s][k] for r in g]
                ref = k.split("_")[0] + "_base"
                stats = {f: round(sum(v[f] for v in m), 7) for f in m[0]}
                for f in ("incidence", "donor", "full"):
                    d = [v[f] - r["runs"][s][ref][f] for v, r in zip(z, g, strict=True)]
                    stats[f + "_gains"] = d.count(1)
                    stats[f + "_losses"] = d.count(-1)
                moves.append({**meta, **stats})
    out = {"jointchoice_scores.csv": scores, "jointchoice_changes.csv": moves}
    if not first:
        stats = gate(pairs)
        stats["advance"] = int(
            stats["programs"] >= 5
            and stats["positive_seeds"] >= 2
            and stats["programs_vs_shift"] > 0
            and min(stats["graphs"], stats["unseen_roles"]) >= 0
        )
        out["jointchoice_contrasts.csv"] = pairs
        out["jointchoice_gate.csv"] = [stats]
    return out


def run(root, paired, refs, first, published):
    private(root)
    part = "first" if first else "all"
    a = root / "command_choice"
    b = root / "typed_repeat_grade"
    m, idx = inputs(a, part, "decode_joint_commands")
    q, prior = inputs(b, "all", "repeat_typed_grade")
    base, _ = inputs(root / "typed_grade", "all", "grade_typed_links")
    fit = root / "typed_fit/all/done.json"
    if not (
        digest(fit) == m["fit"]
        and digest(b / "all/done.json") == PRIOR
        and digest(SPEC) == m["plan"]
        and digest(paired / "paired.json") == m["paired"]
        and m["sources"] == [base["draw"], q["predictions"]]
        and base["refs"] == digest(refs)
        and q["baseline"] == digest(root / "typed_grade/all/done.json")
    ):
        raise ValueError("Different predictions")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "decode_joint_commands",
                "repeat_typed_grade",
                "grade_typed_links",
                "grade_conditional_links",
                "score_rule_recovery",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "stitch_topology",
                "draw_port_stream",
                "marginal_draw",
                "summarize_visual_mates",
            )
        ),
        "plan": digest(SPEC),
        "paired": m["paired"],
        "refs": base["refs"],
        "origin": digest(a / "protocol.json"),
        "prior": digest(b / "all/done.json"),
    }
    truth = cohort(paired, refs)
    model = read(fit)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        pred = checked(a, idx, i)
        old = checked(b, prior, i)
        if old["input"][0] != pred["input"][1]:
            raise ValueError("Different images")
        rows.append(
            {
                "rank": i,
                "input": [idx[name], prior[name]],
                **evaluate(pred, old, truth[i - 1], model),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "command_verdicts"
    t = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, t)
    stored, files = inputs(out, part, Path(__file__).stem)
    if stored != meta:
        raise ValueError("Different grading")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Different case")
    for k, z in t.items():
        p = out / part / k
        if (
            render(z) != p.read_bytes()
            or published
            and render(z) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different scores")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
