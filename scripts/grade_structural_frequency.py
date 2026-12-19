"""Score the structural prior interventions against the original six fits and full cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_structural_frequency import ARMS, POLICIES, SPEC
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT, diagnostic
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval


def shifts(base, v, keys, vocab):
    out = dict.fromkeys(
        (
            "panel_add",
            "panel_drop",
            "pair_add",
            "pair_drop",
            "degree_change",
            "parallel_change",
            "parallel_delta",
            "birth_links",
            "lost_links",
        ),
        0,
    )
    if "actions" not in v:
        return out
    for k, w, a, b in zip(keys, vocab, base["picks"], v["picks"], strict=True):
        if a == b:
            continue
        panel = len(k) == 1
        if not a or not b:
            out[("panel" if panel else "pair") + ("_add" if b else "_drop")] += 1
            if not panel:
                out["birth_links" if b else "lost_links"] += len(w[b or a])
        elif panel:
            out["degree_change"] += int(sum(w[a]) != sum(w[b]))
        else:
            out["parallel_change"] += int(len(w[a]) != len(w[b]))
            out["parallel_delta"] += len(w[b]) - len(w[a])
    if (
        len(v["slots"]) - len(base["slots"]) != out["panel_add"] - out["panel_drop"]
        or len(v["stitches"]) - len(base["stitches"])
        != out["birth_links"] - out["lost_links"] + out["parallel_delta"]
    ):
        raise ValueError("Lost counts")
    return out


def evaluate(pred, old, ref, model):
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    cache = {}
    results = {}
    for s in ALL:
        results[s] = {}
        for arm in ARMS:
            entries = pred["runs"][s][arm]
            baseline = entries["base"]
            reader = "operations" if arm == "typed" else "mode"
            z = {}
            for method in POLICIES:
                v = entries[method]
                key = tuple(v.get("actions", []))
                if key not in cache:
                    t = tally(v, target, baseline["actions"])
                    cache[key] = {k: t[k] for k in METRICS}
                counts = cache[key]
                stats = diagnostic(v, truth)
                if method == "base":
                    a = old["runs"][s]
                    if counts != a["scores"][arm] or stats != a["rules"][arm]:
                        raise ValueError("Different original")
                valid = counts["valid"]

                def delta(k, idx, v=v, valid=valid):
                    return len(v[k]) - len(target[idx]) if valid else 0

                dp = delta("slots", 0)
                ds = delta("stitches", 1)
                score = stats[reader]
                if valid and (
                    counts["panels"] != int(dp == 0)
                    or counts["stitches"] != int(ds == 0)
                ):
                    raise ValueError("Wrong counts")
                z[method] = {
                    **counts,
                    "reject": 1 - valid,
                    "limit": int(v.get("failure") == "node_limit"),
                    "panel_signed": dp,
                    "stitch_signed": ds,
                    "panel_abs": abs(dp),
                    "stitch_abs": abs(ds),
                    "extra_panels": int(dp > 0),
                    "extra_stitches": int(ds > 0),
                    "short_panels": int(dp < 0),
                    "short_stitches": int(ds < 0),
                    "changed": int(valid and v["actions"] != baseline["actions"]),
                    "match": score["match"],
                    "hits": score["three"],
                    "named": score["full_rule"],
                    **shifts(baseline, v, model["keys"], model["vocab"]),
                }
            results[s][arm] = z
    return {"runs": results, **{k: old[k] for k in ("group", "unseen", "novel")}}


def tables(rows, first):
    scores, pairs, means = [], [], []
    metrics = ("both", "incidence", "oriented", "exact", "named", "hits")
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(group) != n:
            raise ValueError("Wrong support")
        if not group:
            continue
        for arm in ARMS:
            key = {"support": tag, "n": len(group), "arm": arm}
            columns = {}
            for s in ALL:
                v = [r["runs"][s][arm] for r in group]
                for m in POLICIES:
                    ids = {**key, "seed": s, "method": m}
                    scores.append(
                        {**ids, **{k: sum(z[m][k] for z in v) for k in v[0][m]}}
                    )
                    if m == "base":
                        continue
                    shifts = {}
                    for k in metrics:
                        d = np.array([z[m][k] - z["base"][k] for z in v])
                        columns.setdefault((m, k), []).append(d)
                        if k != "hits":
                            shifts[k + "_up"] = int(sum(d > 0))
                            shifts[k + "_down"] = int(sum(d < 0))
                    pairs.append({**ids, **shifts})
            if not first:
                x = np.stack([np.mean(d, axis=0) for d in columns.values()], axis=1)
                clusters = cluster([r["group"] for r in group], x)
                for (m, k), (avg, lo, hi), c in zip(
                    columns, interval(x), clusters, strict=True
                ):
                    means.append(
                        {
                            **key,
                            "method": m,
                            "metric": k,
                            "delta_ppm": avg,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                            "groups": c["groups"],
                            "group_lo": c["lo_ppm"],
                            "group_hi": c["hi_ppm"],
                        }
                    )
    t = {"frequency_scores.csv": scores, "frequency_pairs.csv": pairs}
    if means:
        t["frequency_effects.csv"] = means
    return t


def run(root, paired, refs, first, published):
    private(root)
    part = "first" if first else "all"
    a = root / "frequency_draw"
    b = root / "typed_repeat_grade"
    m, idx = inputs(a, part, "decode_structural_frequency")
    q, prior = inputs(b, "all", "repeat_typed_grade")
    base, _ = inputs(root / "typed_grade", "all", "grade_typed_links")
    fit = root / "typed_fit/all/done.json"
    if not (
        digest(fit) == m["fit"]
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
                "decode_structural_frequency",
                "repeat_typed_grade",
                "grade_typed_links",
                "grade_conditional_links",
                "score_rule_recovery",
                "cluster_plan_rules",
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
    out = root / "frequency_grade"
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
