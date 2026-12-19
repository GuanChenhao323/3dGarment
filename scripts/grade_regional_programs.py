"""Independently assess generated graphs and isolate instruction changes on fixed plans."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_graph_exchange import TOL, graphs, margins, masses, ppm, verdict
from audit_realized_graphs import key, named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_regional_programs import ARMS, FIT, FIXED, SPEC
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT, diagnostic
from local_choices import FROZEN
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

PLANS = ("original", *ARMS)
READERS = ("original", "mode", *FIXED)
ANALYSIS = ("original", "typed", "marginal", "shuffled")


def score_row(pred, ref, grades):
    target = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    original = pred["plans"]["original"]
    past = grades["runs"][ALL[0]]
    union = any(
        v["scores"][arm]["incidence"] for v in grades["runs"].values() for arm in ARMS
    )
    generated = {}
    raw = {}
    for k in PLANS:
        plan = pred["plans"][k]
        status = tally(plan, target, original["actions"])
        values = {f: status[f] for f in METRICS}
        r = diagnostic(plan, truth)
        if k == "original" and (
            values != past["scores"]["typed"] or r != past["rules"]["typed"]
        ):
            raise ValueError("Different original grade")
        raw[k] = r
        rules = r["mode" if k == "marginal" else "operations"]
        graph = values["incidence"]
        full = rules["complete"]
        generated[k] = dict(
            **values,
            failed=1 - values["valid"],
            novel_hit=int(graph and not union),
            outside=int(not union),
            target=rules["target"],
            pred=rules["pred"],
            match=rules["match"],
            hits=rules["three"],
            complete=full,
            named=rules["full_rule"],
            mode_hits=r["mode"]["three"],
            mode_named=r["mode"]["full_rule"],
            graph_missing=int(graph and not full),
            graph_wrong=int(graph and full and not rules["full_rule"]),
            graph_success=int(graph and rules["full_rule"]),
        )
    fixed = {"original": raw["original"]["operations"], "mode": raw["original"]["mode"]}
    for k in FIXED:
        q = diagnostic({**original, "operations": pred["readers"][k]}, truth)
        if any(
            q["mode"][f] != fixed["mode"][f]
            for f in ("three", "target", "pred", "match", "full_rule")
        ):
            raise ValueError("Changed mode")
        fixed[k] = q["operations"]
    fixed = {
        k: {
            f: r[f]
            for f in (
                "target",
                "pred",
                "match",
                "three",
                "complete",
                "full_rule",
                "other_match",
                "other_hits",
            )
        }
        for k, r in fixed.items()
    }
    return dict(
        generated=generated,
        fixed=fixed,
        **{k: grades[k] for k in ("unseen", "novel", "group")},
    )


def probes(root, src, m, refs):
    p = root / "typed_draw"
    _, old = inputs(p, "all", "plan_typed_links")
    cfg = read(root / "regional_fit/all/done.json")
    truth = graphs([structure(json.loads(r["geometry_text"])) for r in refs])
    actual = graphs(
        [named(checked(p, old, i)["plans"]["typed"]) for i in range(1, 501)]
    )
    mats = {}
    for k in ANALYSIS:
        path = src / (k + ".npy")
        if digest(path) != m["logits"][k]:
            raise ValueError("Changed raw scores")
        z = np.load(path, allow_pickle=False)
        mat, valid = masses(cfg["keys"], cfg["vocab"], z, truth)
        chosen, ok = masses(cfg["keys"], cfg["vocab"], z, actual)
        if not all(valid) or not all(ok):
            raise ValueError("Unsupported categories")
        mats[k] = (mat, chosen)
    return truth, actual, mats


def compare(i, wrong, bank):
    truth, actual, mats = bank
    if not wrong["miss"]:
        return {}
    js = [j for j, r in enumerate(truth) if key(r) == key(actual[i])]
    if [j + 1 for j in js] != wrong["peers"]:
        raise ValueError("Changed counterparts")
    other = (i + 250) % 500
    result = {}
    for k, (mat, choices) in mats.items():
        diff = mat[i, i] - choices[i, i]
        pairs = [margins(mat, i, j) for j in js]
        if k == "original" and (
            not np.allclose(diff, wrong["delta"], atol=TOL, rtol=0)
            or pairs != wrong.get("actual", [])
        ):
            raise ValueError("Changed original margins")
        result[k] = {
            "delta": float(diff.sum()),
            "shift": float((mat[other, i] - choices[other, i]).sum()),
            "pairs": pairs,
        }
    return result


def effects(rows):
    data = []
    contrasts = [
        ("generated", "typed", k, m)
        for k in ("original", "marginal", "shuffled")
        for m in ("incidence", "named")
    ]
    contrasts += [("fixed", "intact", k, "full_rule") for k in READERS if k != "intact"]
    x = np.array([[r[f][a][m] - r[f][b][m] for f, a, b, m in contrasts] for r in rows])
    for (f, a, b, m), d, (avg, lo, hi), c in zip(
        contrasts, x.T, interval(x), cluster([r["group"] for r in rows], x), strict=True
    ):
        data.append(
            {
                "test": f,
                "arm": a,
                "control": b,
                "metric": m,
                "up": int(sum(d > 0)),
                "down": int(sum(d < 0)),
                "delta_ppm": avg,
                "lo": lo,
                "hi": hi,
                "groups": c["groups"],
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return data


def tables(rows, first):
    scores, readers, confusions = [], [], []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed support")
        if not g:
            continue
        base = {"support": tag, "n": len(g)}
        for f, methods, out, metric in (
            ("generated", PLANS, scores, "incidence"),
            ("fixed", READERS, readers, "full_rule"),
        ):
            for k in methods:
                v = [r[f][k] for r in g]
                diff = [r[f][k][metric] - r[f]["original"][metric] for r in g]
                out.append(
                    dict(
                        **base,
                        method=k,
                        up=diff.count(1),
                        down=diff.count(-1),
                        **{h: sum(a[h] for a in v) for h in v[0]},
                    )
                )
        for k in ANALYSIS:
            bad = [r["probe"][k] for r in g if r["probe"]]
            pairs = [[verdict(z) for z in a["pairs"]] for a in bad if a["pairs"]]
            stats = {
                t: ppm([sum(p[t] for p in v) / len(v) for v in pairs])
                for t in ("single", "both", "same", "swap", "rotated")
            }
            confusions.append(
                dict(
                    **base,
                    method=k,
                    miss=len(bad),
                    truth=sum(a["delta"] > TOL for a in bad),
                    shifted=sum(a["shift"] > TOL for a in bad),
                    matched=len(pairs),
                    **stats,
                )
            )
    t = {
        "regional_scores.csv": scores,
        "regional_readers.csv": readers,
        "regional_confusions.csv": confusions,
    }
    if not first:
        t["regional_effects.csv"] = effects(rows)
    return t


def run(root, paired, refs, first, published):
    private(root)
    src = root / "regional_draw"
    m, idx = inputs(src, "all", "decode_regional_programs")
    old = root / "typed_repeat_grade"
    q, prior = inputs(old, "all", "repeat_typed_grade")
    errors = root / "realized_graphs"
    p, ei = inputs(errors, "all", "audit_realized_graphs")
    b, bi = inputs(root / "typed_grade", "all", "grade_typed_links")
    if not (
        m["fit"] == FIT == digest(root / "regional_fit/all/done.json")
        and m["plan"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
        and b["draw"] == m["base"] == FROZEN[0]
        and q["predictions"] == FROZEN[1]
        and p["refs"] == b["refs"] == digest(refs)
        and p["grade"] == digest(old / "all/done.json")
        and q["baseline"] == digest(root / "typed_grade/all/done.json")
    ):
        raise ValueError("Unmatched inputs")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": m["plan"],
        "helpers": signature(
            (
                "audit_graph_exchange",
                "audit_realized_graphs",
                "grade_typed_links",
                "grade_conditional_links",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "repeat_typed_grade",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "decode_regional_programs",
                "marginal_draw",
            )
        ),
        "refs": b["refs"],
        "paired": m["paired"],
        "predictions": digest(src / "all/done.json"),
        "errors": digest(errors / "all/done.json"),
        "prior": p["grade"],
    }
    truth = cohort(paired, refs)
    bank = probes(root, src, m, truth)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        pred = checked(src, idx, i)
        base = checked(root / "typed_grade", bi, i)
        history = checked(old, prior, i)
        err = checked(errors, ei, i)
        if (
            base["input"][0] != pred["input"]
            or history["input"][1] != bi[name]
            or err["novel"] != history["novel"]
        ):
            raise ValueError("Different case")
        v = score_row(pred, truth[i - 1], history)
        probe = compare(i - 1, err["runs"][ALL[0]]["typed"], bank)
        rows.append(
            dict(rank=i, input=[idx[name], prior[name], ei[name]], probe=probe, **v)
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "regional_grade"
    t = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, t)
    part = "first" if first else "all"
    before, files = inputs(out, part, Path(__file__).stem)
    if before != meta:
        raise ValueError("Different study")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Different case grade")
    for k, v in t.items():
        path = out / part / k
        if (
            render(v) != path.read_bytes()
            or published
            and render(v) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different metrics")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
