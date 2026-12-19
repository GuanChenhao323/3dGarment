"""Audit local operation delivery without changing any generated pattern or match."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/panel-stars.md")
ARMS = ("original", "mode", "equal", "joint", "m_mode")
SOURCES = {
    "forest_patterns": "draw_forest_programs",
    "forest_verification": "grade_forest_programs",
    "interval_drawings": "draw_interval_programs",
    "interval_verification": "grade_interval_programs",
}
STAGES = ("initial", "stable", "requests", "reference", "self_ok", "passed", "geometry")


def stars(pairs):
    out = defaultdict(set)
    for key in pairs:
        for p, _ in key:
            out[p].add(key)
    return dict(out)


def assess_panels(target, generated, links, after, hit, over, own, cut):
    """Each target and generated star must share the entire incident set."""
    root = stars(target)
    # Only set membership is undirected. Keep the ordered endpoints for
    # orientation of the transferred donor and the pre/post comparison.
    source = stars(pair(*edge) for edge in generated)
    if len({pair(*edge) for edge in generated}) != len(generated):
        raise ValueError("Repeated generated seam")
    maps = {}
    reverse = {}
    matched = {}
    stable = set()
    for key, prior, now in zip(generated, links, after, strict=True):
        if prior is None:
            continue
        gt = pair(*prior)
        if gt in matched or gt not in target:
            raise ValueError("Duplicate or unexpected reference")
        for (a, _), (b, _) in zip(key, prior, strict=True):
            if maps.setdefault(b, a) != a or reverse.setdefault(a, b) != b:
                raise ValueError("Conflicting assignment")
        matched[gt] = pair(*key)
        if prior == now:
            stable.add(gt)
    out = {k: [] for k in STAGES}
    for p, group in root.items():
        if not (
            group <= matched.keys() and {matched[t] for t in group} == source[maps[p]]
        ):
            continue
        out["initial"].append(p)
        if not group <= stable:
            continue
        out["stable"].append(p)
        ref_ok = group.isdisjoint(over)
        if ref_ok and not cut:
            out["geometry"].append(p)
        if not group <= hit:
            continue
        out["requests"].append(p)
        if not ref_ok:
            continue
        out["reference"].append(p)
        if not group.isdisjoint(own):
            continue
        out["self_ok"].append(p)
        if not cut:
            out["passed"].append(p)
    return out


def resolve(proof, name):
    value = proof[str(name)]
    if "owner" in value:
        value = proof[value["owner"]]
    return value


def evaluate_entry(target, obj, entry, initial, final, stats, p):
    if not stats["valid"] or entry["solution"]["status"] != "ok":
        raise ValueError("Different archive: expected all valid")
    q = restore(p, **entry["solution"]["step"])
    cut = int(bool(failures(q)))
    ops = expand(obj, entry["rules"])
    hit = set()
    wrong = set()
    own = set()
    bad = set()
    links = []
    after = []
    generated = []
    oracle = {pair(*op[1:3]): (i, op) for i, op in enumerate(initial["ops"])}
    for i, (s, r, pre, post) in enumerate(
        zip(
            obj["stitches"],
            ops,
            initial["correspondence"],
            final["rematch"]["correspondence"],
            strict=True,
        )
    ):
        if i != pre["stitch"] or i != post["stitch"]:
            raise ValueError("Wrong stitch")
        a, b = map(tuple, s[:2])
        generated.append((a, b))
        links.append(pre["gt"])
        after.append(post["gt"])
        if residual(q, r) > 3:
            bad.add(i)
        if pre["gt"] is None:
            continue
        key = pair(*pre["gt"])
        k, d, v, l = target[key]
        if pre["source"] != "gt_match" or k != pre["type"]:
            raise ValueError("Changed intent")
        direction = a if tuple(pre["gt"][0]) == d else b
        if agreement(k, v, l, r, direction).get("three"):
            hit.add(key)
        pos, op = oracle[pair(a, b)]
        if residual(q, op) > 3:
            wrong.add(pos)
        if i in bad:
            own.add(key)
    if sorted(wrong) != final["over"]:
        raise ValueError("Changed over-tolerance requests")
    for k, n in {
        "matched": sum(t is not None for t in links),
        "hits": len(hit),
        "self_bad": len(bad),
        "over": len(wrong),
        "t1_fail": cut,
        "lost": sum(
            a is not None and b is None for a, b in zip(links, after, strict=True)
        ),
        "reassigned": sum(
            a is not None and b is not None and a != b
            for a, b in zip(links, after, strict=True)
        ),
    }.items():
        if stats[k] != n:
            raise ValueError(("Score mismatch", k, n, stats[k]))
    over = {
        pair(*tr)
        for g, tr in zip(generated, links, strict=True)
        if tr is not None and oracle[pair(*g)][0] in wrong
    }
    return assess_panels(target, generated, links, after, hit, over, own, cut)


def evaluate(ref, d, o, b, v):
    target = expected(*reference(ref))
    panels = stars(target)
    directed = [
        p
        for p, group in panels.items()
        if any(target[t][0] != "seam_equal" for t in group)
    ]
    entries = d["entries"] + b["fresh"]
    cache = {}
    generated = {}
    results = {}
    for s in ALL:
        results[s] = {}
        base = d["entries"][d["runs"][s]["original"]]["draft"]
        for arm in ARMS:
            j = (b if arm == "joint" else d)["runs"][s][arm]
            entry = entries[j]
            u = entry["draft"]
            if u != base and arm != "m_mode":
                raise ValueError("Different initial drawing")
            stats = v["scores"][s][arm]
            if j not in cache:
                obj = d["drawings"][u]["geometry"]
                if u not in generated:
                    generated[u] = parse_output(compact(obj), "geometry")[0]
                initial = o["proofs"][u]["initial"]
                proof = o["proofs"][u] if j < len(d["entries"]) else v["proofs"][str(u)]
                final = resolve(proof["final"], j)
                record = evaluate_entry(
                    target, obj, entry, initial, final, stats, generated[u]
                )
                if stats["complete"] and set(record["initial"]) != set(panels):
                    raise ValueError("Complete correspondence lost a panel")
                if (
                    stats["joint"]
                    and not (stats["lost"] or stats["reassigned"])
                    and set(record["passed"]) != set(panels)
                ):
                    raise ValueError("Stable joint success lost a panel")
                cache[j] = stats, {**record, "joint": stats["joint"]}
            if stats != cache[j][0]:
                raise ValueError("Different reused result")
            results[s][arm] = cache[j][1]
    return {"panels": sorted(panels), "directed": sorted(directed), "results": results}


def tables(rows, first):
    scores = []
    effects = []
    for label, n in SUPPORT.items():
        cohort_rows = [r for r in rows if label == "all" or r[label]]
        if not first and len(cohort_rows) != n:
            raise ValueError("Wrong denominator")
        if not cohort_rows:
            continue
        for subset in ("panels", "directed"):
            targets = [set(r[subset]) for r in cohort_rows]
            size = np.array([len(t) for t in targets])
            info = {
                "support": label,
                "subset": subset,
                "n": len(size),
                "eligible": int(np.count_nonzero(size)),
                "target": int(size.sum()),
            }
            delta = []
            controls = []
            for s in ALL:
                base = [r["results"][s]["original"] for r in cohort_rows]
                diffs = []
                for k in ARMS:
                    selected = [r["results"][s][k] for r in cohort_rows]
                    total = {
                        f: sum(
                            len(t.intersection(z[f]))
                            for t, z in zip(targets, selected, strict=True)
                        )
                        for f in STAGES
                    }
                    diff = {
                        f: [
                            (len(t.intersection(a[f])) - len(t.intersection(b[f])))
                            / max(len(t), 1)
                            for t, a, b in zip(targets, base, selected, strict=True)
                        ]
                        for f in ("passed", "geometry")
                    }
                    gain = sum(
                        len(t.intersection(a["passed"]).difference(b["passed"]))
                        for t, a, b in zip(targets, base, selected, strict=True)
                    )
                    loss = sum(
                        len(t.intersection(b["passed"]).difference(a["passed"]))
                        for t, a, b in zip(targets, base, selected, strict=True)
                    )
                    scores.append(
                        dict(
                            **info,
                            seed=s,
                            reader=k,
                            **total,
                            gain=gain,
                            loss=loss,
                            joint=sum(z["joint"] for z in selected),
                        )
                    )
                    if k != "original":
                        for f, d in diff.items():
                            if s == ALL[0]:
                                controls.append((k, f))
                            diffs.append(d)
                delta.append(diffs)
            if not first:
                change = np.array(delta).mean(0).T
                pooled = cluster([r["group"] for r in cohort_rows], change)
                for (k, f), (avg, lo, hi), group in zip(
                    controls, interval(change), pooled, strict=True
                ):
                    effects.append(
                        dict(
                            **info,
                            control=k,
                            metric=f,
                            delta_ppm=avg,
                            lo_ppm=lo,
                            hi_ppm=hi,
                            groups=group["groups"],
                            group_lo=group["lo_ppm"],
                            group_hi=group["hi_ppm"],
                        )
                    )
    data = {"panelstar_scores.csv": scores}
    if effects:
        data["panelstar_effects.csv"] = effects
    return data


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    info = src["interval_verification"][0]
    if not (
        info["paired"] == digest(paired / "paired.json")
        and info["refs"] == digest(refs)
        and all(
            info["inputs"][k] == h
            for k, h in hashes.items()
            if k != "interval_verification"
        )
    ):
        raise ValueError("Wrong origins")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "inputs": hashes,
        "refs": info["refs"],
        "paired": info["paired"],
        "helpers": signature(
            (
                *SOURCES.values(),
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "free_boundary_lengths",
                "guard_cut_geometry",
                "solve_local_seam_graph",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, o, b, v = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(
            v["input"][k] != h for k, h in ids.items() if k != "interval_verification"
        ):
            raise ValueError("Wrong drawing")
        rows.append(
            dict(
                rank=i,
                input=ids,
                **evaluate(truth[i - 1], d, o, b, v),
                **{k: v[k] for k in ("unseen", "novel", "group")},
            )
        )
        if i % 50 == 0:
            print(i, flush=True)
    out = root / "panel_stars_v2"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
