"""Score fixed draws with direct image interventions on the gather head only."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_peer_features import DRAWS, evaluate, permutations, totals
from grade_gather_peers import FIELDS_COMPARE, confirmed, grade_one, summarize
from grade_peer_features import affinity_matches
from grade_stitch_vertex import sealed
from predict_image_amount import NAMES, helpers
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand


def targets(b, old, src):
    if not src["graph"]:
        return []
    obj = b["independent"]["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    truth = old["proof"]["independent"]["initial"]["ops"]
    matches = confirmed(truth, expand(obj, src["rules"]["single"]))
    out = []
    for k, slot in enumerate(src["graph"]["slots"]):
        if slot in matches:
            t = matches[slot]
            out.append(
                (
                    k,
                    1 / t[3],
                    float(p.edge(tuple(t[1])).length()),
                    "modal" if round(t[3], 5) == 1.1 else "other",
                )
            )
    return out


def errors(items, pred, scope):
    v = np.array([(pred[k] - u) * d for k, u, d, s in items if s == scope])
    if not np.isfinite(v).all():
        raise ValueError("Invalid prediction")
    return np.array([(abs(v) <= 3).sum(), abs(v).sum()], float)


def exchange(records, n):
    blocks = defaultdict(list)
    for rank, r in enumerate(records, 1):
        if r["donors"]:
            members = tuple(sorted(map(int, r["donors"])))
            if rank not in members:
                raise ValueError("Missing self")
            blocks[members].append(rank)
    if any(tuple(v) != k for k, v in blocks.items()):
        raise ValueError("Broken group")
    controls = []
    swaps = []
    for scope in ("other", "modal"):
        for m, arm in NAMES.items():
            sums = np.zeros((2, 2))
            count = 0
            total = [np.zeros(2), np.zeros(2), np.zeros((DRAWS, 2))]
            num = ns = nt = ng = 0
            for ids in blocks:
                a = np.zeros((len(ids), len(ids), 2))
                sizes = []
                for i, j in enumerate(ids):
                    r = records[j - 1]
                    sizes.append(sum(t[3] == scope for t in r["items"]))
                    for k, d in enumerate(ids):
                        a[i, k] = errors(r["items"], r["donors"][str(d)][m], scope)
                    if m == "single" and not np.all(a[i] == a[i, i]):
                        raise ValueError("Endpoint changed")
                    sums[0] += a[i, i]
                    sums[1] += errors(r["items"], r["shifted"][m], scope)
                    if scope == "other" and (
                        sizes[-1] != r["local"][m]["eligible"]
                        or a[i, i, 0] != r["local"][m]["within"]
                        or abs(a[i, i, 1] * 1000 - r["local"][m]["error_um"])
                        > sizes[-1] * 0.51
                    ):
                        raise ValueError("Lost match")
                count += sum(sizes)
                if len(ids) < 2 or not sum(sizes):
                    continue
                num += sum(sizes)
                ng += 1
                ns += len(ids)
                nt += sum(bool(s) for s in sizes)
                for v, w in zip(
                    total,
                    evaluate(a, permutations(len(ids), 1212 + ids[0])),
                    strict=True,
                ):
                    v += w
            if n == 500 and scope == "other" and (count, num, ng) != (711, 217, 30):
                raise ValueError("Changed support")
            if count:
                for k, c in enumerate(("aligned", "shifted")):
                    controls.append(
                        {
                            "n": n,
                            "subset": scope,
                            "method": arm,
                            "control": c,
                            "seams": count,
                            "hits": int(sums[k, 0]),
                            "mae_um": round(1000 * sums[k, 1] / count),
                        }
                    )
            if num:
                swaps.append(
                    {
                        "n": n,
                        "subset": scope,
                        "method": arm,
                        "groups": ng,
                        "sources": ns,
                        "targets": nt,
                        "seams": num,
                        **totals(total, num),
                    }
                )
    return {k: t for k, t in [("controls.csv", controls), ("exchange.csv", swaps)] if t}


def tables(rows, records):
    result = summarize(rows)
    result.pop("associations.csv", None)
    # Complete the three pairwise comparisons in the original summary.
    for tag, g in groups(rows):
        a, b = "shuffled", "single"
        delta = np.array(
            [[r["stats"][a][k] - r["stats"][b][k] for k in FIELDS_COMPARE] for r in g],
            float,
        )
        for j, k in enumerate(FIELDS_COMPARE):
            if k.endswith("_ppm"):
                delta[:, j] /= 1e6
        for k, z, ci in zip(FIELDS_COMPARE, delta.T, interval(delta), strict=True):
            result["pairs.csv"].append(effect(tag, a, b, k, z, ci))
    for table in result.values():
        for t in table:
            for k in ("method", "control"):
                if k in t:
                    t[k] = NAMES.get(t[k], t[k])
    for r, t in zip(records, rows, strict=True):
        r["local"] = t["local"]
    result.update(exchange(records, len(rows)))
    return result


def run(paired, refs, base, baseline, original, pred, out, first, workers, through):
    part = "first" if first else "all"
    n = 8 if first else 500
    bm, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_receiver")
    om, of = inputs(original, "all", "predict_gather_peers")
    pm = read(pred / "protocol.json")
    if through:
        if first or not 8 <= through <= 500:
            raise ValueError("Invalid prefix")
        n = through
        pf = {
            f"case_{i:03d}.json": digest(pred / f"case_{i:03d}.json")
            for i in range(1, n + 1)
        }
    else:
        pf = sealed(pred, part)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (pm["small"] and not first)
        or pm["graph"] != om["fit"]
        or pm["arms"] != NAMES
        or om["base"] != pm["base"]
        or pm["helpers"] != helpers()
        or pm["code"] != digest(Path(__file__).with_name("predict_image_amount.py"))
        or not bm["paired"] == pm["paired"] == digest(paired / "paired.json")
        or len(pf) != n
        or gm["refs"] != digest(refs)
        or gm["input"] != digest(base / "protocol.json")
        or not read(baseline / "input_all.json")["input"]
        == pm["base"]
        == digest(base / "all/done.json")
        or any(digest(Path("sewable/eval") / k) != h for k, h in gm["checks"].items())
    ):
        raise ValueError("Unpaired files")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "predict_image_amount",
                        "grade_peer_features",
                        "exchange_peer_features",
                        "predict_peer_features",
                        "grade_receiver",
                        "grade_gather_peers",
                        "train_peer_features",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                        "free_boundary_lengths",
                        "train_gather_peers",
                        "grade_inverse_gather",
                        "grade_port_stream",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "original": digest(original / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    if not through:
        record_json(
            out / f"input_{part}.json",
            {"source": stamp, "input": digest(pred / part / "done.json")},
        )
    tasks = []
    records = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        affinity_matches(src, checked(original, of, i), False)
        old = checked(baseline, gf, i)
        if not src["base"] == old["input"] == bf[f.name]:
            raise ValueError("Changed input drawing")
        if not through:
            records.append(
                {
                    "donors": src["donors"],
                    "shifted": src["shifted"],
                    "items": targets(checked(base, bf, i), old, src),
                }
            )
        tasks.append(
            (
                ref,
                checked(base, bf, i),
                old,
                src,
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "input": pf[f.name],
                    "unseen": old["unseen"],
                },
            )
        )
    files = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, name, h) in enumerate(pool.map(grade_one, tasks), 1):
            files[name] = h
            rows.append(row)
            if i % 50 == 0:
                print(i, flush=True)
    if len(files) != n:
        raise ValueError("Lost designs")
    if not through:
        finish(out, part, files, tables(rows, records))
    else:
        print("cached", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "original", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--through", type=int, default=0)
    run(**vars(ap.parse_args()))
