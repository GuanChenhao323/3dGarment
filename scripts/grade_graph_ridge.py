"""Check the sealed image-based choices, then score supplied alternatives separately."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_graph_exchange import TOL, graphs, ppm, verdict
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from select_graph_ridge import METHODS, ORDER, SPEC, choose
from stitch_topology import structure

METRICS = ("incidence", "oriented", "exact", "named")


def answers(states, targets):
    categories = {}
    for i, (key, t) in enumerate(states):
        categories.setdefault(tuple(key), {})[t] = i
    rows = []
    for _, _, graph, _ in targets:
        if graph.keys() - categories.keys():
            raise ValueError("Unknown class")
        rows.append([d[graph.get(k)] for k, d in categories.items()])
    return np.array(rows)


def outcomes(grades):
    stats = []
    for s, k in ORDER:
        r = grades["runs"][s]
        q = r["scores"][k]
        if not q["valid"]:
            raise ValueError("Rejected plan")
        reader = "mode" if k == "marginal" else "operations"
        stats.append(
            {
                "incidence": q["incidence"],
                "oriented": q["oriented"],
                "exact": q["exact"],
                "named": r["rules"][k][reader]["full_rule"],
            }
        )
    return stats


def diagnostic(i, cats, truth, mat, prior, stats):
    out = {}
    n = len(mat)
    for t, (s, k) in enumerate(ORDER):
        r = prior["runs"][s][k]
        if r["miss"] != 1 - stats[t]["incidence"]:
            raise ValueError("Mismatched error")
        if not r["miss"]:
            continue
        d = mat[:, truth[i]].sum(1) - mat[:, cats[t]].sum(1)
        a = (i + n // 2) % n
        data = {"delta": float(d[i]), "rotated_delta": float(d[a])}
        if r["peers"]:
            js = np.asarray(r["peers"]) - 1
            if not (truth[js] == cats[t]).all():
                raise ValueError("Different counterpart")
            b = (js + n // 2) % n
            for name, u, v in (("ridge", d[i], -d[js]), ("rotated", d[a], -d[b])):
                data[name + "_both"] = float(np.mean((u > TOL) & (v > TOL)))
                data[name + "_swap"] = float(
                    np.mean(((u + v) > TOL) + 0.5 * (abs(u + v) <= TOL))
                )
            data["old_both"] = float(np.mean([verdict(z)["both"] for z in r["actual"]]))
        out[str(t)] = data
    return out


def tables(rows, first):
    overall = []
    details = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Cohort drift")
        if not g:
            continue
        for method in (*METHODS, "any"):
            base = [r["results"]["first"] for r in g]
            chosen = [r["results"][method] for r in g]
            d = {"support": tag, "method": method, "n": len(g)}
            for k in METRICS:
                diff = [a[k] - b[k] for a, b in zip(chosen, base, strict=True)]
                d.update(
                    {
                        k: sum(a[k] for a in chosen),
                        k + "_gain": diff.count(1),
                        k + "_loss": diff.count(-1),
                    }
                )
            overall.append(d)
        for t, (s, k) in enumerate(ORDER):
            wrong = [r["diag"][str(t)] for r in g if str(t) in r["diag"]]
            pairs = [r for r in wrong if "old_both" in r]
            metrics = {
                h: ppm([r[h] for r in pairs])
                for h in (
                    "old_both",
                    "ridge_both",
                    "rotated_both",
                    "ridge_swap",
                    "rotated_swap",
                )
            }
            details.append(
                dict(
                    support=tag,
                    arm=k,
                    seed=s,
                    n=len(g),
                    miss=len(wrong),
                    truth=sum(r["delta"] > TOL for r in wrong),
                    rotated=sum(r["rotated_delta"] > TOL for r in wrong),
                    ties=sum(abs(r["delta"]) <= TOL for r in wrong),
                    matched=len(pairs),
                    **metrics,
                )
            )
    return {"ridgegraph_scores.csv": overall, "ridgegraph_diagnostic.csv": details}


def run(root, paired, refs, first, published):
    private(root)
    src = root / "graph_ridge"
    base = root / "typed_repeat_grade"
    errors = root / "realized_graphs"
    m, files = inputs(src, "all", "select_graph_ridge")
    q, indices = inputs(base, "all", "repeat_typed_grade")
    e, ids = inputs(errors, "all", "audit_realized_graphs")
    if not (
        m["sources"] == e["sources"] == list(FROZEN)
        and q["predictions"] == FROZEN[1]
        and e["grade"] == digest(base / "all/done.json")
        and e["refs"] == digest(refs)
        and digest(paired / "paired.json") == m["paired"] == e["paired"]
        and m["plan"] == digest(SPEC)
        and m["fit"] == digest(src / "fit.json")
        and m["scores"] == digest(src / "scores.npy")
    ):
        raise ValueError("Unexpected sources")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "helpers": signature(
            (
                "select_graph_ridge",
                "audit_graph_exchange",
                "audit_realized_graphs",
                "repeat_typed_grade",
                "score_coupled_images",
                "marginal_draw",
                "stitch_topology",
            )
        ),
        "input": digest(src / "all/done.json"),
        "grade": e["grade"],
        "errors": digest(errors / "all/done.json"),
        "refs": e["refs"],
    }
    trained = read(src / "fit.json")
    if trained["files"]["mean"] != digest(src / "mean.npy"):
        raise ValueError("Bad prior")
    mat = np.load(src / "scores.npy", allow_pickle=False)
    avg = np.load(src / "mean.npy", allow_pickle=False)
    truth = answers(
        trained["states"],
        graphs(
            [structure(json.loads(r["geometry_text"])) for r in cohort(paired, refs)]
        ),
    )
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p = checked(src, files, i)
        a = checked(base, indices, i)
        r = checked(errors, ids, i)
        if (
            p["input"][1] != a["input"][0]
            or a["novel"] != r["novel"]
            or a["unseen"] != r["unseen"]
        ):
            raise ValueError("Mismatched rank")
        cats = np.array(p["cats"])
        which, val = choose(cats, mat[i - 1], mat[(i - 1 + 250) % 500], avg)
        if which != p["which"] or val != p["values"]:
            raise ValueError("Changed choice")
        stats = outcomes(a)
        results = {k: stats[v] for k, v in which.items()}
        results["any"] = {k: max(x[k] for x in stats) for k in METRICS}
        diag = diagnostic(i - 1, cats, truth, mat, r, stats)
        rows.append(
            {
                "rank": i,
                "input": [files[name], indices[name], ids[name]],
                "novel": a["novel"],
                "unseen": a["unseen"],
                "results": results,
                "diag": diag,
            }
        )
    out = root / "graph_ridge_grade"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    saved, index = inputs(out, part, Path(__file__).stem)
    if saved != meta:
        raise ValueError("Different experiment")
    for r in rows:
        if checked(out, index, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Different grade")
    for name, table in data.items():
        p = out / part / name
        if (
            render(table) != p.read_bytes()
            or published
            and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Different summary")
        print(name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
