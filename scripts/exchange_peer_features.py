"""Exchange whole amount predictions only within identical generated actions and roles."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_gather_peers import confirmed
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from train_gather_peers import MODES

from sewable.gen.stitch_program import compact, expand

DRAWS = 10000


def key(path, rules):
    if path["status"] != "ok" or not any(rules):
        raise ValueError("Missing proposals")
    return (tuple(path["actions"]), tuple(c[1] + 1 if c else 0 for c in rules))


def permutations(n, seed):
    if n < 2:
        raise ValueError("Singleton")
    return np.random.default_rng(seed).random((DRAWS, n)).argsort(axis=1)


def evaluate(matrix, orders):
    # For each target the identity source is the diagonal. Keep the design intact.
    n = len(matrix)
    if matrix.shape != (n, n, 2):
        raise ValueError("Bad exchange table")
    idx = np.arange(n)
    return matrix[idx, idx].sum(0), matrix.sum(1).mean(0), matrix[idx, orders].sum(1)


def totals(values, count):
    obs, avg, perm = values
    delta = obs - avg
    prob = ((abs(perm - avg) >= abs(delta) - 1e-9).sum(0) + 1) / (len(perm) + 1)
    return {
        "hits": int(obs[0]),
        "expected_milli": round(1000 * avg[0]),
        "hit_p_ppm": round(1e6 * prob[0]),
        "mae_um": round(1000 * obs[1] / count),
        "expected_um": round(1000 * avg[1] / count),
        "mae_p_ppm": round(1e6 * prob[1]),
    }


def matrix(rows, subset, mode):
    n = len(rows)
    m = np.zeros((n, n, 2))
    for i, t in enumerate(rows):
        for v in t["items"]:
            if subset not in v["scopes"]:
                continue
            slot = v["slot"]
            offered = np.array([1 / src["rules"][mode][slot][2] for src in rows])
            error = (offered - v["u"]) * v["d"]
            if abs(error[i] - v["error"][mode]) > 1e-7:
                raise ValueError("Wrong diagonal")
            m[i, :, 0] += abs(error) <= 3
            m[i, :, 1] += abs(error)
    return m


def summarize(groups, n):
    records = []
    for subset in ("other", "modal", "outside", "inside"):
        splits = [
            v
            for v in groups
            if len(v) > 1 and any(subset in x["scopes"] for r in v for x in r["items"])
        ]
        if not splits:
            continue
        targets = [
            [t for t in r["items"] if subset in t["scopes"]] for v in splits for r in v
        ]
        num = sum(map(len, targets))
        for mode in MODES:
            total = [np.zeros(2), np.zeros(2), np.zeros((DRAWS, 2))]
            for v in splits:
                perm = permutations(len(v), 1212 + v[0]["rank"])
                for a, b in zip(
                    total, evaluate(matrix(v, subset, mode), perm), strict=True
                ):
                    a += b
            records.append(
                {
                    "n": n,
                    "subset": subset,
                    "method": mode,
                    "groups": len(splits),
                    "sources": len(targets),
                    "targets": sum(bool(x) for x in targets),
                    "seams": num,
                    **totals(total, num),
                }
            )
    return {"summary.csv": records} if records else {}


def run(blind, base, baseline, pred, audit, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    pm, pf = inputs(pred, part, "predict_peer_features")
    am, af = inputs(audit, part, "audit_peer_features")
    paths = read(blind / "prefix/paths.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(paths) != 500
        or pm["blind"] != digest(blind / "done.json")
        or am["prediction"] != digest(pred / "protocol.json")
        or am["baseline"] != digest(baseline / "all/done.json")
        or am["base"] != digest(base / "all/done.json")
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(audit / "protocol.json"),
            "helpers": signature(
                (
                    "grade_gather_peers",
                    "audit_peer_features",
                    "predict_peer_features",
                    "score_stitch_program",
                    "draw_port_stream",
                    "direct_gather_mode",
                    "compare_vertex_transfer",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(audit / part / "done.json")},
    )
    files = {}
    blocks = defaultdict(list)
    for i in range(1, n + 1):
        b, g, p, a = [
            checked(root, h, i)
            for root, h in ((base, bf), (baseline, gf), (pred, pf), (audit, af))
        ]
        f = out / f"case_{i:03d}.json"
        if a["input"] != pf[f.name] or not p["base"] == g["input"] == bf[f.name]:
            raise ValueError("Wrong pair")
        row = {
            "rank": i,
            "input": af[f.name],
            "source": stamp,
            "items": [],
            "rules": p["rules"],
        }
        if p["graph"]:
            obj = b["independent"]["drawing"]["geometry"]
            pat = parse_output(compact(obj), "geometry")[0]
            rules = p["rules"]["peers"]
            truth = confirmed(
                g["proof"]["independent"]["initial"]["ops"], expand(obj, rules)
            )
            for v in a["items"]:
                t = truth[v["slot"]]
                row["items"].append(
                    {**v, "u": 1 / t[3], "d": float(pat.edge(tuple(t[1])).length())}
                )
            blocks[key(paths[i - 1], rules)].append(row)
        record_json(f, row)
        files[f.name] = digest(f)
    if n == 500 and (
        len(blocks),
        sum(len(x) > 1 for x in blocks.values()),
        sum(len(x) for x in blocks.values() if len(x) > 1),
    ) != (271, 37, 115):
        raise ValueError("Group mismatch")
    finish(out, part, files, summarize(list(blocks.values()), n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("blind", "base", "baseline", "pred", "audit", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
