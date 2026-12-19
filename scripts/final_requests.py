"""Grade all final target instructions without requiring identity across projection."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from agreed_uncertainty import GRADE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_agreed_values import DRAWS, TARGETS
from paired8_transfer import load_sources, parse_output, private, reconstruct, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from seam_fragments import signature
from shared_targets import GROUPS, METHODS, request, scope, strict
from solve_local_seam_graph import residual

from sewable.eval.sewability import intent_transfer

PLAN = Path("docs/final-stitch-targets.md")
ARMS = (*METHODS, "X")
PAIRS = (("E", "G"), ("E", "P"), ("E", "Q"), ("X", "P"), ("X", "E"))
CATEGORIES = ("stable", "new", "swapped", "different")


def outcome(before, j, unchanged, tracked):
    if unchanged != tracked:
        raise ValueError("Stable pass mismatch")
    if unchanged:
        return "stable"
    if before is None:
        return "new"
    return "swapped" if before == j else "different"


def hits(p, ops, initial, post, labels, baseline):
    owners = {pair(*z["gt"]): z["stitch"] for z in initial if z["gt"]}
    predicted = {pair(*op[1:3]): op for op in ops}
    found = {}
    for j, (s, r, t) in enumerate(zip(p.stitches, initial, post, strict=True)):
        if r["stitch"] != j or t["stitch"] != j:
            raise ValueError("Index drift")
        op = predicted.pop(pair(s.a, s.b))
        if not t["gt"]:
            continue
        key = pair(*t["gt"])
        if key in found or t["source"] != "gt_match":
            raise ValueError("Nonunique or non-independent match")
        label = labels[key]
        ref = request(label, t, s)
        agreed = agreement(label[0], label[2], label[3], op, tuple(ref[1]))
        length = bool(residual(p, ref) <= 3)
        correct = bool(agreed.get("three"))
        passed = length and correct and residual(p, op) <= 3
        category = (
            outcome(owners.get(key), j, r["gt"] == t["gt"], key in baseline)
            if passed
            else None
        )
        found[key] = {
            "length": length,
            "correct": correct,
            "pass": category,
            "index": j,
        }
    if predicted or baseline != {k for k, v in found.items() if v["pass"] == "stable"}:
        raise ValueError("Lost tracked passes")
    return found


def one_design(d, g, texts, ref, base, ex, rec):
    truth = reference(ref)
    labels = expected(*truth)
    if len(labels) != len(base["targets"]):
        raise ValueError("Different reference")
    rows = {}
    tracked = {m: set() for m in ARMS}
    for u, v in zip(base["targets"], ex["targets"], strict=True):
        k = pair(*u["ref"])
        if (
            k in rows
            or labels[k][0] != u["kind"]
            or any(u[z] != v[z] for z in ("kind", "nonmodal", "P", "E"))
        ):
            raise ValueError("Changed seam labels")
        rows[k] = {z: u[z] for z in ("ref", "kind", "nonmodal")}
        for m in ARMS:
            if strict(v[m] if m == "X" else u[m]):
                tracked[m].add(k)
    counts = {}
    for arm in ("geometry", "program"):
        item = d["drawings"][arm]
        p = None if "invalid" in item else parse_output(texts[arm], arm)[0]
        proof = g["proof"][arm]
        for m, (source, method) in {**METHODS, "X": ("program", rec["use"])}.items():
            if source != arm:
                continue
            counts[m] = 0 if p is None else len(p.stitches)
            if p is None:
                if tracked[m] or (m == "X" and rec["use"] != "rejected"):
                    raise ValueError("Invalid rejection")
                found = {}
            else:
                variants = (
                    {"new": rec["solution"]} if method == "new" else item["variants"]
                )
                q, ops = reconstruct(p, variants, method)
                if method == "new":
                    post = intent_transfer(q, *truth)[1]["per_stitch"]
                else:
                    z = proof["post"][method]
                    if "owner" in z:
                        z = proof["post"][z["owner"]]
                    post = z["correspondence"]
                found = hits(q, ops, proof["initial"], post, labels, tracked[m])
            for key, t in rows.items():
                t[m] = found.get(key)
    return {"counts": counts, "targets": list(rows.values())}


def passes(t, m, mode):
    v = t[m]
    return bool(v and (v["pass"] == "stable" if mode == "tracked" else v["pass"]))


def f1(row, m, mode):
    n = len(row["targets"])
    return 2 * sum(passes(t, m, mode) for t in row["targets"]) / (n + row["counts"][m])


def scores(rows, m, group):
    scope_rows = [[t for t in r["targets"] if scope(t, group)] for r in rows]
    g = [t[m] for group_rows in scope_rows for t in group_rows]
    present = [z for z in g if z]
    statuses = Counter(z["pass"] for z in present)
    out = {
        "method": m,
        "group": group,
        "n": len(g),
        "matched": len(present),
        "instruction": sum(z["correct"] for z in present),
        "length": sum(z["length"] for z in present),
        **{k: statuses[k] for k in CATEGORIES},
        "final": sum(statuses[k] for k in CATEGORIES),
    }
    return out


def details(rows, m, mode):
    n = extra = total = 0
    for r in rows:
        z = sum(passes(t, m, mode) for t in r["targets"])
        total += r["counts"][m]
        if z == len(r["targets"]):
            n += 1
            extra += int(r["counts"][m] > z)
    return {
        "method": m,
        "mode": mode,
        "n": len(rows),
        "predicted": total,
        "mean_f1": round(sum(f1(r, m, mode) for r in rows) / len(rows), 6),
        "all_targets": n,
        "extra": extra,
        "exact_count": n - extra,
    }


def compare(rows, a, b, mode, w):
    def single(row):
        g = row["targets"]
        left = [passes(t, a, mode) for t in g]
        right = [passes(t, b, mode) for t in g]
        gain = sum(i and not j for i, j in zip(left, right, strict=True))
        loss = sum(j and not i for i, j in zip(left, right, strict=True))
        common = sum(
            (int(i) - int(j))
            for i, j, t in zip(left, right, g, strict=True)
            if t[a] and t[b]
        )
        return [len(g), gain, loss, common, f1(row, a, mode) - f1(row, b, mode)]

    mat = np.array([single(r) for r in rows])
    n, gain, loss, common, delta = mat.sum(0)
    samples = w @ mat

    def summarize(value, s):
        lo, hi = np.percentile(100 * s, [2.5, 97.5])
        return [round(float(v), 4) for v in (100 * value, lo, hi)]

    pct = summarize((gain - loss) / n, (samples[:, 1] - samples[:, 2]) / samples[:, 0])
    f = summarize(delta / len(rows), samples[:, 4] / len(rows))
    return {
        "first": a,
        "second": b,
        "mode": mode,
        "gain": int(gain),
        "loss": int(loss),
        "net": int(gain - loss),
        "common_final_net": int(common),
        "exclusive_final_net": int(gain - loss - common),
        "points": pct[0],
        "lower": pct[1],
        "upper": pct[2],
        "f1_points": f[0],
        "f1_lower": f[1],
        "f1_upper": f[2],
    }


def tables(rows):
    if len(rows) != 500 or sum(len(r["targets"]) for r in rows) != 14266:
        raise ValueError("Wrong denominator")
    w = (
        np.random.default_rng(1212)
        .multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=10000)
        .astype(float)
    )
    modes = ("tracked", "final")
    return {
        "final_requests.csv": [scores(rows, m, g) for m in ARMS for g in GROUPS],
        "final_designs.csv": [details(rows, m, h) for m in ARMS for h in modes],
        "final_request_pairs.csv": [
            compare(rows, a, b, h, w) for a, b in PAIRS for h in modes
        ],
    }


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "final_requests"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    studies = (
        ("shared_targets", "shared_targets", TARGETS),
        ("grade_agreed_values", "grade_agreed_values", GRADE),
        ("agreed_values", "project_agreed_values", DRAWS),
    )
    sources = []
    for folder, script, h in studies:
        path = root / folder
        if digest(path / "all/done.json") != h:
            raise ValueError("Archive drift")
        sources.append((path, inputs(path, "all", script)[1]))
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "archives": [s[2] for s in studies],
        "helpers": signature(
            (
                "shared_targets",
                "paired8_transfer",
                "paired_program_peers",
                "grade_agreed_values",
                "score_rule_recovery",
                "score_stitch_program",
                "repair_rectangular_panels",
            )
        ),
        "modules": {
            k: digest(Path("sewable/eval", k + ".py"))
            for k in ("metrics", "sewability")
        },
    }

    def one(i, name):
        d, g, sig = source(i)
        base, ex, rec = [checked(folder, index, i) for folder, index in sources]
        ids = [index[name] for _, index in sources]
        if (
            sig != base["input"]
            or ex["input"] != [ids[2], ids[0]]
            or rec["input"] != sig["draw8"]
        ):
            raise ValueError("Unpaired inputs")
        return {
            "input": ids,
            **one_design(
                d,
                g,
                {k: v[i - 1] for k, v in texts.items()},
                truth[i - 1],
                base,
                ex,
                rec,
            ),
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
