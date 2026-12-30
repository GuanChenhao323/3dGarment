"""Independent grades for the sealed role support interventions on Program drawings."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_agreed_values import FIELDS, TARGETS, reason
from grade_stitch_addresses import assess
from paired8_transfer import load_sources, parse_output, private, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import get
from project_role_support import PLAN, combine, masks
from score_rule_recovery import expected
from seam_fragments import signature
from shared_targets import GROUPS, evaluate, strict, summary
from stitch_topology import contour_key, structure

DRAWS = "bca4b4e7031a994003c11ee888d4dbf2d375b503d0ec9fa21ca9e7c764d132e9"
ARMS = {"S": "supported", "R": "shift"}
METHODS = ("E", "P", "S", "R")


def replay(rec, base, item, grade, text, ref):
    proof = grade["proof"]["program"]
    scores = {
        "P": grade["results"]["program_procedure"],
        "E": grade["results"]["program_emitted"],
    }
    changes = rec["changes"]
    if changes != masks(rec["disputes"]) or bool(rec["use"]) == ("invalid" in item):
        raise ValueError("Wrong intervention")
    hits = {}
    changed = {k: set() for k in ARMS}
    if rec["use"]:
        e = get(item, "emitted")["operations"]
        proc = get(item, "procedure")["operations"]
        for arm in ARMS.values():
            owner = rec["use"][arm]
            candidate = (
                rec["solutions"][owner] if owner in ARMS.values() else get(item, owner)
            )
            if candidate["operations"] != combine(proc, e, changes[arm]):
                raise ValueError("Changed proposal")
    if changes["supported"]:
        p = parse_output(text, "program")[0]
        links = {
            pair(s.a, s.b): u for s, u in zip(p.stitches, proof["initial"], strict=True)
        }
        target = reference(ref)
        labels = expected(*target)
        variants = {k: get(item, k) for k in ("equal", "emitted")}
        slots = {"S": "procedure", "R": "length"}
        for m, arm in ARMS.items():
            owner = rec["use"][arm]
            variants[slots[m]] = (
                rec["solutions"][owner] if owner in ARMS.values() else get(item, owner)
            )
            changed[m] = {
                pair(*z["gt"])
                for j in changes[arm]
                if (z := links[pair(*e[j][1:3])])["gt"]
            }
        candidates = {"coverage": item["coverage"], "variants": variants}
        new, audit = assess(text, "program", candidates, target)
        if new["emitted"] != scores["E"] or audit["initial"] != proof["initial"]:
            raise ValueError("Control replay changed")
        for m, k in slots.items():
            scores[m] = new[k]
            hits[m] = (
                {}
                if scores[m]["solver_failed"]
                else evaluate(p, candidates, audit, k, scores[m], labels)
            )
    else:
        scores.update({m: scores["E"] for m in ARMS})
    targets = []
    for t in base["targets"]:
        k = pair(*t["ref"])
        z = {m: t[m] for m in ("P", "E", "kind", "nonmodal")}
        for m in ARMS:
            z[m] = hits[m].get(k) if m in hits else t["E"]
            z[m + "_edited"] = k in changed[m]
            if not scores[m]["solver_failed"] and bool(z[m]) != bool(t["E"]):
                raise ValueError("Matching drift")
            if not z[m + "_edited"] and z[m] and z[m]["amount"] != t["E"]["amount"]:
                raise ValueError("Unchanged instruction drift")
        targets.append(z)
    shape = structure(json.loads(ref["geometry_text"]))
    return {
        "contour": hashlib.sha256(repr(contour_key(*shape)).encode()).hexdigest(),
        "scores": {m: {k: v[k] for k in FIELDS} for m, v in scores.items()},
        "targets": targets,
        "changes": changes,
        "disputes": rec["disputes"],
    }


def contrasts(rows):
    fields = ("local", "instruction", "t2", "verified", "joint")

    def vec(r, m):
        group = [t[m] for t in r["targets"]]
        return [
            sum(map(strict, group)),
            sum(bool(v and v["amount"]) for v in group),
            *(r["scores"][m][k] for k in fields[2:]),
        ]

    controls = ("R", "E", "P")
    x = {m: np.array([vec(r, m) for r in rows], dtype=np.int64) for m in METHODS}
    diff = np.hstack([x["S"] - x[m] for m in controls])
    sizes = np.array([len(r["targets"]) for r in rows])
    den = np.tile(np.column_stack([sizes, sizes] + [np.ones_like(sizes)] * 3), (1, 3))
    names = [(m, k) for m in controls for k in fields]
    result = []
    for key, labels in (
        ("design", np.arange(len(rows))),
        ("contour", [r["contour"] for r in rows]),
    ):
        groups, inv = np.unique(labels, return_inverse=True)
        n = len(groups)
        matrix = np.zeros((n, diff.shape[1] * 2), dtype=np.int64)
        np.add.at(matrix, inv, np.hstack([diff, den]))
        rng = np.random.default_rng(1212)
        samples = []
        for _ in range(100):
            frequencies = rng.multinomial(n, np.full(n, 1 / n), size=100)
            num, base = np.hsplit(frequencies @ matrix, 2)
            samples.append(num / base)
        bounds = np.rint(
            np.quantile(np.vstack(samples), [0.025, 0.975], axis=0) * 1e6
        ).astype(int)
        for j, (m, k) in enumerate(names):
            d = diff[:, j]
            value = int(d.sum())
            total = int(den[:, j].sum())
            result.append(
                {
                    "unit": key,
                    "groups": n,
                    "control": m,
                    "metric": k,
                    "num": value,
                    "den": total,
                    "ppm": round(1e6 * value / total),
                    "lo": int(bounds[0, j]),
                    "hi": int(bounds[1, j]),
                    "positive": int((d > 0).sum()),
                    "negative": int((d < 0).sum()),
                }
            )
    return result


def tables(rows):
    targets = [t for r in rows for t in r["targets"]]
    if (
        len(rows) != 500
        or len(targets) != 14266
        or len({r["contour"] for r in rows}) != 325
    ):
        raise ValueError("Population drift")
    outcomes = []
    for m in METHODS:
        counts = {k: sum(r["scores"][m][k] for r in rows) for k in FIELDS}
        for k in ("iou_ppm", "f1_ppm"):
            counts[k] = round(counts[k] / len(rows))
        outcomes.append({"method": m, "n": len(rows), **counts})
    trace = []
    for m in ARMS:
        for edited in (0, 1):
            for subset in ("all", "lost_verified", "gained_verified", "lost_joint"):
                group = []
                for r in rows:
                    if subset != "all":
                        way, field = subset.split("_")
                        a, b = r["scores"]["E"][field], r["scores"][m][field]
                        if a == b or bool(a) != (way == "lost"):
                            continue
                    group.append(r)
                g = [
                    t
                    for r in group
                    for t in r["targets"]
                    if t["E"] and t[m + "_edited"] == edited
                ]
                gain = [t for t in g if strict(t[m]) and not strict(t["E"])]
                loss = [t for t in g if strict(t["E"]) and not strict(t[m])]
                causes = Counter(reason(t[m]) if t[m] else "failure" for t in loss)
                trace.append(
                    {
                        "method": m,
                        "edited": edited,
                        "subset": subset,
                        "cases": len(group),
                        "matched": len(g),
                        "gain": len(gain),
                        "loss": len(loss),
                        **{
                            k: causes[k]
                            for k in (
                                "instruction",
                                "fixed_length",
                                "mapping",
                                "own",
                                "failure",
                            )
                        },
                    }
                )
    switches = Counter()
    decisions = []
    for r in rows:
        for d in r["disputes"]:
            a, b = d["emitted"], d["procedure"]
            switches[a, b, "total"] += 1
            for m, arm in ARMS.items():
                switches[a, b, m] += d["pos"] in r["changes"][arm]
    for a, b in sorted({(a, b) for a, b, _ in switches}):
        decisions.append(
            {
                "emitted": a,
                "procedure": b,
                **{k: switches[a, b, k] for k in ("total", "S", "R")},
            }
        )
    overview = [
        {
            "disputed": sum(bool(r["disputes"]) for r in rows),
            "edited": sum(bool(r["changes"]["supported"]) for r in rows),
            "distinct": sum(
                r["changes"]["supported"] != r["changes"]["shift"] for r in rows
            ),
            "disagreements": sum(len(r["disputes"]) for r in rows),
            "replaced": sum(len(r["changes"]["supported"]) for r in rows),
            "differing_positions": sum(
                len(set(r["changes"]["supported"]) ^ set(r["changes"]["shift"]))
                for r in rows
            ),
        }
    ]
    return {
        "role_support_outcomes.csv": outcomes,
        "role_support_pairs.csv": contrasts(rows),
        "role_support_causes.csv": trace,
        "role_support_switches.csv": decisions,
        "role_support_masks.csv": overview,
        "role_support_local.csv": [
            summary(targets, m, g) for m in METHODS for g in GROUPS
        ],
    }


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "grade_role_support"
    pred = root / "role_support"
    base = root / "shared_targets"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    if (
        digest(pred / "all/done.json") != DRAWS
        or digest(base / "all/done.json") != TARGETS
    ):
        raise ValueError("Archive drift")
    _, pi = inputs(pred, "all", "project_role_support")
    _, bi = inputs(base, "all", "shared_targets")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "draws": DRAWS,
        "base": TARGETS,
        "helpers": signature(
            (
                "project_role_support",
                "project_agreed_values",
                "stitch_topology",
                "grade_agreed_values",
                "shared_targets",
                "grade_stitch_addresses",
                "paired8_transfer",
                "paired_program_peers",
                "score_rule_recovery",
                "score_stitch_program",
                "repair_rectangular_panels",
                "rematch_coupled_images",
            )
        ),
    }

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, pi, i)
        row = checked(base, bi, i)
        if sig != row["input"] or sig["draw8"] != rec["input"]:
            raise ValueError("Unpaired input")
        return {
            "input": [pi[name], bi[name]],
            **replay(
                rec,
                row,
                d["drawings"]["program"],
                g,
                texts["program"][i - 1],
                truth[i - 1],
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
