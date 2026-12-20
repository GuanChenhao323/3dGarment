"""Reconcile ordered structural program matches with the original 8B image scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired8_transfer import load_sources
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from project_stitch_addresses import POLICIES
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

PLAN = Path("docs/ordered-drawings.md")
ARCHIVES = (
    (
        "panel_block_grade",
        "grade_panel_blocks",
        "a4d7ff88e3611e9eac20dd791e45e9114fbb91fa48b22eaea1ee63e20bc2e40e",
    ),
    (
        "masked_draw",
        "predict_masked_plans",
        "ba7ff86377b34e185c27fb37afc060b2a192211147b9716ed12035ac54536b0e",
    ),
)
E = "program_emitted"
P = "program_procedure"
G = "geometry_procedure"
STAGES = ("order", "kind", "donor", "full")
FIELDS = [m + "_" + s for m in ("sewn", "exact") for s in STAGES]
MAPPED = ("complete", "full_rule", "verified", "joint")


def sew_key(data):
    sizes, links = data
    ports = sorted(k for a, b, _ in links for k in (a, b))
    counts = Counter()
    rename = {}
    for p, i in ports:
        rename[p, i] = (p, counts[p])
        counts[p] += 1
    return contour_key(
        {p: max(1, counts[p]) for p in sizes},
        [(rename[a], rename[b], f) for a, b, f in links],
    )


def relative(data, commands):
    idx = {pair(*o[1:3]): o for o in commands}
    if len(idx) != len(commands) or set(idx) != {pair(a, b) for a, b, _ in data[1]}:
        raise ValueError("Invalid command inventory")
    seq = []
    for a, b, _ in data[1]:
        op = idx[pair(a, b)]
        seq.append(
            0 if op[0] == "seam_equal" else (op[0], int(tuple(op[1]) == b), op[3])
        )
    return seq


def grade(data, seq, ref, goal):
    source = annotated(data, ops=seq)
    result = {"valid": 1}
    for name, sewn in (("sewn", True), ("exact", False)):
        code = match(rings(source, sewn), goal[sewn])
        same = (
            sew_key(data) == sew_key(ref)
            if sewn
            else contour_key(*data) == contour_key(*ref)
        )
        if (code > 0) != same:
            raise ValueError("Isomorphism disagrees with canonical key")
        for i, s in enumerate(STAGES, 1):
            result[name + "_" + s] = int(code >= i)
    if any(result["exact_" + s] > result["sewn_" + s] for s in STAGES):
        raise ValueError("Deleting free edges broke a match")
    return result


def assess(i, ref, d, g, texts, typed, base):
    data = structure(json.loads(ref["geometry_text"]))
    labels = expected(*reference(ref))
    a = annotated(data, truth=labels)
    goal = {flag: rings(a, flag) for flag in (True, False)}
    row = grade(named(typed), typed["operations"], data, goal)
    for k, t in zip(
        ("oriented", "kind", "donor", "full", "exact"),
        [*FIELDS[:4], "exact_order"],
        strict=True,
    ):
        if row[t] != base[k]:
            raise ValueError("Typed scores changed")
    results = {"typed": row}
    for arm in ("geometry", "program"):
        obj = d["drawings"][arm]
        valid = "invalid" not in obj
        x = structure(json.loads(texts[arm][i - 1])) if valid else None
        for policy in (*POLICIES, "emitted") if arm == "program" else POLICIES:
            key = arm + "_" + policy
            r = g["results"][key]
            if (
                int(valid) + r["generation_rejected"] != 1
                or r["relation_rejected"]
                or r["solver_failed"]
                or r["n_gt"] != len(labels)
            ):
                raise ValueError("Changed generation cohort")
            if valid:
                seq = relative(x, operations(obj, policy))
                scores = grade(x, seq, data, goal)
            else:
                scores = dict.fromkeys(["valid", *FIELDS], 0)
            results[key] = {**scores, **{k: r[k] for k in MAPPED}}
    return {
        "nonmodal": any(
            k == "gather" and abs(v - 1.1) > 1e-6 for k, _, v, _ in labels.values()
        ),
        "results": results,
    }


def stages(r):
    return next((k for k in FIELDS[:4] if not r[k]), "passed")


def tables(rows):
    totals = []
    effects = []
    barriers = []
    rng = np.random.default_rng(1212)
    for sub, n in (("all", 500), ("nonmodal", 303), ("unseen", 111), ("novel", 42)):
        group = [r["results"] for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Changed subset")
        for k in group[0]:
            items = [g[k] for g in group]
            counts = Counter()
            for v in items:
                counts.update(v)
            row = {
                "subset": sub,
                "method": k,
                "n": n,
                **{f: counts[f] for f in ("valid", *FIELDS)},
                **{f: counts[f] if k != "typed" else "" for f in MAPPED},
            }
            for mode in ("sewn", "exact"):
                row[mode + "_and_map"] = (
                    sum(v[mode + "_full"] * v["full_rule"] for v in items)
                    if k != "typed"
                    else ""
                )
                row[mode + "_and_joint"] = (
                    sum(v[mode + "_full"] * v["joint"] for v in items)
                    if k != "typed"
                    else ""
                )
            totals.append(row)
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for control in (
            P,
            G,
            "program_length",
            "program_equal",
            "geometry_length",
            "geometry_equal",
            "typed",
        ):
            fields = FIELDS if control == "typed" else [*FIELDS, *MAPPED]
            diffs = np.array(
                [[g[E][f] - g[control][f] for f in fields] for g in group], float
            )
            lo, hi = np.percentile(w @ diffs, [2.5, 97.5], axis=0)
            for j, f in enumerate(fields):
                effects.append(
                    {
                        "subset": sub,
                        "control": control,
                        "metric": f,
                        "better": int(sum(diffs[:, j] > 0)),
                        "worse": int(sum(diffs[:, j] < 0)),
                        "delta": int(diffs[:, j].sum()),
                        "lo": round(float(lo[j]), 3),
                        "hi": round(float(hi[j]), 3),
                    }
                )
        for scope, keys in (
            ("geometry", [k for k in group[0] if k.startswith("geometry_")]),
            ("program", [k for k in group[0] if k.startswith("program_")]),
            ("either", [k for k in group[0] if k != "typed"]),
            ("typed", ["typed"]),
        ):
            bins = Counter(
                stages({f: max(g[k][f] for k in keys) for f in FIELDS[:4]})
                for g in group
            )
            barriers.append(
                {
                    "subset": sub,
                    "scope": scope,
                    "n": n,
                    **{k: bins[k] for k in (*FIELDS[:4], "passed")},
                }
            )
    return {
        "ordered_drawings.csv": totals,
        "ordered_barriers.csv": barriers,
        "ordered_policy_pairs.csv": [
            r for r in effects if r["control"] in (P, G, "typed")
        ],
        "ordered_other_pairs.csv": [
            r for r in effects if r["control"] not in (P, G, "typed")
        ],
    }


def run(val, adr, paired, refs, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    peers = cohort(paired, refs)
    paths = []
    for folder, script, h in ARCHIVES:
        path = root / folder
        meta, idx = inputs(path, "all", script)
        if digest(path / "all/done.json") != h or meta["paired"] != digest(
            paired / "paired.json"
        ):
            raise ValueError("Changed planner")
        paths.append((path, idx))
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "refs": digest(refs),
        "drawings": hashes,
        "sources": [x[2] for x in ARCHIVES],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "paired8_transfer",
                "paired_program_peers",
                "stitch_topology",
                "trace_paired_policy_disagreement",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "compare_visible_repairs",
            )
        ),
    }
    out = root / "ordered_drawings"

    def sig(i, s):
        return [s, *[idx[f"case_{i:03d}.json"] for _, idx in paths]]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(i, source(i)[2]) for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed source")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced ordered drawing tables")
        return

    def one(i, name):
        d, g, s = source(i)
        r = truth[i - 1]
        b, p = [checked(path, idx, i) for path, idx in paths]
        if (
            not r == peers[i - 1]
            or r["design_id"] != cases[i - 1]["design_id"]
            or b["input"]["masked_draw"] != paths[1][1][name]
        ):
            raise ValueError("Planner rank mismatch")
        return {
            "input": sig(i, s),
            "group": b["group"],
            "novel": b["novel"],
            "unseen": b["unseen"],
            **assess(i, r, d, g, texts, p["original"], b["results"]["original"]),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
