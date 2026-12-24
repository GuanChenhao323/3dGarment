"""Join frozen cut-only choices to the original independent grades without reassigning panels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from stitch_topology import contour_key

from experiments.structure import audit_novel_counts as old
from experiments.structure import cut_route as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_blind_radius as base
from sewable.gen.stitch_program import compact

STUDY = "grade_cut_route"
SPEC = src.SPEC
SEALED = "7c56e10f23244259e43d039e6ed9447cdc937ba3557c29544c2abe20c57f82c9"
START = {
    "pre_early": "early",
    "pre_late": "late",
    "post_early": "early",
    "post_wide": "wide",
}
PAIRS = (("pre_early", "pre_late"), ("post_early", "post_wide"), *START.items())
ARMS = ("early", "late", "wide", *src.POLICIES)


def contrast_issues(before, after):
    a, b = (Counter(map(tuple, t)) for t in (before, after))
    new = b - a
    return {
        "new": bool(new),
        "shared": bool(b & a),
        "types": sorted({k[1] for k in b}),
        "new_types": sorted({k[1] for k in new}),
    }


def evaluate(items, sig, ref):
    route, blind, grade = items
    if route["input"][0] != sig[1] or grade["input"][:4] != route["input"]:
        raise ValueError("Wrong blind inputs")
    fail = {k: bool(v) for k, v in route["errors"].items()}
    s = grade["scores"]
    pre = src.priorities("early", "late", fail["conditioned"], fail["neutral"])
    post = src.priorities("early", "wide", fail["early"], fail["wide"])
    if route["choices"] != dict(zip(src.POLICIES, (*pre, *post), strict=True)):
        raise ValueError("Wrong decision")
    for k, b in (("early", "conditioned"), ("late", "neutral"), ("wide", "neutral")):
        if (
            not s[k]["valid"]
            or fail[k] != s[k]["t1_fail"]
            or (fail[k] and s[k]["signed_verified"])
        ):
            raise ValueError("Cut replay drift")
        if contrast_issues(route["errors"][b], route["errors"][k])["new"]:
            raise ValueError("New cut signature")
    out = {}
    for arm in ARMS:
        key = route["choices"].get(arm, arm)
        m = blind["scores"][key]
        out[arm] = {
            **s[key],
            "switch": int(key != START.get(arm, arm)),
            "total_um": round(1000 * m["total"]),
            "local_um": round(1000 * m["local"]),
        }
    if out["post_early"]["t1_fail"] != out["post_wide"]["t1_fail"]:
        raise ValueError("Inconsistent final guard")
    contour = contour_key(*old.structure(json.loads(ref["geometry_text"])))
    errors = route["errors"]
    return {
        "scores": out,
        "fail": fail,
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "contour": hashlib.sha256(compact(contour).encode()).hexdigest(),
        "early": contrast_issues(errors["neutral"], errors["early"]),
        "wide": contrast_issues(errors["conditioned"], errors["wide"]),
    }


def diagnoses(rows):
    out = []
    types = []
    for k, b, other, n in (
        ("early", "neutral", "wide", 18),
        ("wide", "conditioned", "early", 2),
    ):
        cases = [r for r in rows if r["fail"][k] and not r["fail"][other]]
        if len(cases) != n:
            raise ValueError("Original cut contrast drift")
        groups = {r["contour"] for r in cases}
        gains = [
            r
            for r in rows
            if r["scores"][k]["signed_verified"]
            and not r["scores"][other]["signed_verified"]
        ]
        if len(gains) != (16 if k == "early" else 3):
            raise ValueError("Original verification contrast drift")
        out.append(
            {
                "failed": k,
                "n": n,
                "signatures_new": sum(r[k]["new"] for r in cases),
                "shared_only": sum(not r[k]["new"] for r in cases),
                "shared_any": sum(r[k]["shared"] for r in cases),
                "other_repaired": sum(r["fail"][b] for r in cases),
                "structures": len(groups),
                "gain_designs": len(gains),
                "gain_overlap": sum(r["contour"] in groups for r in gains),
            }
        )
        for typ in sorted({t for r in cases for t in r[k]["types"]}):
            types.append(
                {
                    "failed": k,
                    "issue": typ,
                    "designs": sum(typ in r[k]["types"] for r in cases),
                    "new": sum(typ in r[k]["new_types"] for r in cases),
                }
            )
    return out, types


def decision(sums, n, a, b, lo):
    ok = base.prior.gate(sums[b], sums[a], n)
    v = sums[a]
    e = sums["early"]
    retain = a != "pre_early" or (
        v["t1_fail"] < e["t1_fail"]
        and all(v[f] >= e[f] for f in ("signed_verified", "signed_joint"))
    )
    return {
        "a": a,
        "b": b,
        "lower_ppm": lo,
        "counts_and_fidelity": ok,
        "retain": int(retain),
        "pass": int(bool(ok) and retain and lo > 0),
    }


def tables(rows):
    totals = []
    pairs = []
    gate = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Group drift")
        head = {"group": group, "n": n}
        sums = {}
        for k in ARMS:
            fields = (*base.prior.FIELDS, "switch", "total_um", "local_um")
            t = {f: sum(z[k][f] for z in sub) for f in fields}
            sums[k] = t
            means = {f: round(t[f] / n) for f in (*base.MEANS, "total_um", "local_um")}
            totals.append({**head, "arm": k, **t, **means})
        for a, b in PAIRS:
            c = base.contrast(sub, a, b, head)
            pairs.extend(c)
            if group == "all" and b in src.POLICIES:
                lo = next(r["lo"] for r in c if r["metric"] == "signed_verified")
                gate.append(decision(sums, n, a, b, lo))
    diag, types = diagnoses(rows)
    return {
        "cut_route_scores.csv": totals,
        "cut_route_pairs.csv": pairs,
        "cut_route_gate.csv": gate,
        "cut_route_causes.csv": diag,
        "cut_route_types.csv": types,
    }


def run(root, paired, refs, published):
    old.private(root)
    d = root / src.STUDY
    if old.read(d / "protocol.json")["code"] != old.digest(
        Path(src.__file__)
    ) or old.read(d / "protocol.json")["spec"] != old.digest(SPEC):
        raise ValueError("Different routing code or spec")
    archives = {
        src.STUDY: old.digest(d / "all/done.json"),
        src.src.STUDY: src.ARCHIVES[src.src.STUDY],
        base.STUDY: SEALED,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    if not all(f"case_{i:03d}.json" in arc[0][1] for i in range(1, 501)):
        raise ValueError("Need 500 decisions")
    receipt = old.read(root / base.STUDY / "protocol.json")
    if (
        receipt["paired"] != old.digest(paired / "paired.json")
        or receipt["refs"] != old.digest(refs)
        or receipt["code"] != old.digest(Path(base.__file__))
    ):
        raise ValueError("Changed grade source")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": receipt["paired"],
        "refs": receipt["refs"],
        "grade": receipt["code"],
        "gate": old.digest(Path(base.prior.__file__)),
        "helpers": model.signature(("stitch_topology", "summarize_visual_mates")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Study changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(p, f, i) for p, f in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
