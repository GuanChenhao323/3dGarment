"""Cross-reference topology transitions, independent verification and complete programs."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

STAGES = {
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "garments": "verify_conditional_links",
    "draw_degree": "draw_mask_degrees",
    "grade_degree": "grade_mask_degrees",
    "garments_degree": "verify_mask_degrees",
    "controls": "verify_conditional_links",
}
PAIRS = {
    "links": (("conditional", "joint"), ("half", "joint")),
    "degrees": (("degree", "weight"), ("degree", "joint"), ("weight", "joint")),
    "rules": (("separate", "equal"), ("coupled", "measured")),
}
METRICS = (
    "incidence",
    "exact",
    "complete",
    "verified",
    "full_rule",
    "joint",
    "exact_joint",
    "gather_hits",
    "other_hits",
    "fixed_hits",
    "fixed_other",
    "fixed_full",
)
ENDPOINTS = ("complete", "verified", "exact", "joint")
GROUPS = ("gain", "loss", "both", "neither")


def partition(verified, kind, side, full, self_pass):
    if not full <= side <= kind:
        raise ValueError("Invalid recovery hierarchy")
    values = dict.fromkeys(
        ("bad_kind", "bad_side", "bad_amount", "bad_self", "joint"), 0
    )
    if verified:
        for k, ok in zip(values, (kind, side, full, self_pass, False), strict=True):
            if not ok:
                values[k] = 1
                break
    return values


def outcome(truth, entry, trace, ev, top, pin):
    valid = ev["valid"]
    if valid:
        obj = entry["drawing"]["geometry"]
        ops = expand(obj, entry["rules"])
        stitches = obj["stitches"]
        links = trace["correspondence"]
        if len(ops) != len(stitches) or len(ops) != ev["requests"]:
            raise ValueError("Missing predicted requests")
    else:
        ops, stitches, links = [], [], []
    by_type = score(truth, stitches, ops, links)
    fixed = score(truth, stitches, ops, pin) if pin is not None else by_type
    s = by_type["all"]
    if not (
        s["match"] == ev["matched"]
        and s["complete"] == ev["complete"]
        and ev["verified"] <= ev["complete"]
        and ev["exact_verified"] == ev["verified"] * top["exact"]
    ):
        raise ValueError("Assignment replay failed")
    if pin is not None and (
        fixed["all"]["match"] != ev["pinned"]
        or fixed["other_gather"]["match"] != ev["nonmodal"]
    ):
        raise ValueError("Pinned replay failed")
    kind = int(s["complete"] and s["kind"] == s["target"])
    parts = partition(
        ev["verified"], kind, s["full_side"], s["full_rule"], ev["self_pass"]
    )
    return dict(
        incidence=top["incidence"],
        oriented=top["oriented"],
        exact=top["exact"],
        valid=valid,
        complete=ev["complete"],
        verified=ev["verified"],
        self_pass=ev["self_pass"],
        full_kind=kind,
        full_side=s["full_side"],
        full_rule=s["full_rule"],
        verified_rule=ev["verified"] * s["full_rule"],
        exact_joint=top["exact"] * parts["joint"],
        **parts,
        seams=s["target"],
        matched=s["match"],
        hits=s["three"],
        gathers=by_type["gather"]["target"],
        gather_hits=by_type["gather"]["three"],
        other=by_type["other_gather"]["target"],
        other_hits=by_type["other_gather"]["three"],
        fixed_hits=fixed["all"]["three"],
        fixed_other=fixed["other_gather"]["three"],
        fixed_full=fixed["all"]["full_rule"],
    )


def owners(rows, mode, k):
    d, b = rows["draw"], rows["garments"]
    if mode == "rules":
        block = d["drawings"]["conditional"]
        owner = block["owners"][k]
        entry = block["entries"][owner]
        initial = b["proof"]["conditional"]["initial"]
        proof = (
            initial
            if owner == "separate"
            else rows["controls"]["proof"][owner]["initial"]
        )
        base = block["entries"]["separate"]["drawing"]
        if entry["drawing"].get("geometry", {}).get("stitches") != base.get(
            "geometry", {}
        ).get("stitches"):
            raise ValueError("Changed stitch list")
        return entry, proof, initial["correspondence"] if initial else []
    if mode == "degrees":
        dd = rows["draw_degree"]
        k = dd["owners"][k]
        if k in dd["drawings"]:
            return (
                dd["drawings"][k]["entries"]["separate"],
                rows["garments_degree"]["proof"][k]["initial"],
                None,
            )
    owner = d["owners"][k]
    return (
        d["drawings"][owner]["entries"]["separate"],
        b["proof"][owner]["initial"],
        None,
    )


def trace(rows, signatures, mode, truth):
    b = rows["garments"]
    if (
        b["input"][:2] != [signatures["draw"], signatures["topology"]]
        or rows["draw"]["input"] != rows["topology"]["input"][0]
    ):
        raise ValueError("Different base")
    if mode == "degrees":
        ref = rows["garments_degree"]["input"]
        if not (
            all(
                ref[q] == signatures[q]
                for q in ("draw_degree", "grade_degree", "garments", "topology")
            )
            and rows["draw_degree"]["input"][-1] == signatures["draw"]
        ):
            raise ValueError("Degree inputs changed")
        stats = rows["garments_degree"]
        top = rows["grade_degree"]
    else:
        stats = rows["controls"] if mode == "rules" else b
        top = rows["topology"]
        if mode == "rules" and stats["input"] != [*b["input"], signatures["garments"]]:
            raise ValueError("Changed control drawing")
    if not b["tags"] == stats["tags"] == top["tags"]:
        raise ValueError("Split changed")
    result = {}
    for k in sorted({k for pair in PAIRS[mode] for k in pair}):
        entry, proof, pin = owners(rows, mode, k)
        target = top["results"]["conditional" if mode == "rules" else k]
        result[k] = outcome(truth, entry, proof, stats["scores"][k], target, pin)
    return result


def cell(a, b):
    return ("neither", "loss", "gain", "both")[2 * a + b]


def transfer(group, a, b, tag):
    output = []
    for name in GROUPS:
        part = [r for r in group if cell(r[a]["incidence"], r[b]["incidence"]) == name]
        item = {
            "support": tag,
            "method": a,
            "control": b,
            "metric": name,
            "n": len(part),
        }
        for f in ENDPOINTS:
            for k in GROUPS:
                item[f + "_" + k] = sum(cell(r[a][f], r[b][f]) == k for r in part)
        for f in (
            "oriented",
            "full_rule",
            "bad_kind",
            "bad_side",
            "bad_amount",
            "bad_self",
        ):
            item[f] = sum(r[a][f] for r in part)
        output.append(item)
    return output


def tables(rows, mode):
    scores = []
    pairs = []
    transitions = []
    fields = METRICS if mode == "rules" else METRICS[:-3]
    for tag, n in STRATA.items():
        g = [r["results"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Missing support")
        if not g:
            continue
        n = len(g)
        for k in g[0]:
            totals = {
                f: sum(r[k][f] for r in g)
                for f in g[0][k]
                if mode == "rules" or not f.startswith("fixed_")
            }
            scores.append(dict(support=tag, method=k, n=n, **totals))
        w = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in PAIRS[mode]:
            if mode != "rules":
                transitions.extend(transfer(g, a, b, tag))
            vals = np.array(
                [[r[a][f] - r[b][f] for f in fields] for r in g], dtype=float
            )
            ci = np.quantile(w @ vals / n, [0.025, 0.975], axis=0)
            for f, x, lim in zip(fields, vals.T, ci.T, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "n": n,
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "same": int(sum(x == 0)),
                        "delta_ppm": round(1e6 * x.mean()),
                        "lo_ppm": round(1e6 * lim[0]),
                        "hi_ppm": round(1e6 * lim[1]),
                    }
                )
    result = {"scores.csv": scores, "pairs.csv": pairs}
    if transitions:
        result["transitions.csv"] = transitions
    return result


def run(paired, refs, root, mode, first):
    private(root)
    names = list(STAGES)[:3]
    if mode == "degrees":
        names.extend(list(STAGES)[3:6])
    elif mode == "rules":
        names.append("controls")
    sources = {}
    files = {}
    for name in names:
        sources[name], files[name] = inputs(root / name, "all", STAGES[name])
    b = sources["garments"]
    if (
        b["extra"]
        or b["paired"] != digest(paired / "paired.json")
        or b["refs"] != digest(refs)
    ):
        raise ValueError("Wrong split")
    for m in sources.values():
        if ("paired" in m and m["paired"] != b["paired"]) or (
            "refs" in m and m["refs"] != b["refs"]
        ):
            raise ValueError("Source drift")
    out = root / ("intent_" + mode)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "mode": mode,
            "plan": digest(Path("docs/plan-rule-transfer.md")),
            "helpers": {
                **{k: v for m in sources.values() for k, v in m["helpers"].items()},
                **signature(
                    (
                        "score_rule_recovery",
                        "compare_visible_repairs",
                        "score_stitch_program",
                        "score_coupled_images",
                        *(STAGES[k] for k in names),
                    )
                ),
            },
            "modules": b["modules"],
            "sources": {k: digest(root / k / "all/done.json") for k in names},
            "paired": b["paired"],
            "refs": b["refs"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "trace_plan_rules")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, files[k], i) for k in names}
        sig = {k: files[k][name] for k in names}
        result = trace(data, sig, mode, expected(*reference(truth[i - 1])))
        row = json.loads(
            compact(
                {
                    "source": h,
                    "rank": i,
                    "input": sig,
                    "tags": data["garments"]["tags"],
                    "results": result,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 100 == 0:
            print(mode, i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, mode))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=PAIRS)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
