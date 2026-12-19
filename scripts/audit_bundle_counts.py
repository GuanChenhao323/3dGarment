"""Where did stitch totals diverge when all named panels were present?"""

import argparse
import json
from collections import Counter
from pathlib import Path

from boundary_bundles import compile_actions, encode, records, target_of
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import targets

DRAW = "4b7490169a100ade5396829aa7948088d00b9af0b48ec051bccc5defe23e8975"
GRADE = "6a05066195cd82ed44c649cc551f5e18460125cd6825550ea081afb2e8056d2e"
METHODS = ("base_typed", "typed", "placebo")
TYPES = ("self", "neighbor", "parallel")


def vocabulary(m):
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(v) if len(k) == 1 else tuple(map(tuple, v)) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    return keys, vocab


def decode(keys, vocab, v):
    selected = {
        k: options[j]
        for k, options, j in zip(keys, vocab, v["picks"], strict=True)
        if j
    }
    names = sorted(k[0] for k in selected if len(k) == 1)
    if names != v["slots"] or compile_actions(selected) != v["actions"]:
        raise ValueError("Changed decode")
    return selected


def compare(pred, truth, options):
    yp = {k for k in pred if len(k) == 1}
    yt = {k for k in truth if len(k) == 1}
    if yp != yt:
        return {"phase": "wrong_set"}
    changes = []
    tally = Counter()
    for k in sorted(pred.keys() | truth.keys()):
        if len(k) != 2:
            continue
        a, b = len(pred.get(k, ())), len(truth.get(k, ()))
        if a == b:
            continue
        typ = "self" if k[0] == k[1] else "neighbor" if min(a, b) == 0 else "parallel"
        tally[typ + ("_missing" if b > a else "_extra")] += abs(a - b)
        tally[typ] += 1
        tally["unsupported"] += int(b not in options.get(k, {0}))
        changes.append((k, typ, a, b))
    diff = sum(b - a for k, t, a, b in changes)
    return {
        "phase": "wrong_total" if diff else "same_total",
        "diff": diff,
        "errors": changes,
        "fields": dict(tally),
        "cause": "+".join(t for t in TYPES if tally[t]) or "none",
    }


def tables(rows):
    stats = []
    causes = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Wrong cohort")
        if not group:
            continue
        for method in METHODS:
            z = [r["detail"][method] for r in group]
            phases = Counter(a["phase"] for a in z)
            for phase in ("wrong_total", "same_total"):
                sub = [a for a in z if a["phase"] == phase]
                if not sub and len(rows) < 500:
                    continue
                counts = Counter(a["cause"] for a in sub)
                for k, c in sorted(counts.items()):
                    causes.append(
                        {
                            "support": tag,
                            "method": method,
                            "phase": phase,
                            "cause": k,
                            "n": c,
                        }
                    )
                sums = Counter()
                for a in sub:
                    sums.update(a["fields"])
                stats.append(
                    {
                        "support": tag,
                        "method": method,
                        "phase": phase,
                        "total": len(group),
                        "invalid": phases["invalid"],
                        "wrong_set": phases["wrong_set"],
                        "n": len(sub),
                        "short": sum(a["diff"] > 0 for a in sub),
                        "over": sum(a["diff"] < 0 for a in sub),
                        "named_match": counts["none"],
                        "available": sum(
                            not a["fields"].get("unsupported") for a in sub
                        ),
                        **{
                            k: sum(bool(a["fields"].get(k)) for a in sub) for k in TYPES
                        },
                        **{
                            k + s: sums[k + s]
                            for k in TYPES
                            for s in ("_missing", "_extra")
                        },
                    }
                )
    return {"bundle_count_sources.csv": stats, "bundle_count_mix.csv": causes}


def run(root, paired, refs, first, published):
    private(root)
    d = root / "panel_rebalance_draw"
    g = root / "panel_rebalance_grade"
    dm, df = inputs(d, "all", "plan_panel_rebalance")
    gm, gf = inputs(g, "all", "grade_panel_rebalance")
    path = root / "typed_fit/all/done.json"
    if not (
        digest(path) == ORIGINAL
        and digest(d / "all/done.json") == DRAW == gm["inputs"][d.name]
        and digest(g / "all/done.json") == GRADE
        and dm["paired"] == gm["paired"] == digest(paired / "paired.json")
        and digest(refs) == gm["refs"]
    ):
        raise ValueError("Different population")
    keys, vocab = vocabulary(read(path))
    options = {
        k: {len(v) for v in opts}
        for k, opts in zip(keys, vocab, strict=True)
        if len(k) == 2
    }
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [ORIGINAL, DRAW, GRADE],
        "spec": digest(Path("docs/bundle-count-audit.md")),
        "codec": digest(Path("sewable/gen/stitch_program.py")),
        "helpers": {
            **gm["helpers"],
            **signature(
                ("boundary_bundles", "grade_panel_rebalance", "train_panel_rebalance")
            ),
        },
    }
    ref = cohort(paired, refs)
    val = list(records(paired / "geometry.val.jsonl"))
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(g, gf, i)
        draw = checked(d, df, i)
        q = val[i - 1]
        truth = encode(json.loads(target_of(q)))
        if (
            old["input"][d.name] != df[name]
            or q["garment_id"] != ref[i - 1]["garment_id"]
            or truth
            != encode(json.loads(targets(ref[i - 1], excluded=Counter())["geometry"]))
        ):
            raise ValueError("Unpaired design")
        detail = {}
        for k in METHODS:
            v = draw["plans"][k]
            z = old["scores"][k]
            if "actions" not in v:
                if z["valid"]:
                    raise ValueError("Different rejection")
                detail[k] = {"phase": "invalid"}
                continue
            selected = decode(keys, vocab, v)
            a = compare(selected, truth, options)

            def counts(obj):
                return sum(len(t) == 1 for t in obj), sum(
                    len(b) for t, b in obj.items() if len(t) == 2
                )

            x, y = counts(selected), counts(truth)
            if not (
                old["roster"][k]["final"] == (a["phase"] != "wrong_set")
                and z["panels"] == (x[0] == y[0])
                and z["stitches"] == (x[1] == y[1])
                and z["both"] == (x == y)
                and a.get("diff", y[1] - x[1]) == y[1] - x[1]
                and (a.get("cause") != "none" or z["incidence"])
            ):
                raise ValueError("Incorrect tally")
            detail[k] = a
        rows.append(
            json.loads(
                json.dumps(
                    {
                        "rank": i,
                        "input": [df[name], gf[name]],
                        "novel": old["novel"],
                        "unseen": old["unseen"],
                        "detail": detail,
                    }
                )
            )
        )
    out = root / "bundle_count_audit"
    part = "first" if first else "all"
    tab = tables(rows)
    if not published:
        seal(out, stamp, rows, first, tab)
    m, index = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, index, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed archive")
    for k, t in tab.items():
        p = out / part / k
        if (
            render(t) != p.read_bytes()
            or published
            and p.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed summary")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
