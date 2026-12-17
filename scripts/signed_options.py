"""Check which trained vectors can represent target requests on a signed map."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import STAGES, feasible, labels
from program_capacity import test_options as check_options
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import GROUPS, signed
from stitch_topology import structure

from sewable.gen.stitch_program import expand

SOURCES = {
    "signed_lengths": "signed_lengths",
    "typed_construction": "draw_typed_construction",
    "typed_draw": "plan_typed_links",
    "topology": "grade_conditional_links",
}
PREVIOUS = "87692f282b2facc6864b07f8707f00c3808dc7b4c06074ac7ad52467038a4013"
FAMILIES = {
    "equal_ease": {"seam_equal", "ease"},
    "equal_gather": {"seam_equal", "gather"},
    "ease_gather": {"ease", "gather"},
}


def classify(mistakes):
    return [all(c == pairing for c in mistakes) for pairing in FAMILIES.values()]


def local(mapping, stitches, groups, obj, truth, typed):
    trace = [None] * len(stitches)
    mistakes = []
    for i, (a, b, _) in enumerate(stitches):
        a, b = tuple(a), tuple(b)
        if (a in mapping) != (b in mapping):
            raise ValueError("Split seam")
        if a in mapping:
            key = (mapping[a], mapping[b])
            trace[i] = {"gt": key, "source": "gt_match", "stitch": i}
            want = truth[pair(*key)][0]
            if typed[i][0] != want:
                mistakes.append({typed[i][0], want})
    subset = []
    for group in groups:
        present = {trace[i] is not None for i in group[1]}
        if len(present) != 1:
            raise ValueError("Component splits a bundle")
        if True in present:
            subset.append(group)
    v, _ = feasible(check_options(obj, truth, trace, subset))
    return [v[k] for k in STAGES] + classify(mistakes)


def evaluate(s, p, t, ref, decoder, bank):
    def entry(k):
        return p["entries"][p["owners"][k]]

    obj = entry("early")["drawing"]["geometry"]
    stitches = obj["stitches"]
    groups = labels(decoder, t["plans"]["joint"], bank, stitches)
    if sorted(i for _, ix, _ in groups for i in ix) != list(range(len(stitches))):
        raise ValueError("Missing stitch")
    for method in ("mode", "early"):
        for _, ix, options in groups:
            if [entry(method)["rules"][i] for i in ix] not in options:
                raise ValueError("Prediction unavailable")
    typed = expand(obj, entry("early")["rules"])
    truth = expected(*reference(ref))
    parts = signed(structure(obj), structure(json.loads(ref["geometry_text"])))
    checks = bounds(parts, lambda m: local(m, stitches, groups, obj, truth, typed))
    v = {k: x for k, (x, _) in zip((*STAGES, *FAMILIES), checks, strict=True)}
    a = s["scores"]["early"]
    b = s["scores"]["mode"]
    z = {k: v[k] for k in STAGES}
    for f, g in (("kind", "family"), ("side", "direction"), ("three", "program")):
        x, y = a[g], b[g]
        if not max(x, y) <= v["bundle_" + f] <= v["seam_" + f]:
            raise ValueError("Prediction exceeds support")
        z.update(
            {
                f"typed_{f}": x,
                f"mode_{f}": y,
                f"mode_gain_{f}": int(y > x),
                f"mode_loss_{f}": int(y < x),
            }
        )
    z.update({k: int(v[k] and not a["family"]) for k in FAMILIES})
    z["mixed"] = int(not a["family"] and not any(z[k] for k in FAMILIES))
    z["overlap"] = int(sum(z[k] for k in FAMILIES) > 1)
    return z


def decision(focus):
    count = focus["bundle_kind"]
    amounts = focus["bundle_three"]
    best = max(FAMILIES, key=focus.get)
    return {
        "type": count,
        "numerical": amounts,
        "next": "support" if count * 2 < 21 else "joint" if amounts < 5 else best,
    }


def tables(rows):
    totals = []
    for tag, n in {**GROUPS, "type_fail": 21}.items():
        g = [r["metrics"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Missing references")
        totals.append(
            {"support": tag, "n": n, **{k: sum(r[k] for r in g) for k in g[0]}}
        )
    return {
        "signed_options.csv": totals,
        "signed_options_decision.csv": [decision(totals[-1])],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "typed_fit/all/done.json"
    if not (
        h["signed_lengths"] == PREVIOUS
        and src["typed_draw"][0]["fit"] == digest(fit)
        and src["typed_draw"][0]["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and src["signed_lengths"][0]["sources"]["typed_construction"]
        == h["typed_construction"]
        and src["signed_lengths"][0]["sources"]["topology"] == h["topology"]
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/signed-options.md")),
        "fit": digest(fit),
        "helpers": {
            **src["signed_lengths"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "decode_boundary_bundles",
                    "program_capacity",
                    "read_bundle_roles",
                )
            ),
        },
    }
    out = root / "signed_options"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different results")
        print("Verified signed options")
        return
    m = read(fit)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        s, p, t, j = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            s["input"]["typed_construction"] == sig["typed_construction"]
            and s["input"]["topology"] == sig["topology"]
            and t["input"] == p["input"]["plans"] == j["input"][0]
        ):
            raise ValueError("Different designs")
        r = {"rank": i, "input": sig, "tags": list(s["tags"])}
        if "exact" in s["tags"]:
            z = evaluate(s, p, t, truth[i - 1], decoder, m["bank"])
            r["metrics"] = z
            if "miss" in s["tags"] and not z["typed_kind"]:
                r["tags"].append("type_fail")
        rows.append(r)
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["signed_options_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
