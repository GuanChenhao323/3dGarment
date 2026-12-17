"""Execute all request-compatible codes and locate numerical bottlenecks."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_neutral_joint import geometry, program
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_receiver import solve
from predict_stitch_program import digest, read
from program_capacity import SOURCES, labels, test_options
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected, pair, score
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

CAP = "0a67295a60365a8a99c90e71e77b6eb40918ed4d5a223fd12ea1195e2b4804c6"
INPUTS = {
    **SOURCES,
    "program_capacity": "program_capacity",
    "topology": "grade_conditional_links",
}
EXTRA = (
    "can_ease",
    "can_gather",
    "numeric",
    "ease_only",
    "gather_only",
    "either",
    "both",
    "unavailable_side",
    "attainable",
    "unknown",
    "increase",
    "typed_side",
    "typed_number",
    "typed_wrong_type",
    "typed_wrong_side",
    "new_execution",
)


def permits(levels, kinds, replaced):
    if len(levels) != len(kinds):
        raise ValueError("Missing group")
    return all(
        (a["side"] & (a["three"] | np.isin(k, replaced))).all(1).any()
        for a, k in zip(levels, kinds, strict=True)
    )


def attribution(levels, kinds):
    return [
        int(permits(levels, kinds, r))
        for r in (["ease"], ["gather"], ["ease", "gather"], [])
    ]


def execute(d, ref, trace, exact, new):
    if not new:
        return {}
    obj = d["geometry"]
    gt = reference(ref)
    base, raw, p = grade(d, *gt, None)
    if compact(raw) != compact(trace) or not base["complete"]:
        raise ValueError("Changed input")
    tr = as_trace(raw)
    ctx = mapping_of(p, ref, tr)
    issues = failures(p)
    solutions = solve(d, new)
    out = {}
    for k, codes in new.items():
        sol = solutions[k]
        z, q, proof = geometry(p, ctx, tr, base, issues, sol, exact)
        s = program(q, z, expand(obj, codes), expected(*gt), obj["stitches"], tr, exact)
        if not s["full_rule"] or s["peak_um"] > 10000:
            raise ValueError("Invalid witness")
        out[k] = {"solution": sol, "proof": proof, "scores": s}
    return out


def analyze(decoder, bank, items, sig, i, ref):
    _, draw, old, ver, neutral, free, cap, top = items
    if not (
        all(sig[k] == v for k, v in cap["input"].items())
        and ver["input"]["topology"] == sig["topology"]
    ):
        raise ValueError("Changed evidence")
    t = cap["stats"]
    stats = {**t, **dict.fromkeys(EXTRA, 0)}
    row = {"rank": i, "input": sig, "repeated": cap["repeated"], "stats": stats}
    if not t["complete"]:
        return row
    d = free["drawings"][free["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    raw = neutral["proof"]["initial"]
    links = raw["correspondence"]
    truth = expected(*reference(ref))
    groups = labels(decoder, draw["plans"]["joint"], bank, obj["stitches"])
    levels = test_options(obj, truth, links, groups)
    kinds = [[truth[pair(*links[j]["gt"])][0] for j in ix] for _, ix, _ in groups]
    e, g, both, none = attribution(levels, kinds)
    if both != t["bundle_side"] or none != t["bundle_three"]:
        raise ValueError("Incorrect attribution")
    typed = score(truth, obj["stitches"], expand(obj, old["rules"]["typed"]), links)[
        "all"
    ]
    if not typed["complete"] or typed["full_rule"] != t["typed"]:
        raise ValueError("Changed labels")
    stats.update(
        can_ease=e,
        can_gather=g,
        numeric=both - none,
        ease_only=int(e and not g),
        gather_only=int(g and not e),
        either=int(g and e and not none),
        both=int(both and not (e or g)),
        unavailable_side=1 - both,
        typed_side=typed["full_side"],
        typed_number=typed["full_side"] - t["typed"],
        typed_wrong_type=int(typed["kind"] != len(truth)),
        typed_wrong_side=int(typed["kind"] == len(truth) and not typed["full_side"]),
    )
    known = {}
    for name in ("mode", "shuffled", "typed"):
        codes = old["rules"][name]
        s = ver["scores"][name]
        key = compact(codes)
        if key in known and s != ver["scores"][known[key]]:
            raise ValueError("Same input graded differently")
        known[key] = name
    new = {}
    reuse = {}
    for j, codes in enumerate(cap["programs"]):
        key = compact(codes)
        if key in known:
            reuse[str(j)] = known[key]
        else:
            new[str(j)] = codes
    cases = execute(d, ref, raw, top["results"]["joint"]["exact"], new)
    winners = [k for k, v in cases.items() if v["scores"]["joint"]]
    for k, name in reuse.items():
        s = ver["scores"][name]
        if not s["full_rule"]:
            raise ValueError("Wrong witness")
        if s["joint"]:
            winners.append(k)
    possible = int(bool(winners))
    if possible < max(t["joint"], t["mode_joint"]) or possible > none:
        raise ValueError("Invalid ceiling")
    stats.update(
        attainable=possible,
        unknown=int(t["capped"] and not possible),
        increase=possible - t["joint"],
        new_execution=len(new),
    )
    row.update(reuse=reuse, new=cases, winners=winners)
    return row


def tables(rows):
    out = []
    for tag in ("all", "complete", "declared", "repeated", "single", "added"):
        g = [
            r
            for r in rows
            if tag == "all"
            or (tag in ("complete", "declared") and r["stats"][tag])
            or (
                tag in ("single", "repeated")
                and (tag == "repeated") == bool(r["repeated"])
            )
            or (tag == "added" and r["stats"]["increase"])
        ]
        out.append(
            {
                "support": tag,
                "n": len(g),
                **{
                    k: sum(r["stats"][k] for r in g)
                    for k in (
                        "complete",
                        "declared",
                        "typed",
                        "joint",
                        "bundle_side",
                        "bundle_three",
                        *EXTRA,
                    )
                },
            }
        )
    return {"program_ceiling.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in INPUTS.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in INPUTS}
    cap = src["program_capacity"][0]
    old = src["neutral_grade"][0]
    fit = root / "typed_fit/all/done.json"
    if not (
        hashes["program_capacity"] == CAP
        and all(hashes[k] == h for k, h in cap["sources"].items())
        and src["typed_draw"][0]["fit"] == digest(fit)
        and old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and cap["plan"] == digest(Path("docs/program-capacity.md"))
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **cap["helpers"],
            **signature(
                (
                    *INPUTS.values(),
                    "predict_receiver",
                    "guard_cut_geometry",
                    "score_stitch_vertex",
                )
            ),
        },
        "plan": cap["plan"],
        "sources": hashes,
    }
    out = root / "program_ceiling"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if stamp != prev or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed counts")
        print("Verified execution ceiling")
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
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(analyze(decoder, m["bank"], items, sig, i, truth[i - 1]))
        if i % 50 == 0:
            print("checked", i, flush=True)
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["program_ceiling.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
