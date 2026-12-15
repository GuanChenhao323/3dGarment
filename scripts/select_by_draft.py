"""Choose among frozen plans by agreement with independently generated 8B drafts."""

import argparse
import hashlib
from pathlib import Path

from audit_sewn_order import levels
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from score_anonymous_beam import shape
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from stitch_topology import contour_key, decoded

from sewable.gen.stitch_program import compact

BLIND = "1444f149ef55aac64a2ad16ce1cf89c6e10eb608bbf744170258299795df7c5c"
ARMS = ("geometry", "program")
LEVELS = ("incidence", "sewn_order", "oriented", "collapsed", "exact")
MODES = ("ordinary", "graphs")
RULES = (*ARMS, "both", "either", "count", "shift")


def predictions(validation):
    if not validation.is_dir():
        raise ValueError("Missing validation")
    stage = locked(validation / "graded.json", DEVELOPMENT)
    model = locked(validation / "plan.json", PLAN)
    data = locked(validation / "inputs.json", model["inputs"])
    cohort(data, "val", 500)
    spec = locked(validation / "grade/protocol.json", stage["protocol"])
    text = {}
    for a, h in zip(ARMS, spec["texts"], strict=True):
        proto, out = collect(validation, a, data)
        if (
            proto != spec[a]
            or hashlib.sha256(compact(out).encode()).hexdigest() != h
            or len(out) != 500
        ):
            raise ValueError("Different development generator")
        text[a] = out
    return data, text


def draft(text, arm):
    try:
        p = parse_output(text, arm)[0]
        graph = decoded(p)
        contour_key(*graph)
        return graph
    except ERRORS:
        return None


def depth(plan, other):
    if other is None:
        return 0
    v = levels(plan, other)
    return v["both"] + sum(v[f] for f in LEVELS)


def choose(v, shift):
    # 0 no support, 1 counts only, 2 incidence, 6 full cyclic match.
    def pick(scores, threshold):
        return max(
            range(len(scores)), key=lambda j: scores[j] if scores[j] >= threshold else 0
        )

    a, b = zip(*v, strict=True)
    return {
        "geometry": pick(a, 2),
        "program": pick(b, 2),
        "both": pick([min(row) for row in v], 2),
        "either": pick([max(row) for row in v], 2),
        "count": pick([int(min(row) > 0) for row in v], 1),
        "shift": pick([min(row) for row in shift], 2),
    }


def decide(plans, cur, other):
    out = {}
    memo = {}
    for mode in MODES:
        scores = []
        shift = []
        for c in plans[mode]["candidates"]:
            key = tuple(c["actions"])
            if key not in memo:
                g = shape(c["actions"])
                memo[key] = [[depth(g, ref) for ref in pair] for pair in (cur, other)]
            a, b = memo[key]
            scores.append(a)
            shift.append(b)
        out[mode] = {"picks": choose(scores, shift), "scores": scores, "shift": shift}
    return out


def run(validation, paired, root, first):
    part = "first" if first else "all"
    src = root / "blind"
    out = root / "vote"
    if (
        not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(src / "all/done.json") != BLIND
    ):
        raise ValueError("Unsealed graph search")
    meta, files = inputs(src, "all", "propose_bundle_graphs")
    data, texts = predictions(validation)
    # The two recipes have different paired manifests, but exactly the same
    # ordered validation source. Only the digest is needed, never target text.
    cfg = locked(paired / "paired.json", meta["paired"])
    if data["source"] != cfg["val"]["geometry"]["sha256"]:
        raise ValueError("Development order mismatch")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "proposals": BLIND,
            "validation": DEVELOPMENT,
            "helpers": signature(
                (
                    "propose_bundle_graphs",
                    "paired_endpoint",
                    "predict_stitch_program",
                    "score_stitch_program",
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "select_by_draft")[1]
    cache = {}

    def pair(i):
        if i not in cache:
            cache[i] = [draft(texts[a][i - 1], a) for a in ARMS]
        return cache[i]

    saved = {}
    totals = {m: dict.fromkeys(RULES, 0) for m in MODES}
    for i in range(113, 121 if first else 501):
        j = i + 1 if i < 500 else 113
        name = f"case_{i:03d}.json"
        base = checked(src, files, i)
        v = decide(base["plans"], pair(i), pair(j))
        row = {
            "rank": i,
            "source": h,
            "input": files[name],
            "valid": [int(g is not None) for g in pair(i)],
            "choices": v,
        }
        if old and i <= 120 and row != checked(out, old, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        for m in MODES:
            for r, k in v[m]["picks"].items():
                totals[m][r] += int(k != 0)
    print(totals, flush=True)
    finish(
        out,
        part,
        saved,
        {"changes.csv": [dict(method=m, n=len(saved), **t) for m, t in totals.items()]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
