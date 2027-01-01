"""Score paired instruction sharing and enumerate complete, per-design programs."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_reflected_stitches as base
from experiments.structure import reflected_consensus as draw

STUDY = "reflected_consensus_grade"
DRAW = "7a256465efb43ef3da5c627b0b58676e6f30ae2b156bb71e20c571b8ed44970b"
HISTORY = "b3a792738335c3d2ec5e64ce829ced687e5d493a52fbddff5238c84b11f75856"
RES = ("sewn", "exact")
MODES = (*draw.MODES, "bound")
ordered = base.ordered


def menu(option):
    return list(
        dict.fromkeys(
            tuple(tuple(o) if o else 0 for o in option[k]) for k in draw.MODES
        )
    )


def search(options, score, initial):
    out = dict(initial)
    pool = [menu(x) for x in options]
    n = math.prod(map(len, pool))
    if not options or initial["sewn"] == 0:
        return out, n, 0
    if n > 4096:
        return {k: 4 if initial[k] else 0 for k in RES}, n, 1
    for choice in product(*pool):
        trial = score(choice)
        for k in RES:
            out[k] = max(out[k], trial[k])
    return out, n, 0


def evaluate(items, sig, ref):
    pred, src, hist = items
    if not (
        pred["input"][draw.src.STUDY]
        == hist["input"][draw.src.STUDY]
        == sig[draw.src.STUDY]
        and pred["rank"] == src["rank"] == hist["rank"]
    ):
        raise ValueError("Changed plan")
    options = pred["options"]
    laws = hist["laws"]["height"]
    if (
        pred["eligible"] * 2 != laws["flip"]
        or len(options) * 2 != laws["flip"] - laws["amount"]
    ):
        raise ValueError("Wrong orbit count")
    sizes = src["sizes"]
    rows = draw.src.normalize(sizes, src["arms"]["original"])
    ops = [s[-1] for s in rows]
    slots = [i for o in options for i in o["indices"]]
    if len(slots) != len(set(slots)) or [ops[i] for i in slots] != [
        op for o in options for op in o["original"]
    ]:
        raise ValueError("Different operations")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    rings = {k: ordered.rings(target, k == "sewn") for k in RES}
    cache = {}

    def score(choice):
        key = json.dumps(choice, separators=(",", ":"))
        if key not in cache:
            v = ops.copy()
            for i, cmd in zip(slots, (z for pair in choice for z in pair), strict=True):
                v[i] = cmd
            data = ordered.annotated((sizes, [s[:3] for s in rows]), ops=v)
            cache[key] = {
                k: int(ordered.match(ordered.rings(data, k == "sewn"), t))
                for k, t in rings.items()
            }
        return cache[key]

    scores = {k: score([o[k] for o in options]) for k in draw.MODES}
    orig = scores["original"]
    if any(orig[k] != hist["scores"]["original"][k] for k in RES):
        raise ValueError("Changed baseline")
    scores["bound"], count, cap = search(options, score, orig)
    for s in scores.values():
        if s["exact"] > s["sewn"] or any(
            bool(s[k]) != bool(orig[k]) or s[k] > scores["bound"][k] for k in RES
        ):
            raise ValueError("Invalid relaxation or bound")
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "eligible": pred["eligible"],
        "pairs": len(options),
        "numeric": sum(o["numeric"] for o in options),
        "ties": sum(o["tied"] for o in options),
        "count": count,
        "capped": cap,
        "changed": {
            m: int(any(o[m] != o["original"] for o in options)) for m in draw.MODES
        },
    }


def tables(rows):
    result = {}
    support = []
    for group, n in base.base.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed evaluation population")
        support.append(
            {
                "group": group,
                "n": n,
                **{
                    k: sum(r[k] for r in seq)
                    for k in ("eligible", "pairs", "numeric", "ties", "capped")
                },
                "max_choices": max(r["count"] for r in seq),
                "affected": sum(bool(r["pairs"]) for r in seq),
                "viable": sum(
                    bool(r["pairs"] and r["scores"]["original"]["sewn"]) for r in seq
                ),
                **{m: sum(r["changed"][m] for r in seq) for m in draw.MODES[1:]},
            }
        )
        for m, k in product(MODES, RES):
            z = {"group": group, "arm": m, "resolution": k, "n": n}
            scores = [(r["scores"][m][k], r["scores"]["original"][k]) for r in seq]
            for j, t in enumerate(base.LEVELS, 1):
                z[t] = sum(a >= j for a, b in scores)
                z[t + "_gain"] = sum(a >= j > b for a, b in scores)
                z[t + "_loss"] = sum(a < j <= b for a, b in scores)
            result[group, m, k] = z
    gates = []
    for m in MODES[1:]:

        def net(g, k, t, arm=m):
            return result[g, arm, k][t] - result[g, "original", k][t]

        a, b, c, d = (
            net("all", "sewn", "full"),
            net("novel", "sewn", "full"),
            net("all", "exact", "full"),
            net("all", "sewn", "side"),
        )
        gates.append(
            {
                "arm": m,
                "sewn_full": a,
                "novel_full": b,
                "exact_full": c,
                "sewn_side": d,
                "eligible": int((a >= 5 or b >= 2) and min(c, d) >= 0),
            }
        )
    return {
        "reflected_consensus_scores.csv": list(result.values()),
        "reflected_consensus_support.csv": support,
        "reflected_consensus_gate.csv": gates,
    }


def run(root, paired, refs, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or old["code"] != digest(Path(base.__file__))
        or old["paired"] != digest(paired / "paired.json")
        or old["refs"] != digest(refs)
    ):
        raise ValueError("Different archive or scorer")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": old["paired"],
        "refs": old["refs"],
        "archives": {
            draw.STUDY: DRAW,
            draw.src.STUDY: draw.PARENT,
            base.STUDY: HISTORY,
        },
    }
    store = draw.src.store
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
