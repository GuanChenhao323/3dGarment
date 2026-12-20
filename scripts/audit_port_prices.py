"""Attribute pre-cover conflicts, exact-cover changes and named reference margins."""

import argparse
import json
from base64 import b64decode
from collections import Counter
from pathlib import Path

import numpy as np
from boundary_bundles import encode
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from report_assignment_prior import save
from score_coupled_images import cohort
from seam_fragments import signature
from train_port_prices import ORIGINAL, SPEC, Decoder

from sewable.gen.stitch_program import targets


def joins(options):
    # Retain physical flip but ignore which end was serialized first.
    return {
        (k, i, j, f % 2) for k, v in options.items() if len(k) == 2 for i, j, f in v
    }


def analyze(dec, z, final, target):
    if len(z) != len(dec.groups) or not np.isfinite(z).all():
        raise ValueError("Score width")
    start = dec.offsets[:-1]
    before = np.array(
        [a + np.argmax(z[a:b]) for a, b in zip(start, dec.offsets[1:], strict=True)]
    )
    best = z[before]
    prob = np.exp(z - best[dec.groups])
    prob /= np.bincount(dec.groups, weights=prob)[dec.groups]
    incidence = dec.A[dec.start :]
    conflict = np.array(incidence @ np.isin(dec.ind, before).astype(float))
    soft = incidence @ prob
    out = {
        "raw_consistent": int(not conflict.any()),
        "endpoints_missing": int(conflict.clip(min=0).sum()),
        "endpoints_extra": int(-conflict.clip(max=0).sum()),
        "soft_l1_micro": round(1e6 * abs(soft).sum()),
    }

    def options(ids):
        return {
            k: vs[j]
            for k, vs, j in zip(dec.keys, dec.vocab, ids - start, strict=True)
            if j
        }

    raw = options(before)
    truth = joins(target)
    orig = joins(raw)
    out.update(target=len(truth), local=len(orig), local_hit=len(truth & orig))
    if "actions" not in final:
        return {**out, "failed": 1}
    selected = start + np.asarray(final["picks"])
    lhs = dec.A @ np.isin(dec.ind, selected).astype(float)
    if (
        np.any(lhs < dec.lo)
        or np.any(lhs > dec.hi)
        or not np.array_equal(dec.groups[selected], np.arange(len(start)))
    ):
        raise ValueError("Invalid solution")
    regret = float((best - z[selected]).sum())
    if abs(regret - final["regret"]) > 1e-4:
        raise ValueError("Different decision")
    solved = options(selected)
    chosen = joins(solved)
    out.update(
        failed=0,
        final=len(chosen),
        final_hit=len(chosen & truth),
        restored=len((truth - orig) & chosen),
        lost=len((truth & orig) - chosen),
        harm=len(chosen - orig - truth),
        removed=len(orig - chosen - truth),
        changed=int(bool((before != selected).any())),
        regret_micro=round(1e6 * regret),
    )
    for label, length in (("mask", 1), ("pair", 2)):
        prior = {
            k
            for k in set(raw) | set(target)
            if len(k) == length and raw.get(k) != target.get(k)
        }
        post = {
            k
            for k in set(solved) | set(target)
            if len(k) == length and solved.get(k) != target.get(k)
        }
        out[label + "_errors"] = len(prior)
        out[label + "_fixed"] = len(prior - post)
        out[label + "_broken"] = len(post - prior)
        out[label + "_final"] = len(post)
    out.update(available=0, same=0, gap_micro=0)
    if set(target).issubset(dec.keys):
        try:
            ids = start + np.asarray(
                [
                    v.index(target.get(k, ()))
                    for k, v in zip(dec.keys, dec.vocab, strict=True)
                ]
            )
        except ValueError:
            return out
        lhs = dec.A @ np.isin(dec.ind, ids).astype(float)
        if np.any(lhs < dec.lo) or np.any(lhs > dec.hi):
            return out
        gap = float((z[selected] - z[ids]).sum())
        if gap < -1e-4:
            raise ValueError("Reference scores higher than cover")
        out.update(
            available=1,
            same=int(np.array_equal(selected, ids)),
            gap_micro=round(1e6 * gap),
        )
    return out


def totals(rows):
    table = []
    for group, n in SUPPORT.items():
        g = [r for r in rows if group == "all" or r[group]]
        if len(g) != n:
            raise ValueError("Missing designs")
        for arm in rows[0]["audit"]:
            v = [r["audit"][arm] for r in g]
            keys = sorted({k for z in v for k in z})
            rec = {k: sum(z.get(k, 0) for z in v) for k in keys}
            if (
                not rec["failed"]
                and rec["final_hit"] != rec["local_hit"] + rec["restored"] - rec["lost"]
            ):
                raise ValueError("Repair count")
            table.append({"subset": group, "arm": arm, "n": len(g), **rec})
    return {"price_conflicts.csv": table}


def run(root, paired, refs, first, published):
    private(root)
    src = root / "port_price_draw"
    grade = root / "port_price_grade"
    m, d = inputs(src, "all", "plan_port_prices")
    n, g = inputs(grade, "all", "grade_port_prices")
    fit = root / "typed_fit/all/done.json"
    if not (
        digest(fit) == ORIGINAL
        and m["plan"] == n["plan"] == digest(SPEC)
        and m["paired"] == digest(paired / "paired.json")
        and n["refs"] == digest(refs)
        and digest(src / "all/done.json") == n["inputs"]["port_price_draw"]
    ):
        raise ValueError("Source")
    model = read(fit)
    keys = list(map(tuple, model["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, model["vocab"], strict=True)
    ]
    dec = Decoder(keys, vocab)
    out = root / "port_price_audit"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": signature(
            (
                "train_port_prices",
                "grade_port_prices",
                "plan_port_prices",
                "decode_boundary_bundles",
                "boundary_bundles",
                "score_coupled_images",
                "report_assignment_prior",
            )
        ),
        "draw": digest(src / "all/done.json"),
        "grade": digest(grade / "all/done.json"),
        "plan": digest(SPEC),
    }
    if not published:
        truth = cohort(paired, refs)
        rows = []
        for i in PILOT if first else range(1, 501):
            p = checked(src, d, i)
            r = checked(grade, g, i)
            if r["input"]["port_price_draw"] != d[f"case_{i:03d}.json"]:
                raise ValueError("Different prediction")
            target = encode(
                json.loads(targets(truth[i - 1], excluded=Counter())["geometry"])
            )
            audit = {
                k: analyze(
                    dec,
                    np.frombuffer(
                        b64decode(p["local"][k]["logits"], validate=True), dtype="<f4"
                    ).astype(float),
                    v,
                    target,
                )
                for k, v in p["plans"].items()
            }
            rows.append(
                {
                    "rank": i,
                    "input": g[f"case_{i:03d}.json"],
                    "audit": audit,
                    "novel": r["novel"],
                    "unseen": r["unseen"],
                }
            )
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    print(digest(out / part / "done.json"))
    if first:
        return
    old, idx = inputs(out, "all", Path(__file__).stem)
    if old != stamp:
        raise ValueError("Replay")
    save(out / "all", totals([checked(out, idx, i) for i in range(1, 501)]), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
