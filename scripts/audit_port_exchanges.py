"""Cross-check the first obstruction and test one oracle port-balanced exchange."""

import argparse
import json
from pathlib import Path

from audit_neutral_order import REASONS, partition
from boundary_bundles import compile_actions, encode
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from port_exchanges import components, exchange, legal_actions, owners
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_multiplicity import measure
from stitch_topology import structure

from sewable.gen.stitch_program import compact

FIT = "3a2ceb4fa610b8d5d1bc27362474e2dc22fe1611d919bfd6a76531abc58c1e1b"
SRC = {
    "boundary_role_plans": (
        "plan_boundary_roles",
        "4bc3a76e007e88b4c0e7cbde3c289440ffab5d71e2b124250c1dd23f84ebda91",
    ),
    "role_outlines": (
        "draw_role_pool",
        "ad97c03ac662bc126c1517124ecef5c226bc700b04fe3bcd5e4724c8adf464e2",
    ),
    "boundary_role_pool_grade": (
        "grade_role_pool",
        "da707cf573fbe72b1a8b83c35579d2a9499618c398885b8ea1030fa7316a34e6",
    ),
    "role_execution": (
        "verify_role_draw",
        "0deea36ece1ffe9f7dc5a8ad1679efad01c4ed419ae8fc0ff3b62cf8997f0849",
    ),
}
SPEC = Path("docs/port-exchanges.md")


def options(m):
    return {
        tuple(k): [tuple(v) if len(k) == 1 else tuple(map(tuple, v)) for v in vv]
        for k, vv in zip(m["keys"], m["vocab"], strict=True)
    }


def diagnose(plans, d, b, e, ref, vocab):
    v = plans["plans"]["latent"]
    raw = e["scores"]["raw"]
    obj = d["drawing"]["geometry"]
    g = structure(obj)
    gt = json.loads(ref["geometry_text"])
    t = structure(gt)
    pred = {
        k: opts[j] for (k, opts), j in zip(vocab.items(), v["picks"], strict=True) if j
    }
    truth = encode({"panels": gt["panels"], "stitches": t[1]})
    top = b["base"]["latent"]
    if not (
        compile_actions(pred) == v["actions"]
        and shape(v["actions"]) == g
        and all(top[k] == z for k, z in compare(g, t).items() if k in top)
    ):
        raise ValueError("Changed drawing")
    p = parse_output(compact(obj), "geometry")[0]
    first, witness = partition(g, t, top, raw, p, reference(ref)[0])
    data = measure(g, t, top, "ok")
    blocks = []
    if not top["incidence"]:
        target = graph(t)
        for keys in components(pred, truth, owners(pred), owners(truth)):
            known = all(truth.get(k, ()) in vocab.get(k, ()) for k in keys)
            seq = legal_actions(exchange(pred, truth, keys))
            success = seq is not None and isomorphic(graph(shape(seq)), target)
            blocks.append(
                {
                    "keys": keys,
                    "known": int(known),
                    "valid": int(seq is not None),
                    "success": int(success),
                }
            )
        if not blocks:
            raise ValueError("Empty difference")
    return dict(
        first=first,
        witness=witness,
        detail=data,
        blocks=blocks,
        panel_delta=len(g[0]) - len(t[0]),
        **{k: e[k] for k in ("novel", "unseen")},
    )


def tables(rows):
    counts = []
    distribution = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n or sum(r["first"] in REASONS for r in g) != n:
            raise ValueError("Invalid cohort")
        for reason in REASONS:
            z = [r for r in g if r["first"] == reason]
            counts.append(
                {
                    "support": tag,
                    "reason": reason,
                    "n": len(z),
                    "fewer_panels": sum(r["panel_delta"] < 0 for r in z),
                    "fewer_stitches": sum(r["detail"]["delta"] < 0 for r in z),
                    "neighbors": sum(r["detail"]["reason"] == "neighbors" for r in z),
                    "contracted": sum(r["detail"]["contracted"] for r in z),
                    "ordered": sum(r["detail"]["order"] for r in z),
                }
            )

        def stats(misses):
            any_ok = [b for b in misses if any(v["success"] for v in b)]
            known = [b for b in any_ok if any(v["known"] and v["success"] for v in b)]
            proper = [b for b in known if len(b) > 1]
            return {
                "missed": len(misses),
                "multiple": sum(len(b) > 1 for b in misses),
                "in_menu": sum(all(v["known"] for v in b) for b in misses),
                "oracle": len(any_ok),
                "known": len(known),
                "proper": len(proper),
                "small_proper": sum(
                    any(v["known"] and v["success"] and len(v["keys"]) <= 4 for v in b)
                    for b in proper
                ),
            }

        for f in ("all", "panels", "stitches", "other"):
            sub = [
                r["blocks"]
                for r in g
                if r["blocks"]
                and f
                in (
                    "all",
                    r["first"] if r["first"] in ("panels", "stitches") else "other",
                )
            ]
            distribution.append(dict(support=tag, reason=f, **stats(sub)))
    return {"exchange_first.csv": counts, "exchange_reach.csv": distribution}


def run(root, paired, refs, first, published):
    private(root)
    fit = root / "boundary_role_fit/all/done.json"
    out = root / "port_exchanges"
    src = [inputs(root / k, "all", s) for k, (s, h) in SRC.items()]
    if not (
        all(digest(root / k / "all/done.json") == h for k, (s, h) in SRC.items())
        and digest(fit) == src[0][0]["fit"] == FIT
        and digest(refs) == src[-1][0]["refs"]
        and digest(paired / "paired.json") == src[0][0]["paired"]
    ):
        raise ValueError("Wrong sources")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": signature(
            (
                "port_exchanges",
                "boundary_bundles",
                "audit_neutral_order",
                "edge_assignment_gap",
                "audit_edge_assignment",
                "ordered_maps",
                "seam_multiplicity",
                "check_slot_incidence",
                "paired_runs",
                "decode_boundary_bundles",
                "score_anonymous_beam",
                "score_prefix_beam",
                "stitch_topology",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "sources": {k: h for k, (s, h) in SRC.items()},
        "spec": digest(SPEC),
        "fit": FIT,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
    }
    if published:
        m, files = inputs(out, "all", Path(__file__).stem)
        if m != meta:
            raise ValueError("Changed metadata")
    vocab = options(read(fit))
    refs = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        entries = [checked(root / k, f, i) for k, (_, f) in zip(SRC, src, strict=True)]
        hashes = [f[f"case_{i:03d}.json"] for _, f in src]
        if entries[-1]["input"] != hashes[1:3] or entries[2]["input"][1] != hashes[0]:
            raise ValueError("Plan mismatch")
        row = dict(rank=i, input=hashes, **diagnose(*entries, refs[i - 1], vocab))
        if published and checked(out, files, i) != json.loads(
            compact({**row, "source": digest(out / "protocol.json")})
        ):
            raise ValueError("Row mismatch")
        rows.append(row)
    reports = {} if first else tables(rows)
    if published:
        for k, v in reports.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Changed report")
    else:
        seal(out, meta, rows, first, reports)
    for k in reports:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
