"""Separate forced panel masks from forced link options on identical predictions."""

import argparse
import json
from pathlib import Path

from audit_bundle_counts import vocabulary
from audit_masked_hints import Restrictions, solve
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

PLAN = Path("docs/masked-families.md")
BASE = "f80a5694c0f04f4ff4c98ce8ada895e5ed0df669cc76f14a5c80b50cacd916b1"


def family(lib, hints, width):
    if len(hints) != len(lib.dec.keys) or width not in (1, 2):
        raise ValueError("Wrong family")
    return [
        v if v < 0 or len(key) == width or v == lib.offsets[lib.dec.offsets[g]] else -1
        for g, (v, key) in enumerate(zip(hints, lib.dec.keys, strict=True))
    ]


def partition(items, level):
    c = dict.fromkeys(
        (
            "unknown",
            "already_missing",
            "pass_both",
            "conflict",
            "panel_blocks",
            "link_blocks",
            "both_block",
        ),
        0,
    )
    for e, p, l, b in items:
        if min(e, p, l, b) < 0:
            cat = "unknown"
        elif not b <= min(p, l) <= max(p, l) <= e:
            raise ValueError("Non-nested witnesses")
        elif e < level:
            cat = "already_missing"
        elif b >= level:
            cat = "pass_both"
        elif min(p, l) >= level:
            cat = "conflict"
        elif l >= level:
            cat = "panel_blocks"
        elif p >= level:
            cat = "link_blocks"
        else:
            cat = "both_block"
        c[cat] += 1
    return {
        **c,
        "panel_only": c["pass_both"] + c["conflict"] + c["link_blocks"],
        "link_only": c["pass_both"] + c["conflict"] + c["panel_blocks"],
        "release_panels": c["conflict"] + c["panel_blocks"],
        "release_links": c["conflict"] + c["link_blocks"],
    }


def tables(rows, first):
    out = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong subset")
        if not g:
            continue
        for kind, k in (("structure", "link"), ("typed", "command")):
            items = [
                tuple(r["levels"][j] for j in ("empty", "panel", k, kind)) for r in g
            ]
            for level, name in enumerate(("ordered", "kind", "donor", "full"), 1):
                out.append(
                    {
                        "support": tag,
                        "lock": kind,
                        "stage": name,
                        "n": len(g),
                        **partition(items, level),
                    }
                )
    return {"masked_families.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "masked_draw": "predict_masked_plans",
        "masked_support": "audit_masked_hints",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    current = src["masked_support"][0]
    fit = root / "typed_fit/all/done.json"
    if (
        seals["masked_support"] != BASE
        or digest(fit) != ORIGINAL
        or current["paired"] != digest(paired / "paired.json")
        or current["refs"] != digest(refs)
        or current["inputs"]["masked_draw"] != seals["masked_draw"]
    ):
        raise ValueError("Wrong study")
    m = read(fit)
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(PLAN),
        "helpers": signature(
            (
                *sources.values(),
                "ordered_dictionary",
                "audit_ordered_instructions",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "inputs": seals,
        "paired": current["paired"],
        "refs": current["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ids = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        draw, case = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if case["input"]["masked_draw"] != ids["masked_draw"]:
            raise ValueError("Wrong case")
        ref = truth[i - 1]
        target = annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        hints = draw["runs"]["typed"]["hints"]
        results = {}
        for k, width, policy in (
            ("panel", 1, "structure"),
            ("link", 2, "structure"),
            ("command", 2, "typed"),
        ):
            results[k] = solve(
                Restrictions(lib, family(lib, hints, width), policy), target
            )
        levels = {k: r["level"] for k, r in {**case["results"], **results}.items()}
        if levels["link"] >= 0 and levels["command"] > levels["link"]:
            raise ValueError("Impossible gain")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": ids,
                        "novel": case["novel"],
                        "unseen": case["unseen"],
                        "levels": levels,
                        "results": results,
                    }
                )
            )
        )
    out = root / "masked_families"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record or any(
        checked(out, saved, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
