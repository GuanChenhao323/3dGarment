"""Audit the full Typed dictionary under panel permutation and optional free-edge relaxation."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import MAX_LIVE
from audit_bundle_counts import vocabulary
from audit_cover_instructions import GRADE
from audit_ordered_instructions import STAGES, annotated
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_cover_votes import STRATA
from marginal_draw import seal
from ordered_dictionary import Library, analyze
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

PLAN = Path("docs/typed-vocabulary-limit.md")
COVER = "52bb1fd23c424daf7a2a4ae7bd47c19c38bbbabe6b9b96324ec2320b701ae06a"


def tables(rows):
    t = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed population")
        if not g:
            continue
        for k in ("identity", "exact", "sewn"):
            z = [v["result"][k] for v in g]
            t.append(
                {
                    "support": tag,
                    "mode": k,
                    "n": len(z),
                    "unknown": sum(r["level"] < 0 for r in z),
                    **{
                        x: sum(r["level"] >= j for r in z)
                        for j, x in enumerate(STAGES, 1)
                    },
                    "open": sum(r["open"][k] for r in g),
                    "max_nodes": max(r["nodes"] for r in z),
                }
            )
    return {"typed_vocabulary_limit.csv": t}


def run(root, paired, refs, first, published):
    private(root)
    folder = root / "cover_instructions"
    a, idx = inputs(folder, "all", "audit_cover_instructions")
    fit = root / "typed_fit/all/done.json"
    g, _ = inputs(root / "within_grade", "all", "grade_within_roster")
    if not (
        digest(fit) == ORIGINAL
        and digest(folder / "all/done.json") == COVER
        and a["sources"][-1] == GRADE == digest(root / "within_grade/all/done.json")
        and digest(refs) == g["refs"]
    ):
        raise ValueError("Source drift")
    m = read(fit)
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(PLAN),
        "sources": [COVER, ORIGINAL],
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "ordered_dictionary",
                    "audit_cover_instructions",
                    "plan_typed_links",
                    "boundary_bundles",
                    "anonymous_pattern",
                    "read_bundle_roles",
                    "stitch_topology",
                    "audit_bundle_counts",
                    "audit_realized_graphs",
                )
            ),
        },
    }
    ref = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(folder, idx, i)
        r = ref[i - 1]
        graph = structure(json.loads(r["geometry_text"]))
        if len(graph[1]) > MAX_LIVE:
            raise ValueError("Need to bound live ports")
        tgt = annotated(graph, truth=expected(*reference(r)))
        result = analyze(lib, tgt)
        q = old["values"]["all"]
        present = {k: int(q["operations_" + k] or q["mode_" + k]) for k in result}
        for k, z in result.items():
            if z["level"] < 0:
                continue
            if present[k] and z["level"] < 4:
                raise ValueError("Missing archived program")
            if k == "sewn" and z["level"] < max(
                [0]
                + [
                    v
                    for v, f in (
                        (1, "oriented"),
                        (2, "operations2"),
                        (3, "operations3"),
                    )
                    if q[f]
                ]
            ):
                raise ValueError("Missing archived stage")
            if k == "exact" and q["exact"] and z["level"] < 1:
                raise ValueError("Missing contour")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": idx[name],
                        **{k: old[k] for k in STRATA if k != "all"},
                        "open": present,
                        "result": result,
                    }
                )
            )
        )
        if first or i % 50 == 0:
            print("checked", i, flush=True)
    out = root / "typed_vocabulary_limit"
    t = tables(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, fs = inputs(out, part, Path(__file__).stem)
    if meta != stamp or any(
        checked(out, fs, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Audit drift")
    for k, v in t.items():
        path = out / part / k
        if (
            render(v) != path.read_bytes()
            or published
            and path.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Table drift")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    flag = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        flag.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
