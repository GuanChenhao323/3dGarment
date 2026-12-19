"""Numerical support tests on a full Typed vocabulary and reference-assisted panel mapping."""

import argparse
import json
from pathlib import Path

from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from dictionary_support import recover, test_support
from draw_port_stream import checked
from grade_cover_votes import STRATA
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

PLAN = Path("docs/dictionary-amount-support.md")
PARENT = "1a6009dba1242b9c58d181f02d3a28ecb1125570217c541c61823ba5f4773173"


def tables(rows):
    t = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed population")
        if not g:
            continue
        for k in ("identity", "exact", "sewn"):
            z = [r["result"][k] for r in g]
            t.append(
                {
                    "support": tag,
                    "mode": k,
                    "n": len(g),
                    "roles": sum(r["roles"][k] for r in g),
                    "unknown": sum(d["level"] < 0 for d in z),
                    **{
                        f: sum(d["level"] >= i for d in z)
                        for i, f in enumerate(("range", "slot", "vector", "median"), 1)
                    },
                    "max_nodes": max(d["nodes"] for d in z),
                }
            )
    return {"typed_dictionary_numbers.csv": t}


def run(data, root, paired, refs, first, published):
    private(root)
    folder = root / "typed_vocabulary_limit"
    a, idx = inputs(folder, "all", "audit_dictionary_limit")
    spec = root / "typed_fit"
    fit = spec / "all/done.json"
    if not (
        digest(fit) == ORIGINAL
        and digest(folder / "all/done.json") == PARENT
        and a["paired"] == digest(paired / "paired.json")
        and digest(refs) == a["refs"]
    ):
        raise ValueError("Source drift")
    m = read(fit)
    if digest(spec / "protocol.json") != m["source"]:
        raise ValueError("Fit drift")
    cfg = read(spec / "protocol.json")["original"]
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    samples = recover(data, paired, lib, cfg["data"], a["paired"])
    print("classes", len(samples), flush=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(PLAN),
        "sources": [PARENT, ORIGINAL],
        "helpers": {
            **a["helpers"],
            **signature(
                ("dictionary_support", "audit_dictionary_limit", "train_typed_links")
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
        tgt = annotated(graph, truth=expected(*reference(r)))
        truth = rings(tgt, False), rings(tgt, True)
        result = {}
        roles = {}
        for k in ("identity", "exact", "sewn"):
            z = old["result"][k]["level"]
            if z < 0:
                raise ValueError("Unresolved parent")
            roles[k] = int(z >= 3)
            result[k] = (
                test_support(lib, tgt, truth, k, samples)
                if z == 3
                else {"level": 4 if z == 4 else 0, "nodes": 0}
            )
        levels = [v["level"] for v in result.values() if v["level"] >= 0]
        if levels != sorted(levels):
            raise ValueError("Non-nested coverage")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": idx[name],
                        **{k: old[k] for k in STRATA if k != "all"},
                        "roles": roles,
                        "result": result,
                    }
                )
            )
        )
        if first or i % 50 == 0:
            print("checked", i, flush=True)
    out = root / "typed_dictionary_numbers"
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
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    flag = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        flag.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
