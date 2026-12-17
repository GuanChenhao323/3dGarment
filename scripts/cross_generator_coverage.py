"""Measure independent generator coverage of the fixed eight-schedule misses."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stitch_addresses import tables as lookup_tables
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from project_stitch_addresses import answers
from score_coupled_images import cohort
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import structure

SOURCES = {
    "selection_ceiling": (
        "selection_ceiling",
        "3e0cf9b818d51965600d1443bbf541349c035fbaf656c9664e8902a0d21fc055",
    ),
    "full_incidence": (
        "full_incidence",
        "682f12dc96af18d2d467a70a0c8d07865c7a533e1c7a918dd1c5e8ee56408569",
    ),
    "topology": (
        "grade_conditional_links",
        "d48e612a65756d9ea5ccea28f962f305b02c5ffc95af220a54b630095cb68637",
    ),
    "ordered_radius": (
        "audit_neutral_order",
        "0712532e6103e183c599fc8c141b1eaba55ea57b8fdf82a0941eeec20bf5c119",
    ),
    "draw8": (
        "project_stitch_addresses",
        "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd",
    ),
    "grade8": (
        "grade_stitch_addresses",
        "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a",
    ),
}
STRUCTURE = ("panels", "stitches", "degrees", "multiplicity")
BREAKS = (*STRUCTURE, "order", "free", "exact")
ARMS = {"geometry": "geometry_procedure", "program": "program_emitted"}
KEYS = ("complete", "verified", "full_rule", "joint", "t2", "strict")
FLAGS = ("both", "incidence", "oriented", "exact")


def partition(z, totals):
    bad = [k for k in STRUCTURE if totals["miss_" + k]]
    if len(bad) != 1 - z["incidence"]:
        raise ValueError("Graph partition")
    if bad:
        return bad[0]
    if not z["oriented"]:
        return "order"
    return "exact" if z["exact"] else "free"


def metrics(z, v):
    if not (
        v["joint"] <= v["verified"] <= v["complete"] and v["joint"] <= v["full_rule"]
    ):
        raise ValueError("Inconsistent grade")
    return {
        **{k: z[k] for k in FLAGS},
        **{k: v[k] for k in KEYS},
        "exact_joint": z["exact"] * v["joint"],
        "incidence_joint": z["incidence"] * v["joint"],
    }


def union(rows):
    return {k: max(m[k] for m in rows) for k in rows[0]}


def one(items, sig, case, ref, texts, i):
    c, f, t, o, d, g = items
    if not (
        o["input"]["topology"] == f["input"][1] == sig["topology"]
        and t["input"][0] == f["input"][0]
        and c["tags"] == t["tags"]
        and g["input"] == sig["draw8"]
        and d["design"] == case["design_id"]
        and i == case["rank"]
        and all(case[k] == ref[k] for k in ("images", "garment_id", "design_id"))
    ):
        raise ValueError("Different designs")
    z = t["results"]["joint"]
    if (
        any(z[k] != f["totals"][k] for k in ("incidence", "oriented", "exact"))
        or o["oriented"] != z["oriented"]
    ):
        raise ValueError("Structural drift")
    reason = partition(z, f["totals"])
    if len(c["scores"]) != 8:
        raise ValueError("Missing schedule")
    m = {"menu": union([metrics(z, v) for v in c["scores"].values()])}
    target = structure(json.loads(ref["geometry_text"]))
    for arm, method in ARMS.items():
        v = g["results"][method]
        q = levels(draft(texts[arm][i - 1], arm), target)
        if q["valid"] + v["generation_rejected"] != 1:
            raise ValueError("Parsing drift")
        m[arm] = metrics(q, v)
    m["either"] = union([m[k] for k in ARMS])
    return {
        "scores": m,
        "stage": reason,
        "parent": o["reason"],
        "unique": o.get("unique", 0),
        "unseen": int("unseen" in t["tags"]),
        "novel": int(f["target"] != "seen"),
    }


def decision(n, graphs):
    return "execution" if n >= 10 else "redraw" if graphs >= 10 else "generation"


def tables(rows):
    results = []
    parents = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        data = [r for r in rows if tag == "all" or r[tag]]
        missing = [r for r in data if not r["scores"]["menu"]["complete"]]
        if len(data) != n or tag == "all" and len(missing) != 303:
            raise ValueError("Wrong cohort")
        groups = {
            "total": data,
            "missing": missing,
            "wrong_graph": [r for r in missing if r["stage"] in STRUCTURE],
        }
        groups.update({k: [r for r in missing if r["stage"] == k] for k in BREAKS})
        for name, subset in groups.items():
            for k in ("menu", "geometry", "program", "either"):
                results.append(
                    {
                        "support": tag,
                        "subset": name,
                        "method": k,
                        "n": len(subset),
                        **{
                            m: sum(r["scores"][k][m] for r in subset)
                            for m in rows[0]["scores"][k]
                        },
                    }
                )
        ok = [r for r in missing if r["stage"] not in STRUCTURE]
        for k in ("all", "panel", "edge", "tied", "complete", "limited"):
            sub = [r for r in ok if k == "all" or r["parent"] == k]
            parents.append(
                {
                    "support": tag,
                    "parent": k,
                    "n": len(sub),
                    "oriented": sum(r["scores"]["menu"]["oriented"] for r in sub),
                    "unique": sum(r["unique"] for r in sub),
                    "exact": sum(r["scores"]["menu"]["exact"] for r in sub),
                }
            )
        if len(ok) != sum(
            r["n"] for r in parents if r["support"] == tag and r["parent"] != "all"
        ):
            raise ValueError("Lost parent")
    a = {
        r["subset"]: r
        for r in results
        if r["support"] == "all" and r["method"] == "either"
    }
    x, y = a["missing"]["joint"], a["wrong_graph"]["incidence"]
    return {
        "cross_generator_scores.csv": results,
        "cross_generator_parents.csv": parents,
        "cross_generator_decision.csv": [
            {"additional_joint": x, "graphs": y, "next": decision(x, y)}
        ],
    }


def run(root, paired, refs, val, adr, first, published):
    private(root)
    paths = {k: root / k for k in SOURCES}
    paths.update(draw8=adr / "inputs/generated", grade8=adr / "grade/generated")
    src = {k: inputs(paths[k], "all", v) for k, (v, _) in SOURCES.items()}
    hashes = {k: digest(p / "all/done.json") for k, p in paths.items()}
    locked(val / "graded.json", DEVELOPMENT)
    paired8 = val.parent / "paired"
    plan = read(root / "plans/protocol.json")
    if not (
        plan["paired"] == digest(paired / "paired.json")
        and digest(root / "plans/all/done.json")
        == src["full_incidence"][0]["sources"]["plans"]
        and digest(paired / "geometry.val.jsonl")
        == digest(paired8 / "geometry.val.jsonl")
    ):
        raise ValueError("Different paired orders")
    cases, texts, source = answers(paired8, val, False)
    if not (
        hashes == {k: v for k, (_, v) in SOURCES.items()}
        and src["grade8"][0]["refs"] == src["topology"][0]["refs"] == digest(refs)
        and src["draw8"][0]["paired"] == digest(paired8 / "paired.json")
        and src["grade8"][0]["draw"] == digest(paths["draw8"] / "protocol.json")
        and read(paths["draw8"] / "all_source.json") == {"source": source}
        and digest(paths["draw8"] / "all_source.json")
        == src["draw8"][1]["all_source.json"]
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "plan": digest(Path("docs/cross-generator-coverage.md")),
        "validation": DEVELOPMENT,
        "helpers": signature(
            (
                *[v for v, _ in SOURCES.values()],
                "score_coupled_images",
                "select_by_draft",
                "audit_sewn_order",
                "stitch_topology",
                "paired_endpoint",
                "score_stitch_program",
                "predict_stitch_program",
                "marginal_draw",
                "draw_port_stream",
                "compare_vertex_transfer",
                "check_plan_evidence",
            )
        ),
    }
    out = root / "cross_generator"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed results")
        print("Verified cross-generator results")
        return
    truth = cohort(paired, refs)
    rows = []
    replay = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(paths[k], f, i) for k, (_, f) in src.items()]
        replay.append(items[-1]["results"])
        rows.append(
            {
                "rank": i,
                "input": sig,
                **one(items, sig, cases[i - 1], truth[i - 1], texts, i),
            }
        )
        if i % 100 == 0:
            print("paired", i, flush=True)
    if (
        not first
        and render(lookup_tables(replay)["scores.csv"])
        != (Path("reports/paired8_lookup_scores.csv")).read_bytes()
    ):
        raise ValueError("Published lookup totals differ")
    data = {} if first else tables(rows)
    seal(out, stamp, rows, first, data)
    if not first:
        print(render(data["cross_generator_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "val", "adr"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
