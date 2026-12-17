"""Test which second-ranked options cannot be omitted when realizing a new graph."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_cover import witness
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from measure_recombination import menus
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact

SOURCE = "e600e123eca3adce28541710cab6eef5c22a96854f29e13d9f027ecdd8bf4c93"


def probe(search, choices, target, prior):
    keep = dict(menus(search, choices))["top_two"]
    extra = np.isin(keep, choices["top_two"])
    panel = search.is_panel[keep]
    checks = {}

    def solve(key, ids):
        v = witness(search, ids, target, "incidence")
        checks[key] = v
        return v["status"]

    masks = solve("masks_only", keep[~extra | panel])
    links = solve("links_only", keep[~extra | ~panel])
    both = solve("both", keep)
    if both != "feasible" or "unknown" in (masks, links):
        raise ValueError("Unresolved counterfactual")
    result = {
        "masks_suffice": int(masks == "feasible"),
        "links_suffice": int(links == "feasible"),
        "both_needed": int(links == masks == "infeasible"),
        "original_miss": int(prior),
    }
    active = search.offsets[:-1] + np.asarray(checks["both"]["picks"])
    selected = sorted(set(active) & set(choices["top_two"]))
    forced = []
    for j in selected:
        status = solve("omit_" + str(j), keep[keep != j])
        if status == "unknown":
            raise ValueError("Omission unresolved")
        if status == "infeasible":
            forced.append(int(j))
    if not selected:
        raise ValueError("Top one was sufficient")
    for kind, flag in (("mask", True), ("link", False)):
        items = [j for j in forced if bool(search.is_panel[j]) == flag]
        skipped = sum(int(j == search.offsets[search.groups[j]]) for j in items)
        result[kind + "_forced"] = len(items)
        result[kind + "_skips"] = skipped
        result[kind + "_designs"] = int(bool(items))
    if (result["masks_suffice"] and result["link_forced"]) or (
        result["links_suffice"] and result["mask_forced"]
    ):
        raise ValueError("Contradictory necessity")
    result.update(any_forced=int(bool(forced)), multiple_forced=int(len(forced) > 1))
    return {"summary": result, "forced": forced, "checks": checks}


def table(rows):
    result = []
    for label in ("added", "missing", "covered"):
        g = [
            r["summary"]
            for r in rows
            if label == "added"
            or (label == "missing") == bool(r["summary"]["original_miss"])
        ]
        if g:
            result.append(
                {
                    "support": label,
                    "n": len(g),
                    **{k: sum(r[k] for r in g) for k in g[0]},
                }
            )
    return result


def run(root, paired, refs, first, published):
    private(root)
    a = root / "local_choices"
    b = root / "local_recombination"
    am, ai = inputs(a, "all", "local_choices")
    bm, bi = inputs(b, "all", "measure_recombination")
    fit = root / "typed_fit/all/done.json"
    if not (
        am["paired"] == digest(paired / "paired.json")
        and am["fit"] == digest(fit)
        and bm["inputs"] == digest(a / "all/done.json")
        and bm["refs"] == digest(refs)
        and digest(b / "all/done.json") == SOURCE
    ):
        raise ValueError("Changed source")
    m = read(fit)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    search = Search(keys, vocab)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {**bm["helpers"], **signature(("measure_recombination",))},
        "plan": digest(Path("docs/second-choice.md")),
        "source": SOURCE,
    }
    out = root / "required_choices"
    ranks = []
    for name in sorted(bi):
        if not name.startswith("case_"):
            continue
        i = int(name[5:8])
        s = checked(b, bi, i)["summary"]
        if s["top_two"]["incidence"] == 1 and s["top_one"]["incidence"] == 0:
            ranks.append(i)
    if len(ranks) != 12:
        raise ValueError("Unexpected targets")
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        data = render(table([checked(out, ff, i) for i in ranks]))
        if (
            prev != meta
            or data != (out / "all/required_choices.csv").read_bytes()
            or data != Path("reports/required_choices.csv").read_bytes()
        ):
            raise ValueError("Changed analysis")
        print("Verified required choices")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    truth = cohort(paired, refs)
    prev = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    saved = {}
    for i in ranks[:2] if first else ranks:
        name = f"case_{i:03d}.json"
        x = checked(b, bi, i)
        if x["input"][0] != ai[name]:
            raise ValueError("Different input")
        rec = probe(
            search,
            checked(a, ai, i)["choices"],
            structure(json.loads(truth[i - 1]["geometry_text"])),
            x["missing"],
        )
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": digest(out / "protocol.json"),
                    "input": bi[name],
                    **rec,
                }
            )
        )
        if prev and i in ranks[:2] and checked(out, prev, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    summary = table(rows)
    finish(out, "first" if first else "all", saved, {"required_choices.csv": summary})
    print(render(summary).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
