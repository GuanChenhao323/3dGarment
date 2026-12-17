"""Can the emitted local menus carry an unseen graph when given the target?"""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_cover import STAGES, check, witness
from boundary_bundles import encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from local_choices import LEVELS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

CONTROL = "3357698e61356c03aefdb30825f5bb358ee4ca35e5443ba6a5b26bd51d4be146"


def menus(search, choices):
    used = set()
    for key in LEVELS[:-1]:
        ids = choices[key]
        if (
            len(set(ids)) != len(ids)
            or set(ids) & used
            or not set(ids) <= set(search.ind)
        ):
            raise ValueError("Invalid menu")
        used.update(ids)
        yield key, np.array(sorted(used))
    yield LEVELS[-1], search.ind


def direct(search, target):
    sizes, seams = target
    obj = {
        "panels": [{"name": k, "edges": [None] * sizes[k]} for k in sorted(sizes)],
        "stitches": seams,
    }
    g = encode(obj)
    if not set(g) <= set(search.keys):
        return None
    try:
        picks = [
            v.index(g.get(k, ()))
            for k, v in zip(search.keys, search.vocab, strict=True)
        ]
    except ValueError:
        return None
    ids = search.offsets[:-1] + np.array(picks)
    mask = search.A @ np.isin(search.ind, ids)
    if np.any(mask > search.hi) or np.any(mask < search.lo):
        return None
    return ids


def measure(search, choices, target):
    named = direct(search, target)
    zero = np.zeros_like(search.ind)
    result = {}
    for key, keep in menus(search, choices):
        records = {}
        if named is not None and np.isin(named, keep).all():
            item = search.unpack(named, zero, zero)
            replay = check(item["actions"], target, "exact")
            records["exact"] = {
                "status": "feasible",
                "actions": item["actions"],
                "picks": item["picks"],
                "replay": replay,
            }
        else:
            for stage in reversed(STAGES):
                records[stage] = witness(search, keep, target, stage)
                if records[stage]["status"] == "feasible":
                    break
        result[key] = {"n": len(keep), "proof": records}
    return result


def decisions(search, choices, target, results, ceiling):
    summary = {}
    previous = set()
    for key, keep in menus(search, choices):
        records = results[key]["proof"]
        hit = set()
        excluded = set()
        if results[key]["n"] != len(keep):
            raise ValueError("Changed candidate count")
        for stage, item in records.items():
            if item["status"] == "feasible":
                ids = search.offsets[:-1] + np.array(item["picks"])
                zero = np.zeros_like(search.ind)
                if (
                    not np.isin(ids, keep).all()
                    or search.unpack(ids, zero, zero)["actions"] != item["actions"]
                ):
                    raise ValueError("Invalid plan")
                if item["replay"] != check(item["actions"], target, stage):
                    raise ValueError("Different replay")
                hit.update(k for k, v in item["replay"].items() if v)
            elif item["status"] == "infeasible":
                excluded.update(STAGES[STAGES.index(stage) :])
            elif item["status"] != "unknown":
                raise ValueError("Missing status")
        if (previous | hit) & excluded or any(
            ceiling[k] and k in excluded for k in ("both", "incidence", "exact")
        ):
            raise ValueError("Inconsistent bound")
        previous.update(hit)
        summary[key] = {
            k: int(k in previous) if k in previous | excluded else -1 for k in STAGES
        }
    return summary


def tables(rows):
    result = []
    for tag in ("novel", "missing", "covered"):
        group = [
            r
            for r in rows
            if r["novel"] and (tag == "novel" or r["missing"] == (tag == "missing"))
        ]
        if group:
            for key in LEVELS:
                for stage in STAGES:
                    z = [r["summary"][key][stage] for r in group]
                    result.append(
                        {
                            "support": tag,
                            "menu": key,
                            "stage": stage,
                            "n": len(z),
                            "feasible": z.count(1),
                            "infeasible": z.count(0),
                            "unknown": z.count(-1),
                        }
                    )
    return {"local_recombination.csv": result}


def run(root, paired, refs, first, published):
    private(root)
    folder = root / "local_choices"
    control = root / "repeated_coverage"
    a, f = inputs(folder, "all", "local_choices")
    b, g = inputs(control, "all", "repeated_coverage")
    fit = root / "typed_fit/all/done.json"
    if not (
        a["fit"] == digest(fit)
        and a["paired"] == digest(paired / "paired.json")
        and a["plan"] == digest(Path("docs/local-recombination.md"))
        and digest(control / "all/done.json") == CONTROL
    ):
        raise ValueError("Changed source")
    m = read(fit)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    search = Search(keys, vocab)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "anonymous_cover",
                    "count_conditioning",
                    "profile_conditioning",
                    "local_choices",
                    "repeated_coverage",
                    "check_slot_incidence",
                    "score_prefix_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                )
            ),
        },
        "plan": a["plan"],
        "inputs": digest(folder / "all/done.json"),
        "control": CONTROL,
        "refs": digest(refs),
    }
    out = root / "local_recombination"
    if published:
        prior, idx = inputs(out, "all", Path(__file__).stem)
        if prior != stamp:
            raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(control, g, i)
        if not first and not old["novel"]:
            continue
        name = f"case_{i:03d}.json"
        choices = checked(folder, f, i)["choices"]
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        ceiling = old["coverage"]["union"]
        result = (
            checked(out, idx, i)["results"]
            if published
            else measure(search, choices, target)
        )
        summary = decisions(search, choices, target, result, ceiling)
        row = {
            "rank": i,
            "input": [f[name], g[name]],
            "novel": old["novel"],
            "missing": not ceiling["both"],
            "results": result,
            "summary": summary,
        }
        if published:
            before = checked(out, idx, i)
            if any(before[k] != v for k, v in row.items()):
                raise ValueError("Changed diagnosis")
        rows.append(row)
        if not published:
            print("checked", len(rows), flush=True)
    if not first and (len(rows) != 42 or sum(z["missing"] for z in rows) != 28):
        raise ValueError("Wrong split")
    data = tables(rows)
    if published:
        for k, t in data.items():
            if (
                render(t) != (out / "all" / k).read_bytes()
                or render(t) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed counts")
        print("Verified anonymous cover")
        return
    seal(out, stamp, rows, first, data)
    print(render(data["local_recombination.csv"][:16]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
