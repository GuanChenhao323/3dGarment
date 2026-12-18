"""Assess counterfactual ease permissions on the same verified Program parents."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_amount_prior import EXEC
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest, read, record_json
from program_ease_edit_tables import METHODS, PARENTS, STORED, tables
from project_stitch_addresses import answers
from refine_generated_ease import impose, original
from score_stitch_program import parse_output
from screen_panel_edits import accepts, failures, keys, lengths, ratios, resize
from seam_fragments import signature

PLAN = Path("docs/program-ease-edits.md")


def replace(ops, reverse=False):
    out = []
    for op in ops:
        if op[0] == "ease":
            _, a, b, t = op
            out.append(["ease", b, a, t] if reverse else ["seam_equal", a, b])
        else:
            out.append(op)
    return out


def oracle(requests):
    ops = []
    for key, (kind, donor, value, _) in requests.items():
        a, b = json.loads(key)
        if kind == "seam_equal":
            ops.append([kind, a, b])
        elif donor in (a, b):
            ops.append([kind, donor, b if donor == a else a, value])
        else:
            raise ValueError("Wrong donor")
    return ops


def attempts(p, programs):
    graph = sorted(pair(s.a, s.b) for s in p.stitches)
    if not graph or any(keys(ops) != graph for ops in programs.values()):
        raise ValueError("Different addresses")
    addresses = sorted({v for k in graph for v in k})
    base = lengths(p, addresses)
    policies = {**programs, "proportional": ratios(graph, base)}
    for name in sorted({a[0] for a in addresses}):
        for axis in (0, 1):
            for sign in (-1, 1):
                zero = int(np.ptp(p.panels[name].vertices[:, axis]) == 0)
                cut = 0
                lens = None
                approvals = dict.fromkeys(METHODS, 0)
                if not zero:
                    q = resize(p, name, axis, sign)
                    cut = int(bool(failures(q, [name])))
                    lens = lengths(q, addresses)
                    for k, ops in policies.items():
                        approvals[k] = int(not cut and accepts(ops, lens))
                    approvals["cuttable"] = 1 - cut
                yield (
                    {
                        "panel": name,
                        "axis": axis,
                        "sign": sign,
                        "zero": zero,
                        "cut": cut,
                        "approvals": approvals,
                    },
                    lens,
                )


def check_parent(p, programs, requests):
    # Generate every approval before looking at the reference instructions.
    proposed = list(attempts(p, programs))
    truth = oracle(requests)
    addresses = {v for k in keys(truth) for v in k}
    if (
        keys(programs["emitted"]) != keys(truth)
        or failures(p)
        or not accepts(truth, lengths(p, addresses))
    ):
        raise ValueError("Invalid parent")
    return [
        {
            **edit,
            "allowed": int(
                not edit["zero"] and not edit["cut"] and accepts(truth, lens)
            ),
        }
        for edit, lens in proposed
    ]


def run(val, draw, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    src = [
        (draw, "project_stitch_addresses", DRAW),
        (root / "prior_exec", "execute_amount_prior", EXEC),
        (root / "grade", "grade_program_peers", PREVIOUS),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if any(digest(p / "all/done.json") != h for p, s, h in src):
        raise ValueError("Wrong source")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "plan": digest(PLAN),
        "helpers": {
            **idx[2][0]["helpers"],
            **signature(
                (
                    "refine_generated_ease",
                    "screen_panel_edits",
                    "program_ease_edit_tables",
                    "grade_program_peers",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "guard_cut_geometry",
                )
            ),
        },
    }
    out = root / "ease_edits_v2"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private directory required")
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        t = tables(rows)
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Table drift")
        print("Verified 8B panel edit permissions")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        d, e, base = [
            checked(path, f, i) for (path, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        if e["input"][0] != sig[0] or base["input"][0] != sig[0]:
            raise ValueError("Changed case")
        parents = {}
        z = {"input": sig, "graph": base["key"], "parents": parents}
        eligible = [k for k in PARENTS if base["scores"][k]["verified"]]
        if not eligible:
            return z
        if not z["graph"]:
            raise ValueError("Missing topology")
        p, ops, _ = parse_output(texts["program"][i - 1], "program")
        item = d["drawings"]["program"]
        if ops != operations(item, "emitted"):
            raise ValueError("Wrong program")
        policies = {k: original(item, e, k)["operations"] for k in STORED}
        policies.update({k + "_plain": replace(policies[k]) for k in STORED})
        policies.update(flipped=replace(ops, True), equal=operations(item, "equal"))
        for k in eligible:
            s = original(item, e, k)
            q = impose(p, s["vertices"])
            parents[k] = check_parent(q, policies, base["requests"])
        return z

    archive(out, stamp, first, evaluate, tables)
    if first:
        pilot = {}
        for i in range(1, 501):
            row = checked(root / "grade", idx[2][1], i)
            for k in PARENTS:
                if k not in pilot and row["scores"][k]["verified"]:
                    pilot[k] = i
            if len(pilot) == len(PARENTS):
                break
        if len(pilot) != len(PARENTS):
            raise ValueError("No pilot")
        examples = {
            str(i): evaluate(i, f"case_{i:03d}.json")
            for i in sorted(set(pilot.values()))
        }
        record_json(out / "extra.json", examples)
    else:
        _, f = inputs(out, "all", Path(__file__).stem)
        for i, v in read(out / "extra.json").items():
            x = checked(out, f, int(i))
            if {k: x[k] for k in v} != v:
                raise ValueError("Extra pilot drift")
        print("Verified extra parents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
