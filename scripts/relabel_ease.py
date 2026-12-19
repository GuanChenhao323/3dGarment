"""Compare program recovery with and without lookup ease on identical proposals."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_four_free import SOURCES as ORIGINAL
from draw_four_free import block, fetch, sources, validate
from draw_port_stream import checked
from grade_four_free import SOURCES
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from program_relabeling import named
from resolve_program_symmetry import align
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

METHODS = ("procedure", "separate", "flat", "add")


def ablate(lookup, pred):
    if lookup.keys() != pred.keys() or any(op[0] == "ease" for op in pred.values()):
        raise ValueError("Different arms")
    flat = dict(lookup)
    added = dict(pred)
    for key, op in lookup.items():
        if op[0] == "ease":
            flat[key] = ["seam_equal", *key]
            if pred[key][0] == "seam_equal":
                added[key] = op
    return {"procedure": lookup, "separate": pred, "flat": flat, "add": added}


def single(src, idx, truth):
    p = src["edge_budget_plans"]["candidates"][idx]
    v = src["four_free_draw"]
    k = v["owners"][idx]
    raw = v["entries"][k] if k == str(idx) else block(src["draw"]["drawings"][k])
    validate(raw, p["actions"])
    row = raw["entries"]["separate"]
    links = [pair(a, b) for a, b, _ in shape(p["actions"])[1]]
    methods = named(p, links)
    ops = expand(row["drawing"]["geometry"], row["rules"])
    methods["separate"] = {pair(*op[1:3]): op for op in ops}
    return align(links, ablate(methods["procedure"], methods["separate"]), truth)


def tables(rows, first):
    out = []
    delta = []
    for tag in ("all", "ease", "noease", "unseen", "novel"):
        g = [r for r in rows if tag == "all" or r[tag]]
        if not g:
            continue
        for width in (1, 4):
            vals = {}
            for m in METHODS:
                score = [
                    int(
                        any(
                            p["methods"][m]["reason"] == "possible"
                            for p in r["paths"][:width]
                        )
                    )
                    for r in g
                ]
                vals[m] = score
                if tag == "ease" and m in ("flat", "separate") and sum(score):
                    raise ValueError("Missing ease")
                out.append(
                    {
                        "support": tag,
                        "width": width,
                        "method": m,
                        "n": len(g),
                        "possible": sum(score),
                    }
                )
            for m, c in (
                ("procedure", "separate"),
                ("flat", "separate"),
                ("procedure", "flat"),
                ("add", "separate"),
                ("add", "procedure"),
            ):
                z = [x - y for x, y in zip(vals[m], vals[c], strict=True)]
                delta.append(
                    {
                        "support": tag,
                        "width": width,
                        "method": m,
                        "control": c,
                        "n": len(g),
                        "gain": z.count(1),
                        "loss": z.count(-1),
                    }
                )
    return {"easebound_counts.csv": out, "easebound_pairs.csv": delta}


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files, origin = sources(root, SOURCES)
    h = digest(paired / "paired.json")
    prior = meta["material_grade"]
    new = meta["four_free_draw"]
    if not (
        prior["paired"] == h == new["paired"]
        and prior["refs"] == digest(refs) == meta["edge_budget_grade"]["refs"]
        and new["spec"] == digest(Path("docs/four-free-plans.md"))
        and new["origin"] == {k: origin[k] for k in ORIGINAL}
        and prior["origin"]["draw"] == origin["draw"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": prior["refs"],
        "spec": digest(Path("docs/program-relabeling.md")),
        "origin": origin,
        "modules": prior["modules"],
        "helpers": {
            **prior["helpers"],
            **new["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_four_free",
                    "program_relabeling",
                    "score_rule_recovery",
                    "compare_visible_repairs",
                )
            ),
        },
    }
    before, archive0 = inputs(root / "relabel_exact", "all", "resolve_program_symmetry")
    if any(before[k] != info[k] for k in ("paired", "refs", "origin", "spec")):
        raise ValueError("Changed original study")
    info["baseline"] = digest(root / "relabel_exact/all/done.json")
    out = root / "ease_bound"
    info["ablation"] = digest(Path("docs/relabel-ease.md"))
    info["helpers"].update(signature(("resolve_program_symmetry",)))
    if published:
        old, archive = inputs(out, "all", "relabel_ease")
        if old != info:
            raise ValueError("Changed inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, sig = fetch(root, files, i)
        prev = checked(root / "relabel_exact", archive0, i)
        if prev["input"] != sig:
            raise ValueError("Unpaired source")
        result = {
            k: v
            for k, v in prev.items()
            if k not in ("input", "source", "rank", "paths")
        }
        req = expected(*reference(truth[i - 1]))
        paths = []
        for j, z in enumerate(prev["paths"]):
            if not src["edge_budget_grade"]["candidates"][j]["stitches"]:
                if any(m["reason"] != "count" for m in z["methods"].values()):
                    raise ValueError("Wrong skipped stage")
                paths.append({"methods": {m: {"reason": "count"} for m in METHODS}})
                continue
            fixed = single(src, j, req)
            if not z["limited"]:
                for m in ("procedure", "separate"):
                    a, b = z["methods"][m], fixed["methods"][m]
                    if a["reason"] != b["reason"] or a.get("edits") != b.get("edits"):
                        raise ValueError("Different optimum")
            paths.append(fixed)
        result["paths"] = paths
        result["ease"] = any(v[0] == "ease" for v in req.values())
        result["noease"] = not result["ease"]
        if (
            result["base_rule"]
            and paths[0]["methods"]["separate"]["reason"] != "possible"
        ):
            raise ValueError("Excluded actual match")
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = tables(rows, first)
    if not published:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published) and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Manifest drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
