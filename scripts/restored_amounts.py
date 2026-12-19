"""Diagnostic replacement of amounts only on restored, independently confirmed gathers."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen, solve_once
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from free_boundary_lengths import restore
from grade_curve_assignment import score
from grade_protected_gathers import SOURCES, verify_source
from grade_stitch_vertex import sealed
from material_stages import check
from plan_conditional_links import private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from train_material_choice import AXIS, rules
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

ORIGINS = {
    **SOURCES,
    "protected_grade": "grade_protected_gathers",
    "plans": "plan_conditional_links",
    "count_draw": "gather_cardinality",
}
ARMS = ("restore", "mode", "grid", "exact")


def modify(original, mode, selected):
    out = {k: list(original) for k in ARMS}
    for i, (side, r) in selected.items():
        if not (
            r >= 1.1
            and original[i]
            and original[i][:2] == mode[i][:2] == ["gather", side]
        ):
            raise ValueError("Wrong gather role")
        grid = float(AXIS[(AXIS - 1 / r).abs().argmin()].reciprocal())
        out["mode"][i] = mode[i]
        out["grid"][i] = ["gather", side, grid]
        out["exact"][i] = ["gather", side, r]
    return out


def targets(src, sig):
    z = src["protected_grade"]
    if (
        any(z["input"][k] != sig[k] for k in SOURCES)
        or src["draw"]["input"] != sig["plans"]
        or src["count_draw"]["input"]["material_draw"] != sig["material_draw"]
    ):
        raise ValueError("Unpaired inputs")
    free, entries, owners = verify_source(src, sig)
    old = entries[owners["restore"]]
    prior = entries[owners["declared"]]["rules"]
    stitches = old["closed"]["drawing"]["geometry"]["stitches"]
    fixed = rules(torch.tensor(src["count_draw"]["actions"]["fixed"]))
    trace = src["grade_outlines"]["proof"]["free"]
    sites = {}
    for idx, (tag, op) in enumerate(
        zip(src["material_stages"]["labels"], trace["ops"], strict=True)
    ):
        i = tag["index"]
        if prior[i] == old["rules"][i] or tag["kind"] != "gather":
            continue
        a, b = stitches[i][:2]
        if prior[i] or op[0] != "gather" or pair(a, b) != pair(*op[1:3]):
            raise ValueError("Wrong address")
        sites[i] = (idx, int(tuple(a) != tuple(op[1])), op[3])
    if not sites or len(sites) != z["effects"]["restore_declared"]["true_sites"]:
        raise ValueError("Unexpected exposure")
    commands = modify(old["rules"], fixed, {i: v[1:] for i, v in sites.items()})
    return free, old, sites, commands


@torch.no_grad()
def generate(ctx, src, i, free, old, commands):
    net, images, cls, rec, heads_ = ctx
    img = images[i - 1 : i]
    seq = src["plans"]["plans"]["joint"]["actions"]
    draft = render_choice(net, img, cls, rec, seq, i, 1.1)["drawing"]
    cache = {}
    entries = {}
    owners = {}
    for m, c in commands.items():
        key = compact(c)
        if key not in cache:
            d = proposals(net, img, seq, heads_, cls, draft, c)
            if json.loads(compact(d["free"])) != free:
                raise ValueError("Changed raw vectors")
            final = d["late"]["drawing"]
            check_frozen(final, old["closed"]["drawing"])
            item = {"rules": c, "closed": d["late"], "solution": solve_once(final, c)}
            if m == "restore" and json.loads(compact(item)) != old:
                raise ValueError("Baseline replay")
            entries[m] = item
            cache[key] = m
        owners[m] = cache[key]
    return {"owners": owners, "entries": entries}


def evaluate(src, draw, ref, free, sites, commands):
    truth = reference(ref)
    req = expected(*truth)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    trace = src["grade_outlines"]["proof"]["free"]
    ops = trace["ops"]
    lookup = {link["stitch"]: link["gt"] for link in trace["correspondence"]}
    selected = {idx for idx, side, r in sites.values()}
    prev = src["protected_grade"]
    grades = {}
    for k, item in draw["entries"].items():
        d = item["closed"]["drawing"]
        z, raw, proof = score(
            {"rules": item["rules"], "drawing": d, "solution": item["solution"]},
            free,
            ref,
            target,
            truth,
            req,
            prev["scores"]["free"],
        )
        if k == "restore" and (z != prev["scores"][k] or raw != prev["raw"][k]):
            raise ValueError("Different baseline")
        evidence = []
        outside = []
        if z["valid"]:
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            q = restore(p, **item["solution"]["step"])
            outside = [
                j for j, o in enumerate(ops) if j not in selected and residual(q, o) > 3
            ]
        else:
            outside = sorted(set(range(len(ops))) - selected)
        for i, (j, side, value) in sites.items():
            kind, donor, v, length = req[pair(*lookup[i])]
            op = ops[j]
            if (
                kind != "gather"
                or abs(value - v) > 1e-8
                or tuple(lookup[i][side]) != donor
            ):
                raise ValueError("Reference transfer")
            ratio = item["rules"][i][2]
            agree = agreement(kind, v, length, ["gather", donor, None, ratio], donor)
            good = int(agree["three"])
            evidence.append(
                {
                    "address": i,
                    "amount": good,
                    "ideal": int(
                        z["valid"] and check(item["closed"]["goal"][i], op, side)
                    ),
                    "closed": int(z["valid"] and residual(p, op) <= 3),
                    "final": int(z["valid"] and residual(q, op) <= 3),
                    "error_um": round(1000 * abs(ratio - v) * length / v),
                }
            )
        grades[k] = {
            "seams": evidence,
            "score": z,
            "raw": raw,
            "proof": proof,
            "other_bad": outside,
        }
    for m, c in commands.items():
        if draw["entries"][draw["owners"][m]]["rules"] != c:
            raise ValueError("Different intervention")
    return {
        "complete": prev["scores"]["free"]["complete"],
        "owners": draw["owners"],
        "grades": grades,
    }


def tables(rows):
    results = []
    changes = []
    for tag in ("all", "complete", "incomplete"):
        group = [
            r for r in rows if tag == "all" or r["complete"] == int(tag == "complete")
        ]
        if not group:
            continue
        for m in ARMS:
            items = [r["grades"][r["owners"][m]] for r in group]
            pairs = list(
                zip(items, [r["grades"]["restore"] for r in group], strict=True)
            )
            seams = [s for item in items for s in item["seams"]]
            results.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    "sites": len(seams),
                    **{
                        k: sum(a[k] for a in seams)
                        for k in ("amount", "ideal", "closed", "final")
                    },
                    "error_um": round(sum(a["error_um"] for a in seams) / len(seams)),
                    "other_bad": sum(len(z["other_bad"]) for z in items),
                    **{
                        k: sum(z["score"][k] for z in items)
                        for k in (
                            "valid",
                            "complete",
                            "t2",
                            "t1_fail",
                            "verified",
                            "joint",
                            "full_rule",
                            "self_pass",
                            "matched",
                            "over",
                        )
                    },
                }
            )
            for field in (
                "amount",
                "final",
                "other",
                "complete",
                "t2",
                "t1_fail",
                "verified",
                "joint",
            ):

                def units(entry, key=field):
                    if key in ("amount", "final"):
                        return {s["address"] for s in entry["seams"] if s[key]}
                    if key == "other":
                        return set(entry["other_bad"])
                    return set(range(entry["score"][key]))

                cmp = [(units(a), units(b)) for a, b in pairs]
                if field == "other":
                    cmp = [(b, a) for a, b in cmp]
                changes.append(
                    {
                        "support": tag,
                        "method": m,
                        "metric": field,
                        "gain": sum(len(a - b) for a, b in cmp),
                        "loss": sum(len(b - a) for a, b in cmp),
                        "changed": sum(a != b for a, b in cmp),
                    }
                )
    return {"ramount_scores.csv": results, "ramount_pairs.csv": changes}


def select(root, files):
    ids = []
    complete = []
    for i in range(1, 501):
        row = checked(root / "protected_grade", files["protected_grade"], i)
        if row["effects"]["restore_declared"]["true_design"]:
            ids.append(i)
            if row["scores"]["free"]["complete"]:
                complete.append(i)
    if len(ids) != 35 or len(complete) != 6:
        raise ValueError("Wrong subgroup")
    return ids, list(dict.fromkeys([*ids[:2], complete[0]]))


def run(
    features,
    data,
    serial,
    plain,
    relations,
    receiver,
    base,
    root,
    paired,
    refs,
    grade,
    first,
    published,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scripts = dict(ORIGINS)
    if grade:
        scripts["restored_draw"] = "restored_amounts"
    files = {}
    meta = {}
    for k, program in scripts.items():
        meta[k], files[k] = inputs(root / k, "all", program)
    ids, pilot_ids = select(root, files)
    protected = meta["protected_grade"]
    out = root / ("restored_grade" if grade else "restored_draw")
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/restored-amounts.md")),
        "helpers": {**protected["helpers"], **signature(tuple(ORIGINS.values()))},
        "origins": {k: digest(root / k / "all/done.json") for k in scripts},
        "ids": ids,
        "pilot": pilot_ids,
    }
    if grade:
        if protected["paired"] != digest(paired / "paired.json") or protected[
            "refs"
        ] != digest(refs):
            raise ValueError("Changed scoring references")
        info.update(paired=protected["paired"], refs=protected["refs"])
        truth = cohort(paired, refs)
    else:
        net, x, cfg = backbone(features, data, serial, plain, "val")
        rec, s = receivers(receiver, cfg, plain, relations, False)
        models, t = load(base, cfg, plain, relations, receiver)
        if (
            s
            or t
            or cfg["paired"] != protected["paired"]
            or meta["draw"]["weights"][:4]
            != [digest(k / "done.json") for k in (plain, relations, receiver, base)]
        ):
            raise ValueError("Different fit")
        ctx = net, x, heads(relations, plain, cfg), rec["independent"], models
    if published:
        protocol, archive = inputs(out, "all", "restored_amounts")
        if protocol != info:
            raise ValueError("Protocol drift")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for j, i in enumerate(pilot_ids if first else ids, 1):
        f = f"case_{i:03d}.json"
        sig = {k: v[f] for k, v in files.items()}
        src = {k: checked(root / k, v, i) for k, v in files.items()}
        free, old, sites, commands = targets(src, sig)
        if grade:
            draw = src["restored_draw"]
            if draw["input"] != {k: sig[k] for k in ORIGINS}:
                raise ValueError("Different drawing")
            result = evaluate(src, draw, truth[i - 1], free, sites, commands)
        else:
            result = generate(ctx, src, i, free, old, commands)
        row = json.loads(compact({"source": stamp, "rank": i, "input": sig, **result}))
        if pilot and i in pilot_ids and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / f, row)
        saved[f] = digest(out / f)
        rows.append(row)
        if j % 5 == 0:
            print(j, flush=True)
    rep = tables(rows) if grade else {}
    if (
        grade
        and not first
        and any(
            r["sites"] != {"all": 40, "complete": 8, "incomplete": 32}[r["support"]]
            for r in rep["ramount_scores.csv"]
        )
    ):
        raise ValueError("Support drift")
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved.copy(), rep)
    for name, table in rep.items():
        f = out / part / name
        if f.read_bytes() != render(table) or (
            published and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Publication drift")
        print(name, digest(f))
        saved[part + "/" + name] = digest(f)
    if sealed(out, part) != saved:
        raise ValueError("Archive drift")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "base",
        "root",
        "paired",
        "refs",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--grade", action="store_true")
    mp = ap.add_mutually_exclusive_group()
    mp.add_argument("--first", action="store_true")
    mp.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
