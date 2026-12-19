"""Rematch blind conditional restoration and trace failures in the earlier diagnostic."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from conditional_restoration import ARMS, commands_for
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_protected_gathers import SOURCES as OLD
from grade_protected_gathers import grade, pinned, verify_source
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from verify_relative_outlines import tables as three_arm_tables

from sewable.gen.stitch_program import compact

SOURCES = {
    **OLD,
    "protected_grade": "grade_protected_gathers",
    "count_draw": "gather_cardinality",
    "conditional_restore_draw": "conditional_restoration",
}
BASE = ("free", "restore", "protect")
CONTRASTS = (("rmode", "restore"), ("pmode", "protect"))


def audit(diag, scores):
    old = {k: diag["grades"][j] for k, j in diag["owners"].items()}
    if (
        old["restore"]["score"] != scores["restore"]
        or diag["complete"] != scores["free"]["complete"]
    ):
        raise ValueError("Changed diagnostic baseline")
    exact = old["exact"]
    z = exact["score"]
    reason = (
        "verified"
        if z["verified"]
        else "invalid"
        if not z["valid"]
        else "incomplete"
        if not z["complete"]
        else "length"
        if z["over"]
        else "cut"
        if z["t1_fail"]
        else "other"
    )
    a = {
        "n": 1,
        **{
            s: int(reason == s)
            for s in ("verified", "invalid", "incomplete", "length", "cut", "other")
        },
        "other_errors": len(exact["other_bad"]),
        "affected": int(bool(exact["other_bad"])),
        "also_cut": int(z["t1_fail"]),
        "also_over": int(z["over"] > 0),
    }
    for flag in ("verified", "joint"):
        x = old["mode"]["score"][flag]
        a["mode_" + flag] = x
        for name, y in (
            ("exact", z[flag]),
            ("blind", scores["rmode"][flag]),
            ("protected", scores["pmode"][flag]),
        ):
            a[name + "_" + flag + "_both"] = int(x and y)
            a[name + "_" + flag + "_gain"] = int(y and not x)
            a[name + "_" + flag + "_loss"] = int(x and not y)
    return a


def evaluate(src, sig, ref, diag, stored=None):
    new = src["conditional_restore_draw"]
    prior = src["protected_grade"]
    if (
        new["input"]
        != [sig[k] for k in ("material_draw", "protected_draw", "count_draw")]
        or prior["input"] != {k: sig[k] for k in OLD}
        or src["count_draw"]["input"]["material_draw"] != sig["material_draw"]
    ):
        raise ValueError("Archive mismatch")
    verify_source(src, sig)
    free, commands, sites, entries, owners = commands_for(
        src["material_draw"], src["draw"], src["protected_draw"], src["count_draw"]
    )
    if (
        sites != new["sites"]
        or set(new["owners"]) != set(ARMS)
        or set(new["entries"]) - set(ARMS)
    ):
        raise ValueError("Changed interventions")
    entries.update(new["entries"])
    owners.update(new["owners"])
    if len({compact(x["rules"]) for x in entries.values()}) != len(entries):
        raise ValueError("Duplicate command")
    for k in ARMS:
        e = entries[owners[k]]
        if e["rules"] != commands[k] or e["closed"]["vectors"] != free["vectors"]:
            raise ValueError("Proposal changed")
    fresh = (
        grade({**src, "protected_draw": new}, free, ref)
        if stored is None
        else stored["fresh"]
    )
    if set(fresh) != set(new["entries"]):
        raise ValueError("Missing grade")
    old = src["material_grade"]
    existing = {**old["scores"], **prior["scores"]}
    scores = {k: existing[k] for k in BASE}
    for k in ARMS:
        j = owners[k]
        scores[k] = fresh[j]["score"] if j in fresh else existing[j]
    trace = src["grade_outlines"]["proof"]["free"]
    ops = trace["ops"]
    lookup = {link["stitch"]: link["gt"] for link in trace["correspondence"]}
    matched = {
        idx: tag["index"]
        for idx, tag in enumerate(src["material_stages"]["labels"])
        if tag["index"] in sites
    }
    selected = {idx: i for idx, i in matched.items() if ops[idx][0] == "gather"}
    if (
        bool(selected) != (diag is not None)
        or len(selected) != prior["effects"]["restore_declared"]["true_sites"]
    ):
        raise ValueError("Wrong diagnostic support")
    req = expected(*reference(ref)) if selected else {}

    def hits(rules):
        passed = set()
        for idx, i in selected.items():
            kind, donor, v, length = req[pair(*lookup[i])]
            if (
                kind != "gather"
                or tuple(lookup[i][rules[i][1]]) != donor
                or abs(ops[idx][3] - v) > 1e-8
            ):
                raise ValueError("Direction drift")
            if agreement(kind, v, length, ["gather", donor, None, rules[i][2]], donor)[
                "three"
            ]:
                passed.add(idx)
        return passed

    cache = {}

    def measure(j):
        if j not in cache:
            cache[j] = pinned(entries[j], ops)
        return cache[j]

    effects = {}
    for k, c in CONTRASTS:
        a, b = owners[c], owners[k]
        before, after = entries[a]["rules"], entries[b]["rules"]
        edits = {
            i for i, (u, v) in enumerate(zip(before, after, strict=True)) if u != v
        }
        if edits - set(sites) or (not edits and scores[k] != scores[c]):
            raise ValueError("Change outside intervention")
        left, right = (measure(a), measure(b)) if sites else (set(), set())
        lo, hi = hits(before), hits(after)
        focus = set(selected)
        x = {
            "touched": int(bool(edits)),
            "restored": len(sites),
            "changed": len(edits),
            "matched": len(matched),
            "true_design": int(bool(selected)),
            "true_sites": len(selected),
            "true_changed": len(edits & set(selected.values())),
            "amount_before": len(lo),
            "amount_after": len(hi),
            "amount_gain": len(hi - lo),
            "amount_loss": len(lo - hi),
            "true_before": len(left & focus),
            "true_after": len(right & focus),
            "true_gain": len((right - left) & focus),
            "true_loss": len((left - right) & focus),
            "other_gain": len((right - left) - focus),
            "other_loss": len((left - right) - focus),
            "outside_gain": len((right - left) - set(matched)),
            "outside_loss": len((left - right) - set(matched)),
        }
        for flag in ("verified", "joint", "complete", "t2", "t1_fail"):
            x[flag + "_gain"] = int(scores[k][flag] > scores[c][flag])
            x[flag + "_loss"] = int(scores[k][flag] < scores[c][flag])
        effects[k + "_" + c] = x
    return {
        "scores": scores,
        "fresh": fresh,
        "effects": effects,
        "audit": audit(diag, scores) if diag else None,
        "tags": old["tags"],
        "target": old["target"],
    }


def tables(rows, first):
    out = {}
    for control in BASE:
        names = {"free": control, "individual": "rmode", "relative": "pmode"}
        mapped = [
            {
                "tags": r["tags"],
                "target": r["target"],
                "scores": {u: r["scores"][v] for u, v in names.items()},
            }
            for r in rows
        ]
        for file, items in three_arm_tables(mapped, first).items():
            for item in items:
                for key in ("method", "control"):
                    if key in item:
                        item[key] = names[item[key]]
                if control == "free" or control in (
                    item["method"],
                    item.get("control"),
                ):
                    out.setdefault("condrestore_" + file, []).append(item)
    summary = []
    for k, c in CONTRASTS:
        key = k + "_" + c
        for tag in ("all", "complete", "incomplete", "exposed", "unseen"):
            group = [
                r["effects"][key]
                for r in rows
                if tag == "all"
                or (
                    tag in ("complete", "incomplete")
                    and r["scores"]["free"]["complete"] == int(tag == "complete")
                )
                or (tag == "exposed" and r["effects"][key]["true_design"])
                or (tag == "unseen" and tag in r["tags"])
            ]
            total = {f: sum(x[f] for x in group) for f in rows[0]["effects"][key]}
            summary.append(
                dict(method=k, control=c, support=tag, n=len(group), **total)
            )
    out["condrestore_switches.csv"] = summary
    groups = []
    for tag in ("all", "complete", "incomplete"):
        a = [
            r["audit"]
            for r in rows
            if r["audit"]
            and (
                tag == "all"
                or r["scores"]["free"]["complete"] == int(tag == "complete")
            )
        ]
        if a:
            groups.append({"support": tag, **{k: sum(z[k] for z in a) for k in a[0]}})
    if groups:
        out["condrestore_audit.csv"] = groups
    return out


def run(root, paired, refs, first, published, recompute):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    h = digest(paired / "paired.json")
    grade_meta = meta["material_grade"]
    new = meta["conditional_restore_draw"]
    diag, df = inputs(root / "restored_grade", "all", "restored_amounts")
    origin = {k: digest(root / k / "all/done.json") for k in SOURCES}
    origin["restored_grade"] = digest(root / "restored_grade/all/done.json")
    if not (
        grade_meta["paired"] == h == new["paired"]
        and grade_meta["refs"] == digest(refs)
        and new["plan"] == digest(Path("docs/conditional-restoration.md"))
        and grade_meta["origin"]["material_draw"] == origin["material_draw"]
        and all(origin[k] == v for k, v in new["origins"].items())
        and diag["origins"]["protected_grade"] == origin["protected_grade"]
        and diag["refs"] == grade_meta["refs"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": grade_meta["refs"],
        "plan": new["plan"],
        "origin": origin,
        "modules": grade_meta["modules"],
        "helpers": {
            **grade_meta["helpers"],
            **new["helpers"],
            **signature(tuple(SOURCES.values())),
        },
    }
    out = root / "conditional_restore_grade"
    if published or recompute:
        old, archive = inputs(out, "all", "grade_conditional_restoration")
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
        sig = {k: ff[name] for k, ff in files.items()}
        src = {k: checked(root / k, ff, i) for k, ff in files.items()}
        stored = checked(out, archive, i) if published else None
        selected = checked(root / "restored_grade", df, i) if i in diag["ids"] else None
        if selected:
            sig["restored_grade"] = df[name]
        result = evaluate(src, sig, truth[i - 1], selected, stored)
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published or recompute:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append({k: v for k, v in row.items() if k not in ("fresh", "raw")})
        if i % 50 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = tables(rows, first)
    if not published and not recompute:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published or recompute)
            and f.read_bytes() != Path("reports", name).read_bytes()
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
    for k in ("first", "published", "recompute"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
