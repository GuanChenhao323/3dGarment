"""Compare learned and modal readers on the same archived structural plans."""

import argparse
import json
from pathlib import Path

import torch
from audit_bundle_counts import DRAW, vocabulary
from audit_ordered_instructions import annotated, levels, rings
from audit_realized_graphs import named
from bundle_covers import FIT, graph
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_cover_votes import STRATA
from grade_within_roster import LOCK
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_cover_votes import materialize
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from select_within_roster import ARMS, MENU
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL
from train_typed_links import Slots, backbone

from sewable.gen.stitch_program import compact

GRADE = "b4217d91d261b5c5a5c1bca7e5aa48d8c0de2f0b930ae7025961c10899b576fb"
SPEC = Path("docs/cover-instructions.md")
BANKS = ("original", *ARMS, "representatives", "all")
READERS = ("operations", "mode")


def assess(v, tgt, truth):
    c = tally(v, tgt, None)
    score = {k: c[k] for k in ("incidence", "oriented", "exact")}
    for name in READERS:
        if c["oriented"]:
            detail = levels(annotated(named(v), ops=v[name]), truth)
            if not detail["sewn"] or (detail["exact"] > 0) != bool(c["exact"]):
                raise ValueError("Different order checks")
        else:
            detail = dict.fromkeys(("sewn", "fixed_sewn", "exact", "identity"), 0)
        for k in ("sewn", "fixed_sewn", "exact", "identity"):
            score[name + "_" + k] = int(detail[k] == 4)
        for level in (2, 3):
            score[name + str(level)] = int(detail["sewn"] >= level)
    return score


def summarize(indices, details):
    flags = {
        k: int(any(details.get(i, {}).get(k) for i in indices))
        for k in next(iter(details.values()))
    }
    flags["both_design"] = flags["operations_sewn"] * flags["mode_sewn"]
    flags["both_plan"] = int(
        any(
            details[i]["operations_sewn"] and details[i]["mode_sewn"]
            for i in indices
            if i in details
        )
    )
    return {"plans": len(indices), **flags}


def check(row, sel, old, ref, dec, bank, z):
    tgt = structure(json.loads(ref["geometry_text"]))
    ann = annotated(tgt, truth=expected(*reference(ref)))
    truth = (rings(ann, False), rings(ann, True))
    base = tuple(row["plans"]["original"]["picks"])
    choices = {k: tuple(p["picks"]) for k, p in sel["plans"].items()}
    q = row["search"]["open"]
    reps = {}
    ids = {}
    detail = {}
    for i, e in enumerate(q["menu"]):
        p = list(base)
        for g, t in e["moves"]:
            p[g] = t
        p = tuple(p)
        key = graph(dec, p)
        priority = (e["cost"], p != base, p, i)
        if key not in reps or priority < reps[key]:
            reps[key] = priority
        ids[p] = i
        possible = len(tgt[0]) == len(row["plans"]["original"]["slots"]) and sum(
            n for _, n in key
        ) == len(tgt[1])
        if possible or p in choices.values():
            v = materialize(dec, p, bank, z)
            detail[i] = assess(v, tgt, truth)
            for k, selected in choices.items():
                if selected != p:
                    continue
                a = old["scores"][k]
                if (
                    compact(v) != compact(sel["plans"][k])
                    or any(
                        detail[i][f] != a[f] for f in ("incidence", "oriented", "exact")
                    )
                    or detail[i]["operations_sewn"] != a["full"]
                    or detail[i]["operations2"] != a["kind"]
                    or detail[i]["operations3"] != a["donor"]
                    or detail[i]["operations_identity"] > a["named"]
                ):
                    raise ValueError("Selected plan or grade drift")
    best = sorted(r[-1] for r in reps.values())
    chosen = {k: ids[p] for k, p in choices.items()}
    if (
        len(ids) != q["n"]
        or len(reps) != q["graphs"]
        or choices["original"] != base
        or not set(chosen.values()) <= set(best)
    ):
        raise ValueError("Wrong menu")
    groups = {k: [i] for k, i in chosen.items()}
    groups.update(representatives=best, all=sorted(ids.values()))
    values = {k: summarize(indices, detail) for k, indices in groups.items()}
    return {
        "choices": chosen,
        "representatives": best,
        "scored": {str(i): s for i, s in detail.items()},
        "values": values,
    }


def tables(rows):
    result = []
    for label, n in STRATA.items():
        group = [r for r in rows if label == "all" or r[label]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Wrong population")
        if not group:
            continue
        for bank in BANKS:
            data = [r["values"][bank] for r in group]
            result.append(
                {
                    "support": label,
                    "bank": bank,
                    "n": len(group),
                    **{k: sum(d[k] for d in data) for k in data[0]},
                }
            )
    return {"cover_instructions.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = root / "panel_rebalance_draw"
    meta, files = inputs(src, "all", "plan_panel_rebalance")
    model_path = root / "panel_rebalance_fit/all"
    fit = read(model_path / "done.json")
    f = model_path / "typed.pt"
    spec = root / "typed_fit/all/done.json"
    if not (
        len(x) == 500
        and digest(spec) == ORIGINAL
        and digest(src / "all/done.json") == DRAW
        and digest(model_path / "done.json") == meta["fit"] == FIT
        and cfg["paired"] == meta["paired"]
        and fit["fits"]["typed"]["hash"] == digest(f)
    ):
        raise ValueError("Changed upstream")
    m = read(spec)
    dec = Decoder(*vocabulary(m))
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    model.eval()
    raw = torch.cat([model.net(x[:112]), model.net(x[112:])])
    bank_data = m["bank"]
    menus = root / "cover_votes"
    src = root / "within_roster"
    grade = root / "within_grade"
    m, idx = inputs(menus, "all", "plan_cover_votes")
    s, df = inputs(src, "all", "select_within_roster")
    g, gf = inputs(grade, "all", "grade_within_roster")
    if not (
        digest(menus / "all/done.json") == s["menu"] == MENU
        and digest(src / "all/done.json") == g["sources"][0] == LOCK
        and digest(grade / "all/done.json") == GRADE
        and g["refs"] == digest(refs)
        and m["paired"]
        == s["paired"]
        == cfg["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Different archive")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [MENU, LOCK, GRADE],
        "spec": digest(SPEC),
        "helpers": {
            **g["helpers"],
            **signature(
                (
                    "audit_ordered_instructions",
                    "grade_within_roster",
                    "plan_cover_votes",
                )
            ),
        },
    }
    ref = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(menus, idx, i)
        sel = checked(src, df, i)
        old = checked(grade, gf, i)
        if (
            row["input"] != files[name]
            or sel["input"] != idx[name]
            or old["input"][0] != df[name]
        ):
            raise ValueError("Mismatched rows")
        result = check(row, sel, old, ref[i - 1], dec, bank_data, raw[i - 1].numpy())
        rows.append(
            {
                "rank": i,
                "input": [idx[name], df[name], gf[name]],
                **{k: old[k] for k in STRATA if k != "all"},
                **result,
            }
        )
        if i % 50 == 0:
            print(i, flush=True)
    out = root / "cover_instructions"
    t = tables(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, idx = inputs(out, part, Path(__file__).stem)
    if stamp != meta or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed grade")
    for k, summary in t.items():
        p = out / part / k
        if (
            render(summary) != p.read_bytes()
            or published
            and p.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
