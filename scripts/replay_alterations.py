"""Replay prior decisions, then probe extra geometry freedom and empirical approval policies."""

import argparse
import json
from pathlib import Path

from action_lookup import addresses
from audit_alterations import ARMS, SOURCES, counts, passes, prepare
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from grade_stitch_vertex import as_trace
from predict_stitch_program import digest, record_json
from relax_alteration import policies, relax, training, votes
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import materialize
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

MODES = (*ARMS, "agreement", "support_program", "support_geometry")


def replay(p, rules, slots, key, tables, previous):
    exact, local = tables
    for record in previous:
        row = {**record, "path": "initial"}
        i, side = row["stitch"], row["side"]
        a, b = map(tuple, rules["original"][i][1:3])
        target = (a, b)[side]
        if tuple(row["ref"]) != target:
            raise ValueError("Altered target")
        if row["status"] == "same_panel":
            yield row, None
            continue
        q = None
        if row["status"] != "ok":
            q, info = relax(p, target, row["delta"])
            if q is None:
                yield row, None
                continue
            dist = {k: float(residual(q, ops[i])) for k, ops in rules.items()}
            row.update(
                info,
                path="additional",
                status="ok",
                residuals=dist,
                accept={**{k: int(v <= 3) for k, v in dist.items()}, "always": 1},
            )
        pos, reverse, ctx = slots[i]
        seq = exact.get((key, pos), local.get(ctx, []))
        row["context"] = "exact" if (key, pos) in exact else "local"
        la, lb = [
            p.edge(x).length() - (row["delta"] if x == target else 0) for x in (a, b)
        ]
        if reverse:
            la, lb = lb, la
        row["votes"] = votes(seq, la, lb)
        row["accept"] = {**row["accept"], **policies(row["accept"], row["votes"])}
        yield row, q


def evaluate(ref, seq, pred, tables, old):
    entries, traces = materialize(*seq[:7])
    raw, p, rules = prepare(entries["separate"], *seq[7:])
    key, stitches, slots = addresses(selected(pred["plain"]))
    if stitches != entries["separate"]["drawing"]["geometry"]["stitches"]:
        raise ValueError("Different stream")
    tr = as_trace(traces["separate"])
    _, _, g = mapping_of(raw, ref, tr)
    truth = {pair(*x[1:3]): x for x in tr["oracle"]}
    rows = []
    for row, q in replay(p, rules, slots, key, tables, old):
        if q is not None:
            i = row["stitch"]
            op = truth[pair(*rules["original"][i][1:3])]
            gap = float(residual(q, op))
            row["accept"]["reference"] = int(gap <= 3)
            row["t2"] = passes(q, g)
            row["feasible"] = int(gap <= 3 and row["t2"])
            row["gap"] = gap
        rows.append(row)
    return rows


def report(rows):
    table = []
    for tag in (
        "all",
        "initial",
        "additional",
        "seam_equal",
        "donor",
        "receiver",
        "gather",
        "exact",
        "local",
    ):
        part = [
            [r for r in row if tag in ("all", r["group"], r["path"], r.get("context"))]
            for row in rows
        ]
        for arm in MODES:
            seq = [counts(z, arm) for z in part]
            table.append(
                {
                    "support": tag,
                    "arm": arm,
                    "designs": len(seq),
                    **{k: sum(d[k] for d in seq) for k in seq[0]},
                }
            )
    return {"relaxed.csv": table}


def run(paired, refs, roots, base, data, pred, out, first):
    meta, bh = inputs(base, "all", "audit_alterations")
    _, ph = inputs(pred, "all", "predict_completed_pairs")
    cfg, locks = zip(
        *(inputs(d, "all", s) for d, s in zip(roots, SOURCES, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["refs"] != digest(refs)
        or cfg[7]["training"] != digest(data / "protocol.json")
        or cfg[7]["paired"] != digest(paired / "paired.json")
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
    ):
        raise ValueError("Different cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "relax_alteration",
                        "audit_alterations",
                        "draw_live_address",
                        "action_lookup",
                    )
                ),
            },
            "source": digest(base / "all/done.json"),
            "training": cfg[7]["training"],
            "pred": digest(pred / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tables = training(data)
    pilot = {} if first else inputs(out, "first", "replay_alterations")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = f"case_{i:03d}.json"
        if f not in bh:
            continue
        old = checked(base, bh, i)
        hh = [h[f] for h in locks]
        if hh != old["input"]:
            raise ValueError("Changed sources")
        dest = out / f
        if not first and len(rows) < 8:
            item = checked(out, pilot, i)
        else:
            seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
            x = checked(pred, ph, i)
            if seq[7]["input"][0] != ph[f]:
                raise ValueError("Unpaired prediction")
            item = {
                "rank": i,
                "source": stamp,
                "input": bh[f],
                "requests": evaluate(ref, seq, x, tables, old["requests"]),
            }
            record_json(dest, json.loads(compact(item)))
        if item["input"] != bh[f]:
            raise ValueError("Original decisions changed")
        files[f] = digest(dest)
        rows.append(item["requests"])
        print("designs", len(rows), flush=True)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing designs")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    for k in ("base", "data", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
