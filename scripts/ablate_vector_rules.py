"""Swap gather roles and amounts before integration with the same free vector head."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from check_closed_targets import targets
from check_panel_vectors import bounds
from check_pool_addresses import score
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from grade_design_pool import perimeter
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_panel_vectors import construct, load, sizes, topology
from train_stitch_vertex import links

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = ("pred", "amount", "modal", "roles", "declared")


def policies(pred, truth):
    out = {m: [] for m in ARMS}
    for p, t in zip(pred, truth, strict=True):
        t = t if t and t[0] == "gather" else 0
        matched = bool(p and t and p[1] == t[1])
        mode = ["gather", t[1], 1.1] if t else 0
        for m, r in zip(
            ARMS, (p, t if matched else p, mode, p if matched else mode, t), strict=True
        ):
            out[m].append(r)
    return out


def integrate_policies(net, image, models, variants, t, entry, plans):
    raw = entry["drawing"]
    if raw["status"] != "ok":
        raise ValueError("Expected valid supplied actions")
    learned = proposals(
        net, image, t, variants, models, raw, entry["rules"]["independent"]
    )
    _, k, v = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]

    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    layout = topology(sizes(t), edge, int(mask.sum()))
    item = learned["free"]
    base = torch.tensor(item["start"])
    vectors = torch.tensor(item["vectors"])
    drafts = {}
    for m, codes in plans.items():
        goal = targets(torch.tensor(item["before"]), codes)
        xy = construct(vectors, base, edge, kind[a], controls, goal, layout)
        drafts[m] = redraw(
            raw["geometry"], t, kind.tolist(), v[0], mask, (xy / 120).asinh()
        )
    if drafts["pred"] != learned["late"]["drawing"]:
        raise ValueError("Changed prediction")
    return drafts


def report(rows):
    table = []
    fields = (
        "valid",
        "seams",
        "over",
        "all_pass",
        "feasible",
        "clean",
        "joint",
        "cut_fail",
        "blocked10",
    )
    for key in ("all", "other", "remaining"):
        g = [
            r
            for r in rows
            if key == "all" or (r["population"] == "other") == (key == "other")
        ]
        if not g:
            continue
        for m in ARMS:
            data = [r["scores"][m] for r in g]
            v = {
                "support": "unseen",
                "n": len(rows),
                "subset": key,
                "cases": len(g),
                "method": m,
            }
            v.update({k: sum(t[k] for t in data) for k in fields})
            for b in ("pred", "declared"):
                for k in ("feasible", "joint"):
                    d = [r["scores"][m][k] - r["scores"][b][k] for r in g]
                    v[b + "_" + k + "_gain"] = d.count(1)
                    v[b + "_" + k + "_loss"] = d.count(-1)
            table.append(v)
    return {"summary.csv": table}


@torch.no_grad()
def run(
    feature,
    data,
    serial,
    plain,
    relations,
    receiver,
    folder,
    paired,
    given,
    check,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(feature, data, serial, plain, "val")
    variants, small = load(folder, cfg, plain, relations, receiver)
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    cm, cf = inputs(check, "all", "check_panel_vectors")
    src = paired / "program.val.jsonl"
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or cm["fit"] != digest(folder / "done.json")
        or gm["program"] != digest(src)
        or cm["archives"][0] != digest(given / "all/done.json")
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mismatched experiments")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**cm["helpers"], **signature(("check_panel_vectors",))},
            "source": digest(check / "all/done.json"),
            "scope": "supplied structures and privileged substitutions",
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, row in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in cf:
            continue
        g = checked(given, gf, i)
        a = checked(check, cf, i)
        if row["split"] != "val" or a["input"] != gf[f.name]:
            raise ValueError("Split")
        anon, t, _, _, _, order, labels = supervision(json.loads(target_of(row)))
        truth = [labels[j] for j in order]
        goal = perimeter(parse_output(compact(anon), "geometry")[0])
        ops = expand(anon, truth)
        plans = policies(g["entry"]["rules"]["independent"], truth)
        drafts = integrate_policies(
            net, x[i - 1 : i], models, variants, t, g["entry"], plans
        )
        scores = {}
        for m, d in drafts.items():
            replay = {"pred": "late", "declared": "declared"}.get(m)
            if replay and d != a["drawings"][replay]:
                raise ValueError("Changed vector drawing")
            same = next((k for k in scores if plans[k] == plans[m]), None)
            if same:
                if d != drafts[same]:
                    raise ValueError("Changed plan")
                scores[m] = scores[same]
            elif m == "pred":
                scores[m] = a["scores"]["late"]
            else:
                scores[m] = {**score(d, anon, ops, plans[m], goal), **bounds(d, ops)}
            if replay and any(
                v != a["scores"][replay][k]
                for k, v in scores[m].items()
                if k != "joint"
            ):
                raise ValueError("Changed independent evaluation")
        result = {
            "rank": i,
            "source": stamp,
            "input": cf[f.name],
            "population": a["population"],
            "scores": scores,
        }
        record_json(f, {**result, "drawings": drafts, "plans": plans})
        files[f.name] = digest(f)
        rows.append(result)
        if first and len(rows) == 8:
            break
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "feature",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "folder",
        "paired",
        "given",
        "check",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
