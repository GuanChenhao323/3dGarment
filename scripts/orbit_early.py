"""Move the transferred request upstream without changing the predicted edge vectors."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen, solve_once
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from free_boundary_lengths import restore
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from orbit_radius import witness
from plan_conditional_links import private
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from train_orbit_margin import reload_heads
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "plans": "plan_conditional_links",
    "orbit_draw": "draw_orbit_margin",
    "orbit_grade": "grade_orbit_margin",
    "orbit_replay": "orbit_replay",
    "orbit_radius": "orbit_radius",
}


def early_goal(size, codes):
    from train_closed_lengths import project

    if len(codes) != len(size) or not torch.isfinite(size).all() or (size < 0).any():
        raise ValueError("Invalid original lengths")
    ratio = torch.ones_like(size)
    preserve = torch.zeros(len(codes), dtype=torch.bool)
    for j, c in enumerate(codes):
        if not c:
            continue
        kind, side, v = c
        if kind == "gather":
            ratio[j, side] = v
        elif kind == "ease":
            a, b = size[j, side], size[j, 1 - side]
            if a > (1 + v) * b:
                ratio[j, side] = 1 + v
            elif a >= b:
                preserve[j] = True
        else:
            raise ValueError("Unknown operation")
    return torch.where(preserve[:, None], size, project(size, ratio))


def accepting_ease(head, codes):
    from train_panel_vectors import construct, measure

    def forward(x, idx, k, c, ratio, linked, top):
        if not linked:
            return head(x, idx, k, c, ratio, False, top)
        _, base, _, d, _, size = head(x, idx, k, c, ratio, False, top)
        goal = early_goal(size, codes)
        xy = construct(d, base, idx, k, c, goal, top)
        return xy, base, goal, d, measure(xy, idx, k, c), size

    return forward


def outcome(z, links_same, pinned, radius):
    return {
        "verified": z["verified"],
        "joint": z["joint"],
        "cut": z["t1_fail"],
        "t2": z["t2"],
        "rejected": 1 - z["valid"],
        "complete": z["complete"],
        "feasible": radius["within"],
        "same": int(links_same),
        "pinned": int(pinned),
        "retained": int(links_same and pinned and z["verified"]),
    }


def experiment(data, img, net, cls, recv, models, ref):
    draw = data["orbit_draw"]
    i = draw["rank"]
    old = draw["outputs"]["adaptive"]
    late = data["orbit_replay"]["methods"]["all"]
    rules = late["rules"]
    actions = data["plans"]["plans"]["joint"]["actions"]
    draft = render_choice(net, img, cls, recv["independent"], actions, i, 1.1)[
        "drawing"
    ]

    def make(codes, extended=False):
        modified = models
        if extended:
            expand(old["closed"]["drawing"]["geometry"], codes)
            modified = {**models, "free": accepting_ease(models["free"], codes)}
        # The shared proposal builder validates the old decoder vocabulary.
        # Its linked auxiliary head is discarded. The late head above receives
        # the complete interval-valued requests directly.
        fields = proposals(net, img, actions, modified, cls, draft, draw["rules"])
        return json.loads(compact({"closed": fields["late"], "free": fields["free"]}))

    pred = make(draw["rules"])
    if make(draw["rules"], True) != pred:
        raise ValueError("Original closure changed")
    early = make(rules, True)
    if (
        pred["closed"] != old["closed"]
        or pred["free"] != old["free"]
        or early["free"] != old["free"]
        or any(
            early["closed"][k] != old["closed"][k]
            for k in ("start", "before", "vectors")
        )
    ):
        raise ValueError("Changed underlying drawing")
    before = old["closed"]["drawing"]
    d = early["closed"]["drawing"]
    check_frozen(d, before)
    prior = data["orbit_radius"]
    old_result = outcome(
        late["score"], True, not late["score"]["over"], prior["bounds"]["declared"]
    )
    result = {"blocked": prior["remaining"], "late": old_result, "generated": early}
    if d["status"] != "ok":
        result.update(early=dict.fromkeys(old_result, 0), move_um=None)
        result["early"]["rejected"] = 1
        return result
    ops = expand(d["geometry"], rules)
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    base = parse_output(compact(before["geometry"]), "geometry")[0]
    w = witness(p, ops)
    step = json.loads(compact(solve_once(d, rules)))
    item = {"drawing": d, "solution": step, "rules": rules}
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    top = data["orbit_grade"]["scores"]["adaptive"]
    z, raw, proof = score(
        item, early["free"], ref, target, truth, expected(*truth), top
    )
    same = (
        json.loads(compact(proof["initial"]["correspondence"]))
        == late["proof"]["initial"]["correspondence"]
    )
    pinned = False
    if z["valid"]:
        q = restore(p, **step["step"])
        pinned = all(residual(q, op) <= 3 for op in ops)
        if (
            pinned != bool(z["self_pass"])
            or displacement(p, q) > 10.00001
            or (pinned and not w["within"])
        ):
            raise ValueError("Fixed address replay")
    result.update(
        early=outcome(z, same, pinned, w),
        score=z,
        raw=raw,
        proof=proof,
        solution=step,
        witness=w,
        move_um=round(1000 * displacement(base, p)),
    )
    return json.loads(compact(result))


def tables(rows):
    result = []
    for tag in ("blocked", "others", "all"):
        part = [
            r for r in rows if tag == "all" or r["blocked"] == int(tag == "blocked")
        ]
        if not part:
            continue
        for method in ("late", "early"):
            result.append(
                {
                    "support": tag,
                    "method": method,
                    "n": len(part),
                    **{k: sum(r[method][k] for r in part) for k in part[0][method]},
                    "gain": sum(
                        r[method]["retained"] > r["late"]["retained"] for r in part
                    ),
                    "loss": sum(
                        r[method]["retained"] < r["late"]["retained"] for r in part
                    ),
                    "peak_um": max(
                        (r["move_um"] for r in part if r["move_um"] is not None),
                        default=-1,
                    )
                    if method == "early"
                    else 0,
                }
            )
    return {"oearly_scores.csv": result}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    receiver,
    vectors,
    root,
    paired,
    refs,
    first,
    published,
):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(receiver / "full", cfg, plain, relations, False)
    cls = heads(relations, plain, cfg)
    models, small = load(vectors / "full", cfg, plain, relations, receiver / "full")
    models = {
        **models,
        "free": reload_heads(root, "full", cfg, vectors / "full")["adaptive"],
    }
    meta, files = {}, {}
    for k, s in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", s)
    selected = meta["orbit_replay"]["chosen"]
    if (
        small
        or short
        or len(selected) != 14
        or meta["orbit_grade"]["refs"] != digest(refs)
        or meta["orbit_grade"]["paired"] != digest(paired / "paired.json")
        or meta["orbit_draw"]["paired"] != cfg["paired"]
        or cfg["paired"] != meta["orbit_grade"]["paired"]
        or meta["orbit_draw"]["fit"] != digest(root / "orbit_fit/full/done.json")
    ):
        raise ValueError("Unpaired")
    truth = cohort(paired, refs)
    out = root / "orbit_early_interval"
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/orbit-early.md")),
        "helpers": signature(
            (
                *SOURCES.values(),
                "draw_panel_vectors",
                "grade_curve_assignment",
                "train_orbit_margin",
                "draw_curve_assignment",
            )
        ),
        "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
    }
    if published:
        config, archive = inputs(out, "all", "orbit_early")
        if config != plan:
            raise ValueError("Protocol drift")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in selected[:2] if first else selected:
        f = f"case_{i:03d}.json"
        sig = {k: v[f] for k, v in files.items()}
        rec = {k: checked(root / k, v, i) for k, v in files.items()}
        if (
            rec["orbit_draw"]["input"][1] != sig["plans"]
            or rec["orbit_replay"]["input"] != [sig["orbit_grade"], sig["orbit_draw"]]
            or rec["orbit_radius"]["input"] != sig["orbit_replay"]
        ):
            raise ValueError("Different upstream case")
        row = {
            "rank": i,
            "source": stamp,
            "input": sig,
            **experiment(rec, x[i - 1 : i], net, cls, recv, models, truth[i - 1]),
        }
        if pilot and i in selected[:2] and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay changed")
        else:
            record_json(out / f, row)
        rows.append(row)
        saved[f] = digest(out / f)
    part = "first" if first else "all"
    report = tables(rows)
    if not published:
        finish(out, part, saved.copy(), report)
    for name, records in report.items():
        path = out / part / name
        if path.read_bytes() != render(records) or (
            published and Path("reports", name).read_bytes() != path.read_bytes()
        ):
            raise ValueError("Different table")
        saved[part + "/" + name] = digest(path)
        print(name, digest(path))
    if sealed(out, part) != saved:
        raise ValueError("Missing records")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "vectors",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
