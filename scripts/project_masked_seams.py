"""Generate anonymous seam operations and solve before any independent evaluation."""

import argparse
import json
from pathlib import Path

import torch
from audit_request_transfer import solution
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import load_fit
from grade_contour_amounts import LOCK
from grade_symmetric_execution import PRED
from paired_program_peers import DEVELOPMENT, DRAW, archive, solve
from predict_stitch_program import digest, read
from project_continued_roles import candidate
from project_contour_amounts import FIT as AMOUNTS
from project_contour_amounts import choose
from project_geometry_amounts import tighten
from project_stitch_addresses import ARMS, answers
from score_stitch_program import parse_output
from seam_fragments import signature
from train_masked_seams import (
    MODELS,
    SPEC,
    Reader,
    decisions,
    feature_bank,
    features,
    hide,
    protocol,
)
from verify_continued_roles import CONT

from sewable.gen.stitch_program import compact, expand

FIT = "40e4269542896fb4b8139c045b61d30e607b722bf1ae26483860976ad06b5f15"


def load(root, data):
    base = root / "masked_seam_fit"
    path = base / "all"
    meta = read(path / "done.json")
    if not (
        digest(path / "done.json") == FIT
        and meta["source"] == digest(base / "protocol.json")
        and protocol(data) == read(base / "protocol.json")
        and digest(root / "fit/all/done.json") == AMOUNTS
    ):
        raise ValueError("Changed model")
    models = {}
    for k in MODELS:
        f = path / (k + ".pt")
        if digest(f) != meta["models"][k]["digest"]:
            raise ValueError("Changed weights")
        m = Reader()
        m.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        models[k] = m.eval()
    return models


def attach(g, roles, p, bank):
    codes = [
        0
        if not c
        else ["ease" if c < 3 else "gather", (c - 1) % 2, 0.05 if c < 3 else 1.1]
        for c in roles
    ]
    # The initial scalars only make legal opcodes. Every directed value is overwritten.
    ops = sorted(expand(g, codes), key=lambda v: pair(*v[1:3]))
    choices, backoff = choose(p, g, ops, bank)
    result = choices["contour"]
    if [x[:3] for x in ops] != [x[:3] for x in result] or sum(backoff) != sum(
        c != 0 for c in roles
    ):
        raise ValueError("Changed role or missing scalar")
    return result


def apply(text, arm, models, bank, lookup, model):
    obj = json.loads(text)
    obj.pop("relations", None)
    p = parse_output(compact(obj), "geometry")[0]
    bank_data = feature_bank(obj)
    x, mask = map(torch.from_numpy, features(bank_data))
    keys = [pair(*v[1:3]) for v in lookup]
    if keys != sorted(pair(s.a, s.b) for s in p.stitches) or any(
        abs(p.edge(a).length() - v) > 1e-5 for a, v in bank_data[1].items()
    ):
        raise ValueError("Different coordinates")
    owners = {}
    solutions = {}
    requests = {}
    known = {compact(model): "model", compact(lookup): "lookup"}
    for k, m in models.items():
        y = decisions(m(hide(x, mask, k))).tolist() if len(x) else []
        ops = attach(obj, y, p, bank)
        if [pair(*v[1:3]) for v in ops] != keys:
            raise ValueError("Different address")
        code = compact(ops)
        if code not in known:
            before = solve(p, ops)
            update, note = tighten(p, before)
            solutions[k] = {"before": before, "update": update, "note": note}
            known[code] = k
        owners[k] = known[code]
        requests[k] = ops
    return {
        "rejected": False,
        "solutions": solutions,
        "owners": owners,
        "requests": requests,
        "source_arm": arm,
    }


@torch.no_grad()
def run(val, draw, root, first, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, texts, seal = answers(val.parent / "paired", val, False)
    sources = [
        (draw, "project_stitch_addresses", DRAW),
        (root / "plans", "project_contour_amounts", LOCK),
        (root / "geometry_control", "project_geometry_amounts", PRED),
        (root / "continued_roles", "project_continued_roles", CONT),
    ]
    if seal != DEVELOPMENT or any(
        digest(p / "all/done.json") != h for p, k, h in sources
    ):
        raise ValueError("Different inputs")
    index = [inputs(p, "all", k) for p, k, _ in sources]
    models = load(root, val.parent / "paired")
    bank = load_fit(root)
    stamp = {
        "fit": FIT,
        "bank": AMOUNTS,
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": [h for _, _, h in sources],
        "helpers": signature(
            (
                "train_masked_seams",
                "project_contour_amounts",
                "fit_contour_amounts",
                "audit_request_transfer",
                "project_continued_roles",
                "project_geometry_amounts",
                "project_stitch_addresses",
                "solve_local_seam_graph",
                "paired_program_peers",
                "score_stitch_program",
            )
        ),
        "engine": [
            digest(Path("sewable") / path)
            for path in ("core/geometry.py", "core/pattern.py", "solver/solve.py")
        ],
    }

    def one(i, name):
        d, j, g, c = [
            checked(p, idx, i)
            for (p, k, h), (_, idx) in zip(sources, index, strict=True)
        ]
        files = [idx[name] for _, idx in index]
        if not (
            d["design"] == cases[i - 1]["design_id"]
            and j["input"] == g["input"] == files[0]
            and c["input"][:2] == [files[0], files[2]]
        ):
            raise ValueError("Changed designs")
        record = {"input": files}
        for arm in ARMS:
            item = d["drawings"][arm]
            if "invalid" in item:
                record[arm] = {"rejected": True}
                continue
            if arm == "program":
                lookup, model = [
                    solution(item, j, k + "_contour") for k in ("procedure", "emitted")
                ]
            else:
                lookup = candidate(item, g)
                model = lookup if c["status"] == "same" else c["update"] or c["before"]
            record[arm] = apply(
                texts[arm][i - 1],
                arm,
                models,
                bank,
                lookup["operations"],
                model["operations"],
            )
        return record

    out = root / "masked_seam_draw"
    if not replay:
        rows = archive(out, stamp, first, one)
    else:
        s, idx = inputs(out, "all", Path(__file__).stem)
        if s != stamp:
            raise ValueError("Changed settings")
        rows = []
        for i in range(1, 501):
            row = checked(out, idx, i)
            if row != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }:
                raise ValueError("Different solution")
            rows.append(row)
    for k in ARMS:
        print(
            k,
            sum(r[k]["rejected"] for r in rows),
            sum(len(r[k].get("solutions", {})) for r in rows),
        )
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
