"""Maximize average training instruction hits over continuous tolerances from 0 to 3 mm."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_request_transfer import solution
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_contour_amounts import addresses, groups, load_fit
from grade_contour_amounts import LOCK
from grade_symmetric_execution import PRED
from paired_program_peers import DEVELOPMENT, DRAW, archive
from predict_stitch_program import digest
from project_continued_roles import candidate
from project_contour_amounts import FIT as AMOUNTS
from project_stitch_addresses import ARMS, answers
from score_stitch_program import parse_output
from seam_fragments import signature
from verify_continued_roles import CONT

from sewable.gen.stitch_program import compact

PLAN = Path("docs/amount-margin.md")


class Kernel:
    def __init__(self, rows, kind, pool):
        t, self.d, self.r = np.array(rows, dtype=float).T
        self.k = self.r / (3 * (t + int(kind == "ease")))
        self.t = t
        self.x = pool.values
        self.order = pool.tie
        self.left = pool.left
        self.right = pool.right
        self.mid = np.searchsorted(self.x, t, "right")
        if not np.array_equal(self.x[self.mid - 1], t):
            raise ValueError("Training values out of order")

    def scores(self, w):
        def add(idx, y):
            return np.bincount(idx, y, minlength=len(self.x) + 1)

        slope = w * self.k
        intercept = slope * self.t
        m = add(self.left, slope) - add(self.mid, 2 * slope) + add(self.right, slope)
        b = (
            add(self.left, w - intercept)
            + add(self.mid, 2 * intercept)
            - add(self.right, w + intercept)
        )
        return np.cumsum(m)[:-1] * self.x + np.cumsum(b)[:-1]

    def choose(self, d, r):
        log = -0.5 * (
            ((self.d - d) / (10 + 0.03 * d)) ** 2
            + ((self.r - r) / (10 + 0.03 * r)) ** 2
        )
        w = np.exp(log - log.max())
        values = self.scores(w)
        if len(w) <= 24:
            compare = np.maximum(0.0, 1.0 - abs(self.x[:, None] - self.t) * self.k) @ w
            if not np.allclose(compare, values, atol=1e-8, rtol=1e-10):
                raise ValueError("Different kernel scores")
        best = values.max()
        return float(
            self.x[
                self.order[
                    np.argmax(values[self.order] >= best - 1e-12 * max(1.0, best))
                ]
            ]
        )


def apply(text, bank, cache, lookup, model):
    obj = json.loads(text)
    obj.pop("relations", None)
    p = parse_output(compact(obj), "geometry")[0]
    sites = {
        pair(a, b): (a, spec)
        for (a, b, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    result = {"rejected": False}
    for k, ops in (("lookup", lookup), ("model", model)):
        output = []
        for op in ops:
            kind, a, b = op[:3]
            start, spec = sites[pair(a, b)]
            if kind == "seam_equal":
                output.append(op)
                continue
            side = int(tuple(a) != tuple(start))
            lengths = [p.edge(tuple(u)).length() for u in (a, b)]
            _, (_, check) = bank.select(spec, kind, side, *lengths)
            if op[3] != check:
                raise ValueError("Different source number")
            key = next(h for h in groups(spec, kind, side) if h in bank.groups)
            if key not in cache:
                cache[key] = Kernel(bank.groups[key], kind, bank.cache[key])
            output.append([kind, a, b, cache[key].choose(*lengths)])
        result[k] = {"contour": ops, "margin": output}
    return result


def run(val, draw, root, first, replay):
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
    cache = {}
    if digest(root / "fit/all/done.json") != AMOUNTS:
        raise ValueError("Changed bank")
    bank = load_fit(root)
    stamp = {
        "bank": AMOUNTS,
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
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
                bank,
                cache,
                lookup["operations"],
                model["operations"],
            )
        return record

    out = root / "amount_margin_draw"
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
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
