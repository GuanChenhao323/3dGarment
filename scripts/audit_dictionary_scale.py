"""One continuous bundle scale with nested minimax quantization grids."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_contour_support import obtainable
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from dictionary_support import recover, test_support
from draw_port_stream import checked
from grade_cover_votes import STRATA
from marginal_draw import seal
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

PLAN = Path("docs/shared-dictionary-scale.md")
PARENT = "a8230c7a3b444a24f96ab38044b7bdfed8f1b2420f0f51184885306d8d206634"


def quantize(lo, hi, n):
    cuts = np.linspace(lo, hi, n + 1)
    return [
        a + math.log(2 / (1 + math.exp(a - b))) for a, b in itertools.pairwise(cuts)
    ]


class Scale:
    def __init__(self, s):
        self.med = s.logs[0].tolist()
        self.types = s.types
        obs = s.logs[1:]
        self.pos = tuple(np.flatnonzero(np.ptp(obs, axis=0) > 0).tolist())
        self.levels = []
        if self.pos:
            values = obs[:, self.pos[0]]
            if not np.all(obs[:, self.pos] == values[:, None]) or any(
                not self.types[j] for j in self.pos
            ):
                raise ValueError("No single shared scale")
            self.lo, self.hi = float(values.min()), float(values.max())
            self.levels = [quantize(self.lo, self.hi, n) for n in (7, 24)]

    def choose(self, req):
        if not self.pos:
            return 0, None
        lo, hi = math.exp(self.lo), math.exp(self.hi)
        for j, (kind, _, t, r) in enumerate(req):
            if kind == "seam_equal":
                continue
            c = self.types[j]
            if j not in self.pos:
                if not obtainable(
                    emit((c - 2 if c > 4 else c, self.med[j]), 0)[2], req[j]
                ):
                    return 0, None
            elif r > 0:
                ref = t + int(kind == "ease")
                lo = max(lo, ref * (1.0 - 3 / r))
                hi = min(hi, ref * (1.0 + 3 / r))
        if lo > hi + 1e-12:
            return 0, None
        for score, options in zip(
            (3, 2, 1), [*self.levels, [math.log((lo + hi) / 2)]], strict=True
        ):
            for i, value in enumerate(options):
                logs = self.med.copy()
                for j in self.pos:
                    logs[j] = float(value)
                if all(
                    not c
                    or obtainable(emit((c - 2 if c > 4 else c, logs[j]), 0)[2], req[j])
                    for j, c in enumerate(self.types)
                ):
                    return score, {
                        "log": logs,
                        "level": score,
                        "index": i,
                        "feasible": [lo, hi],
                    }
        if hi - lo > 1e-10:
            raise ValueError("Interior witness missing")
        return 0, None


def tables(rows):
    t = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Wrong group")
        if not g:
            continue
        for mode in ("exact", "sewn"):
            for level, k in ((4, "median"), (3, "bits3"), (2, "bits5"), (1, "shared")):
                diff = [
                    int(r["result"][mode]["level"] >= level)
                    - int(r["parent"][mode] >= 3)
                    for r in g
                ]
                t.append(
                    {
                        "support": tag,
                        "mode": mode,
                        "policy": k,
                        "n": len(g),
                        "unknown": sum(r["result"][mode]["level"] < 0 for r in g),
                        "available": sum(
                            r["result"][mode]["level"] >= level for r in g
                        ),
                        "vector": sum(r["parent"][mode] >= 3 for r in g),
                        "both": sum(
                            r["result"][mode]["level"] >= level
                            and r["parent"][mode] >= 3
                            for r in g
                        ),
                        "gain": diff.count(1),
                        "loss": diff.count(-1),
                        "independent": sum(r["parent"][mode] >= 1 for r in g),
                    }
                )
    return {"dictionary_scale.csv": t}


def run(data, root, paired, refs, first, published):
    private(root)
    folder = root / "typed_dictionary_numbers"
    base = root / "typed_vocabulary_limit"
    m0, of = inputs(base, "all", "audit_dictionary_limit")
    a, idx = inputs(folder, "all", "audit_dictionary_numbers")
    spec = root / "typed_fit"
    fit = spec / "all/done.json"
    if not (
        digest(fit) == ORIGINAL
        and digest(folder / "all/done.json") == PARENT
        and a["sources"][0] == digest(base / "all/done.json")
        and m0["paired"] == digest(paired / "paired.json")
        and digest(refs) == m0["refs"]
    ):
        raise ValueError("Source drift")
    m = read(fit)
    if digest(spec / "protocol.json") != m["source"]:
        raise ValueError("Fit drift")
    cfg = read(spec / "protocol.json")["original"]
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    samples = recover(data, paired, lib, cfg["data"], m0["paired"])
    samples = {k: Scale(v) for k, v in samples.items()}
    if (
        sum(bool(z.pos) for z in samples.values()) != 1361
        or sum(len(z.pos) > 1 for z in samples.values()) != 331
    ):
        raise ValueError("Variation changed")
    print("classes", len(samples), flush=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(PLAN),
        "sources": [PARENT, ORIGINAL],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "audit_dictionary_numbers",
                    "audit_contour_support",
                    "dictionary_support",
                    "audit_dictionary_limit",
                    "train_typed_links",
                )
            ),
        },
    }
    ref = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(folder, idx, i)
        r = ref[i - 1]
        graph = structure(json.loads(r["geometry_text"]))
        tgt = annotated(graph, truth=expected(*reference(r)))
        truth = rings(tgt, False), rings(tgt, True)
        result = {}
        if old["input"] != of[name]:
            raise ValueError("Parent mismatch")
        previous = {}
        for k in ("exact", "sewn"):
            z = previous[k] = old["result"][k]["level"]
            if z < 0:
                raise ValueError("Missing bound")
            result[k] = (
                test_support(lib, tgt, truth, k, samples)
                if 0 < z < 4
                else {"level": z, "nodes": 0}
            )
            if z >= 3 and result[k]["level"] == 0:
                raise ValueError("Lost observed vector")
        levels = [v["level"] for v in result.values() if v["level"] >= 0]
        if levels != sorted(levels):
            raise ValueError("Non-nested coverage")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": idx[name],
                        **{k: old[k] for k in STRATA if k != "all"},
                        "parent": previous,
                        "result": result,
                    }
                )
            )
        )
        if first or i % 50 == 0:
            print("checked", i, flush=True)
    out = root / "dictionary_scale"
    t = tables(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, fs = inputs(out, part, Path(__file__).stem)
    if meta != stamp or any(
        checked(out, fs, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Audit drift")
    for k, v in t.items():
        path = out / part / k
        if (
            render(v) != path.read_bytes()
            or published
            and path.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Table drift")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    flag = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        flag.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
