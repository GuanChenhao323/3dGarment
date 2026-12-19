"""Search for completions that obey a subset of the planner's own hints."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from ordered_dictionary import Join, Library, reduce_domains
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

PLAN = Path("docs/masked-hint-support.md")
GRADE = "7d7b74bbe355c4c44ac8d7643adb07ae940fc2883eb3f918a65372272aaeeb00"
MODES = ("free", "empty", "structure", "typed")


class Restrictions:
    def __init__(self, lib, hints, mode):
        self.lib = lib
        self.lock = {}
        self.needed = set()
        self.ports = defaultdict(dict)
        self.links = self
        d = lib.dec
        if len(hints) != len(d.keys) or mode not in MODES:
            raise ValueError("Wrong hints")
        for g, label in enumerate(hints):
            if label < 0 or mode == "free":
                continue
            col = int(np.searchsorted(lib.offsets, label, side="right") - 1)
            if not d.offsets[g] <= col < d.offsets[g + 1]:
                raise ValueError("Hint belongs to a different slot")
            j = int(col - d.offsets[g])
            if mode == "empty" and j:
                continue
            self.lock[g] = (
                col,
                int(label - lib.offsets[col]) if mode == "typed" else None,
            )
            if j:
                key = d.keys[g]
                self.needed.update(key)
                if len(key) == 2:
                    for i, k, _ in d.vocab[g][j]:
                        self.ports[key[0]][i] = col
                        self.ports[key[1]][k] = col

    def allowed(self, col, h):
        required = self.lock.get(self.lib.dec.groups[col])
        return required is None or (required[0] == col and required[1] in (None, h))

    def get(self, key, default):
        # Ports reserved by active hints cannot be consumed by a different link.
        for col, h, edges in self.lib.links.get(key, default):
            if self.allowed(col, h) and all(
                self.ports[p].get(i, col) == col for p, i in edges
            ):
                yield col, h, edges

    def states(self, u, n, ports):
        return [
            s
            for s in self.lib.states(u, n, ports, "sewn")
            if self.allowed(s.col, 0) and self.ports[s.slot].keys() <= set(s.edges)
        ]

    def verify(self, state, links):
        used = {
            self.lib.dec.groups[c]: (c, h)
            for c, h in [*((s.col, 0) for s in state.values()), *links]
        }
        for g in self.lock:
            if not self.allowed(*used.get(g, (int(self.lib.dec.offsets[g]), 0))):
                raise ValueError("Witness violates hint")


def search(domains, joins, needed, stage, visits, cap):
    visits[0] += 1
    if visits[0] > cap:
        raise TimeoutError
    while True:
        if not reduce_domains(domains, joins, stage):
            return None
        owners = defaultdict(set)
        for u, ds in domains.items():
            for s in ds:
                owners[s.slot].add(u)
        changed = False
        for slot in sorted(needed):
            if not owners[slot]:
                return None
            if len(owners[slot]) == 1:
                u = next(iter(owners[slot]))
                only = [s for s in domains[u] if s.slot == slot]
                if not only:
                    return None
                if len(only) < len(domains[u]):
                    changed = True
                    domains[u] = only
        if not changed:
            break
    multi = [(len(ds), u) for u, ds in domains.items() if len(ds) > 1]
    if not multi:
        return {u: ds[0] for u, ds in domains.items()}
    _, u = min(multi)
    for candidate in domains[u]:
        got = search({**domains, u: [candidate]}, joins, needed, stage, visits, cap)
        if got:
            return got
    return None


def solve(rule, target, cap=10000):
    sizes, marks = target
    domains = {
        u: rule.states(u, n, tuple(i for i in range(n) if (u, i) in marks))
        for u, n in sizes.items()
    }
    req = defaultdict(list)
    for (u, i), ((v, j), f, q) in sorted(marks.items()):
        if u <= v:
            req[u, v].append((i, j, f, q))
    joins = []
    if all(domains.values()):
        for (u, v), edges in sorted(req.items(), key=lambda kv: -len(kv[1])):
            join = Join(rule, u, v, edges, domains)
            joins.append(join)
            join.filter(domains, 1)
            if not domains[u] or not domains[v]:
                break
    visits = [0]
    for stage in (4, 3, 2, 1):
        try:
            hit = search(domains.copy(), joins, rule.needed, stage, visits, cap)
        except TimeoutError:
            return {"level": -1, "nodes": visits[0]}
        if hit:
            links = [join.pick(hit) for join in joins]
            rule.verify(hit, links)
            truth = rings(target, False), rings(target, True)
            witness = rule.lib.materialize(hit, links, truth, "sewn", stage)
            return {"level": stage, "nodes": visits[0], "witness": witness}
    return {"level": 0, "nodes": visits[0]}


def tables(rows, first):
    out = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong subset")
        if not g:
            continue
        for mode in MODES:
            values = [r["results"][mode]["level"] for r in g]
            out.append(
                {
                    "support": tag,
                    "hints": mode,
                    "n": len(g),
                    "unresolved": sum(v < 0 for v in values),
                    **{
                        k: sum(v >= j for v in values)
                        for j, k in enumerate(("ordered", "kind", "donor", "full"), 1)
                    },
                    "max_nodes": max(r["results"][mode]["nodes"] for r in g),
                }
            )
    return {"masked_support.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "masked_draw": "predict_masked_plans",
        "masked_grade": "grade_masked_plans",
        "typed_vocabulary_limit": "audit_dictionary_limit",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    old = src["typed_vocabulary_limit"][0]
    current = src["masked_grade"][0]
    fit = root / "typed_fit/all/done.json"
    if (
        seals["masked_grade"] != GRADE
        or seals["typed_vocabulary_limit"]
        != "1a6009dba1242b9c58d181f02d3a28ecb1125570217c541c61823ba5f4773173"
        or digest(fit) != ORIGINAL
        or not old["paired"] == current["paired"] == digest(paired / "paired.json")
        or not old["refs"] == current["refs"] == digest(refs)
        or current["inputs"]["masked_draw"] != seals["masked_draw"]
    ):
        raise ValueError("Wrong study")
    m = read(fit)
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(PLAN),
        "helpers": signature(
            (
                *sources.values(),
                "ordered_dictionary",
                "audit_ordered_instructions",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "inputs": seals,
        "paired": old["paired"],
        "refs": old["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ids = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        draw, case, prior = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if case["input"]["masked_draw"] != ids["masked_draw"] or any(
            case[k] != prior[k] for k in ("novel", "unseen")
        ):
            raise ValueError("Wrong case")
        ref = truth[i - 1]
        target = annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        hints = draw["runs"]["typed"]["hints"]
        results = {"free": prior["result"]["sewn"]}
        for mode in MODES[1:]:
            results[mode] = solve(Restrictions(lib, hints, mode), target)
        stages = [r["level"] for r in results.values() if r["level"] >= 0]
        stages.append(
            sum(
                case["results"]["typed_initial"][s]
                for s in ("oriented", "kind", "donor", "full")
            )
        )
        if stages != sorted(stages, reverse=True):
            raise ValueError("Inconsistent feasibility")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": ids,
                        "novel": case["novel"],
                        "unseen": case["unseen"],
                        "results": results,
                    }
                )
            )
        )
    out = root / "masked_support"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record or any(
        checked(out, saved, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
