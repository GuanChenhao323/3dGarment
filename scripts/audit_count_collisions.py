"""Count nonisomorphic graphs sharing construction counts, then test named alternatives."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from audit_design_cues import select, target_counts
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic, signature_key
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_caption_blocks import sparse
from plan_conditional_links import PILOT, private
from plan_known_counts import Constrained, sources
from plan_paired_counts import AUDIT, KNOWN, named
from predict_stitch_program import digest, read, record_json
from probe_design_cues import counts
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SPEC = Path("docs/count-collisions.md")


def encoded(obj):
    data = structure(obj)
    d = encode({"panels": obj["panels"], "stitches": data[1]})
    if counts(d) != target_counts(data):
        raise ValueError("Disagreement on counts")
    return data, d


def keys(d):
    numbers = tuple(counts(d))
    panels = tuple(sorted(k[0] for k, v in d.items() if len(k) == 1 and v))
    degree = tuple(sum(d[(p,)]) for p in panels)
    return numbers, (numbers, panels), (numbers, panels, degree)


class Inventory:
    def __init__(self):
        self.groups = [defaultdict(Counter) for _ in range(3)]
        self.buckets = defaultdict(list)
        self.known = {}
        self.rep = {}

    def add(self, i, t, d):
        code = tuple(sorted(named(d).items()))
        if code not in self.known:
            g = graph(t)
            # Degree is only a screening bucket. Final equivalence is exact.
            bucket = self.buckets[signature_key(t)]
            hit = next((index for index, u in bucket if isomorphic(g, u)), i)
            if hit == i:
                bucket.append((i, g))
            self.known[code] = hit
        label = self.known[code]
        for j, (lut, key) in enumerate(zip(self.groups, keys(d), strict=True)):
            lut[key][label] += 1
            self.rep.setdefault((j, key, label), i)

    def results(self):
        counts_out = []
        examples = {}
        for j, (name, groups) in enumerate(
            zip(("regional", "identities", "degrees"), self.groups, strict=True)
        ):
            collisions = {k: v for k, v in groups.items() if len(v) > 1}
            examples[name] = [
                [self.rep[j, key, label] for label in list(v)[:2]]
                for key, v in collisions.items()
            ]
            counts_out.append(
                {
                    "key": name,
                    "n": sum(sum(v.values()) for v in groups.values()),
                    "classes": len(groups),
                    "ambiguous": len(collisions),
                    "affected": sum(sum(v.values()) for v in collisions.values()),
                    "errors": sum(
                        sum(v.values()) - max(v.values()) for v in collisions.values()
                    ),
                }
            )
        if any(a["errors"] < b["errors"] for a, b in pairwise(counts_out)):
            raise ValueError("Refinement increased error floor")
        return counts_out, examples


def evidence(model, z, plan, t, d):
    p = sparse(model.table, plan)
    if counts(p) != counts(d):
        raise ValueError("Different summary")
    if isomorphic(graph(t), graph(shape(plan["actions"]))):
        raise ValueError("Wrong graph label")
    a, b = keys(p), keys(d)
    missing = [k for k, v in d.items() if v not in model.table.get(k, ())]
    gap = None
    if not missing:
        ids = np.array(
            [
                off + v.index(d.get(k, ()))
                for off, (k, v) in zip(
                    model.offsets[:-1], model.table.items(), strict=True
                )
            ]
        )
        objective = model.costs(z)
        target = model.unpack(ids, *objective)
        if not (
            target["actions"] == compile_actions(d)
            and isomorphic(graph(shape(target["actions"])), graph(t))
        ):
            raise ValueError("Incorrect target compilation")
        best = model.unpack(model.offsets[:-1] + plan["picks"], *objective)
        gap = target["fine"] - best["fine"]
        if gap < -1.0e-5:
            raise ValueError("Cheaper feasible reference")
    return {
        "gap": gap,
        "missing": missing,
        "metrics": {
            "supported": int(not missing),
            "strict": int(gap is not None and gap > 1.0e-5),
            "same_names": int(a[1] == b[1]),
            "same_degrees": int(a[2] == b[2]),
            "same_sequence": int(sorted(a[2][-1]) == sorted(b[2][-1])),
        },
    }


def run(root, paired, refs, first, published):
    private(root)
    p, _, _, _, f, _, _, vocab = sources(root)
    q = root / "known_counts"
    v = root / "known_counts_grade"
    m, g = inputs(q, "all", "plan_known_counts")
    old, h = inputs(v, "all", "audit_known_counts")
    source = paired / "geometry.train.jsonl"
    cfg = read(paired / "paired.json")
    if not (
        old["plans"] == digest(q / "all/done.json") == KNOWN
        and digest(v / "all/done.json") == AUDIT
        and m["refs"] == digest(refs)
        and cfg["train"]["geometry"]["sha256"] == digest(source)
        and inputs(p, "all", "plan_silent_caption")[0]["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Unverified inputs")
    out = root / "count_collisions"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **old["helpers"],
            **signature(
                (
                    "plan_paired_counts",
                    "plan_known_counts",
                    "audit_stitch_novelty",
                    "check_slot_incidence",
                )
            ),
        },
        "plans": KNOWN,
        "grade": AUDIT,
        "spec": digest(SPEC),
    }
    if published:
        prev, files = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Changed analysis")
    else:
        files = {}
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    inventory = Inventory()
    n = 128 if first else 10000
    for i, item in enumerate(islice(records(source), n), 1):
        if item["split"] != "train":
            raise ValueError("Wrong split")
        inventory.add(i, *encoded(json.loads(target_of(item))))
    overview, examples = inventory.results()
    if overview[0]["n"] != n:
        raise ValueError("Training input truncated")
    part = "first" if first else "all"
    witness = part + "_witness.json"
    if published:
        if digest(out / witness) != files[witness] or read(out / witness) != examples:
            raise ValueError("Changed counterexamples")
    else:
        record_json(out / witness, examples)
        files[witness] = digest(out / witness)
    model = Constrained(vocab)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, plan, grade = checked(p, f, i), checked(q, g, i), checked(v, h, i)
        if plan["input"][0] != f[name] or grade["input"] != g[name]:
            raise ValueError("Mismatched inputs")
        bad = None
        if not grade["outcomes"]["all"]["incidence"]:
            t, d = encoded(json.loads(truth[i - 1]["geometry_text"]))
            answer = plan["assignments"].get("all", src["plans"]["joint"])
            bad = evidence(model, src["joint"], answer, t, d)
        r = json.loads(
            compact(
                dict(
                    rank=i,
                    input=[f[name], g[name], h[name]],
                    source=digest(out / "protocol.json"),
                    bad=bad,
                    **{k: grade[k] for k in ("available", "tag", "any_graph")},
                )
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != r:
            raise ValueError("Changed pilot")
        if published:
            if checked(out, files, i) != r:
                raise ValueError("Changed audit")
        else:
            record_json(out / name, r)
            files[name] = digest(out / name)
        rows.append(r)
    reports = {}
    if not first:
        stats = []
        for tag, part_rows in select(rows):
            v = [r["bad"]["metrics"] for r in part_rows if r["bad"]]
            stats.append(
                dict(
                    support=tag,
                    n=len(part_rows),
                    misses=len(v),
                    **{
                        k: sum(b[k] for b in v)
                        for k in (
                            "supported",
                            "strict",
                            "same_names",
                            "same_degrees",
                            "same_sequence",
                        )
                    },
                )
            )
        reports = {"collision_training.csv": overview, "collision_misses.csv": stats}
    if published:
        for k, t in reports.items():
            if (
                not render(t)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Bad report")
    else:
        finish(out, part, files, reports)
    for k, t in reports.items():
        print(k, digest(out / part / k), render(t).decode())
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
