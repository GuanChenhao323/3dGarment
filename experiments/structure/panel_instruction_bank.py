"""Exact support for cyclic panel programs under shared seam values."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from predict_stitch_program import digest
from score_coupled_images import cohort
from stitch_topology import structure

from experiments.structure import fit_incident_reader as fit
from experiments.structure import receiver_joint_choice as vision
from experiments.structure import unfamiliar_proposals as prior
from sewable.gen.train import target_of

SPEC = Path("docs/panel-instruction-bank.md")
STUDY = "panel_instruction_bank"
ARCH = {prior.STUDY: "f1a1fc49f87aad93850e16e9a7a979846d0538e6a5fd1beeb3a4bf36a3a9623e"}
MODES = ("near", "shift", "all")
store = prior.old.store


def cycle(ports):
    if not ports:
        return (), [0]
    words = tuple(
        (flag, kind, int(side and kind != "seam_equal"))
        for _, flag, (kind, side, _, _) in ports
    )
    shifts = [words[i:] + words[:i] for i in range(len(words))]
    key = min(shifts)
    return key, [i for i, row in enumerate(shifts) if row == key]


def parts(sizes, links):
    for p, n in sizes.items():
        seq = [(p, j) for j in range(n) if (p, j) in links]
        ports = [links[k] for k in seq]
        key, rotations = cycle(ports)
        yield key, rotations, seq, ports


def bank(path):
    data = defaultdict(list)
    count = 0
    for i, item in enumerate(records(path)):
        if item["split"] != "train":
            raise ValueError("Outside training")
        obj = json.loads(target_of(item))
        sizes, links = annotated(structure(obj), ops=obj["relations"])
        count += len(links)
        for key, rotations, _, ports in parts(sizes, links):
            nums = tuple(float(m[2] or 0) for _, _, m in ports)
            for t in rotations:
                data[key].append((i, nums[t:] + nums[:t]))
    if i != 9999 or count != 603324:
        raise ValueError("Incomplete training")
    return {
        k: (np.array([i for i, _ in rows]), np.array([v for _, v in rows], dtype=float))
        for k, rows in data.items()
    }


def target(gt, graph):
    data = prior.structure(gt)
    # Reference indices must already follow the pattern's positive cycle.
    if any(
        prior.geom.cycle(p) != list(range(len(p.edges))) for p in gt.panels.values()
    ):
        raise ValueError("Reindex reference edges")
    labels = prior.signed.expected(gt, graph)
    out = []
    for key, rotations, seq, ports in parts(*annotated(data, truth=labels)):
        t = rotations[0]
        sorted_ports = ports[t:] + ports[:t]
        edges = seq[t:] + seq[:t]
        ids = [
            prior.signed.pair(a, b)
            for a, (b, _, _) in zip(edges, sorted_ports, strict=True)
        ]
        values = [(m[0], m[2], m[3]) for _, _, m in sorted_ports]
        out.append((key, ids, values))
    if sum(len(p[1]) for p in out) != 2 * len(labels):
        raise ValueError("Incomplete seam inventory")
    return out


def domain(key, values, source, allowed):
    if key not in source:
        return False, [], [set() for _ in key]
    owner, rows = source[key]
    if allowed is not None:
        rows = rows[allowed[owner]]
    feasible = np.ones(len(rows), dtype=bool)
    options = []
    for j, (kind, v, length) in enumerate(values):
        hit = np.ones(len(rows), dtype=bool)
        if kind != "seam_equal":
            hit = np.abs(rows[:, j] - v) * length / (v + int(kind == "ease")) <= 3
        options.append(set(rows[hit, j].tolist()))
        feasible &= hit
    return bool(len(rows)), sorted(set(map(tuple, rows[feasible].tolist()))), options


def consistent(keys, vec):
    d = dict(zip(keys, vec, strict=True))
    return all(d[k] == x for k, x in zip(keys, vec, strict=True))


def solve(domains):
    # Pick the most restricted remaining panel and propagate all its seam values.
    if not domains:
        return {}
    k = min(domains, key=lambda j: len(domains[j][1]))
    keys, options = domains[k]
    for vec in options:
        if not consistent(keys, vec):
            continue
        fixed = dict(zip(keys, vec, strict=True))
        remaining = {}
        for j, (ids, values) in domains.items():
            if j == k:
                continue
            required = [(i, fixed[t]) for i, t in enumerate(ids) if t in fixed]
            if required:
                values = [v for v in values if all(v[i] == x for i, x in required)]
            if not values:
                break
            remaining[j] = (ids, values)
        else:
            result = solve(remaining)
            if result is not None:
                return {k: vec, **result}
    return None


def assess(panels, source, allowed):
    missing = bad = 0
    joint = {}
    slots = {}
    occurrences = defaultdict(int)
    for j, (key, ids, values) in enumerate(panels):
        present, rows, opts = domain(key, values, source, allowed)
        missing += int(not present)
        bad += int(not rows)
        joint[j] = (ids, rows)
        for edge, menu in zip(ids, opts, strict=True):
            occurrences[edge] += 1
            slots[edge] = slots[edge] & menu if edge in slots else menu
    if any(n != 2 for n in occurrences.values()):
        raise ValueError("Unpaired edges")
    empty = sum(not menu for menu in slots.values())
    independent = int(not missing and not empty)
    answer = solve(joint) if independent and not bad else None
    if answer is not None:
        shared = {}
        for j, (ids, rows) in joint.items():
            if answer[j] not in rows:
                raise ValueError("Unknown vector")
            for e, x in zip(ids, answer[j], strict=True):
                if shared.setdefault(e, x) != x:
                    raise ValueError("Incompatible endpoints")
    return {
        "absent": missing,
        "no_vector": bad,
        "no_value": empty,
        "roles": int(not missing),
        "vectors": int(not bad),
        "separate": independent,
        "joint": int(answer is not None),
        "witness": answer,
    }


def tables(rows):
    scores = []
    for g, n in prior.COHORTS:
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Denominator drift")
        for key in MODES:
            a = [r["coverage"][key] for r in sub]
            scores.append(
                {
                    "group": g,
                    "source": key,
                    "n": n,
                    "panels": sum(r["panels"] for r in sub),
                    "seams": sum(r["seams"] for r in sub),
                    **{
                        k: sum(r[k] for r in a)
                        for k in (
                            "roles",
                            "vectors",
                            "separate",
                            "joint",
                            "absent",
                            "no_vector",
                            "no_value",
                        )
                    },
                    "added": sum(r["separate"] - r["joint"] for r in a),
                    "conflict": sum(r["vectors"] - r["joint"] for r in a),
                }
            )
    return {"panel_bank_support.csv": scores}


def run(root, paired, features, tower, cells, refs, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = config(paired)
    if cfg["paired"] != fit.PAIRED:
        raise ValueError("Wrong corpus")
    sim = vision.visual(root, features, tower, cells, fit.PAIRED)
    if sim.shape != (500, 10000) or not np.isfinite(sim).all():
        raise ValueError("Wrong descriptors")
    order = np.argsort(-sim, axis=1, kind="stable")[:, :64]
    data = bank(paired / "program.train.jsonl")
    samples = cohort(paired, refs)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": ARCH,
        "training": cfg["source"],
        "paired": cfg["paired"],
        "refs": digest(refs),
        "feature": digest(root / vision.fit.STUDY / "protocol.json"),
        "helpers": [digest(Path(m.__file__)) for m in (prior, vision, vision.fit)],
        "versions": prior.old.base.signature(
            (
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_coupled_images",
                "stitch_topology",
            )
        ),
    }

    def process(i, items, sig):
        previous = items[0]
        gt, graph = prior.old.base.reference(samples[i - 1])
        panels = target(gt, graph)
        if len(panels) != previous["panels"]:
            raise ValueError("Changed target")
        choices = {"near": order[i - 1], "shift": order[(i - 1 + 250) % 500]}
        coverage = {}
        for mode in MODES:
            mask = None
            if mode != "all":
                mask = np.zeros(10000, dtype=bool)
                mask[choices[mode]] = True
            coverage[mode] = assess(panels, data, mask)
        for m in ("near", "shift"):
            if any(
                coverage[m][k] > coverage["all"][k]
                for k in ("roles", "joint", "vectors", "separate")
            ):
                raise ValueError("Inconsistent source inclusion")
        return {
            "panels": len(panels),
            "seams": len(gt.stitches),
            **{k: previous[k] for k in ("unseen", "familiar_graph", "novel")},
            "lists": {k: v.tolist() for k, v in choices.items()},
            "coverage": coverage,
        }

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
