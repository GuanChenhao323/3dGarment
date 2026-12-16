"""Audit uniqueness of optional links on supplied masks. Do not feed back to inference."""

import argparse
import json
from pathlib import Path

import torch
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode, load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import covered
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from mask_pair_freedom import Limit, covers, unique
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import FIT
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.train import target_of

LEVELS = ("counts", "partners", "signed", "full")
ARMS = ("image", "shift")
FIELDS = (*LEVELS, "valid", "incidence", "oriented", "exact")
FAIL = ("unsupported", "empty", "limited")


def resolve(slots, keys, vocab, scores):
    allowed = {
        k: set(map(tuple, v)) for k, v in zip(keys, vocab, strict=True) if len(k) == 1
    }
    if any(v not in allowed.get(k, ()) for k, v in slots.items()):
        return {"status": "unsupported"}
    address = {(k[0], j) for k, v in slots.items() for j, t in enumerate(v) if t}
    index = {v: j for j, v in enumerate(sorted(address))}
    options = []
    labels = []
    offset = 0
    for g, (k, vs) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) == 2 and all((p,) in slots for p in k):
            for j, v in enumerate(vs[1:], 1):
                ports = covered(k, v)
                if all(p in index for p in ports):
                    if len(set(ports)) != 2 * len(v):
                        raise ValueError("Repeated edge")
                    mask = sum(1 << index[p] for p in ports)
                    z = (scores[:, offset + j] - scores[:, offset]).tolist()
                    options.append((mask, g, z))
                    labels.append((g, v))
        offset += len(vs)
    try:
        nodes, sol = covers(len(index), options)
    except Limit:
        return {"status": "limited"}
    if sol is None:
        return {"status": "empty"}
    n, u, m, top = sol
    fixed = dict(zip(LEVELS, unique(labels, u, m), strict=True))
    if fixed["full"] != (n == 1) or sorted(fixed.values(), reverse=True) != list(
        fixed.values()
    ):
        raise ValueError("Inconsistent counting")
    plans = {}
    for k, (value, ids) in zip(ARMS, top, strict=True):
        chosen = [labels[j] for j in ids]
        output = slots | {keys[g]: opt for g, opt in chosen}
        if len(output) != len(slots) + len(ids):
            raise ValueError("Duplicate group")
        try:
            actions = compile_actions(output)
        except ValueError as err:
            plans[k] = {"failure": str(err)}
            continue
        plans[k] = {"actions": actions, "chosen": chosen, "score": value}
    return {
        "status": "ok",
        "solutions": n,
        "nodes": nodes,
        "unique": fixed,
        "plans": plans,
    }


def signature_of(links):
    def proj(t):
        return {
            k: len(v)
            if t == 0
            else tuple((a, b, (0, f % 2, f)[t - 1]) for a, b, f in v)
            for k, v in links.items()
        }

    return [proj(i) for i in range(4)]


def assess(solved, truth, target, keys):
    outcomes = {}
    for arm in ARMS:
        plan = solved.get("plans", {}).get(arm)
        if not plan or "actions" not in plan:
            outcomes[arm] = dict.fromkeys(FIELDS, 0)
            continue
        pred = {keys[g]: v for g, v in plan["chosen"]}
        match = compare(shape(plan["actions"]), target)
        exact = [
            int(a == b)
            for a, b in zip(signature_of(pred), signature_of(truth), strict=True)
        ]
        result = dict(zip(LEVELS, exact, strict=True))
        if result["counts"] > match["incidence"] or result["signed"] > match["exact"]:
            raise ValueError("Named and anonymous disagreement")
        outcomes[arm] = {**result, **{k: match[k] for k in FIELDS if k not in result}}
    if all(o["valid"] for o in outcomes.values()):
        for k, fixed in solved["unique"].items():
            if fixed and outcomes["image"][k] != outcomes["shift"][k]:
                raise ValueError("Impossible switch")
    return outcomes


def tables(rows):
    summary = []
    pairs = []
    for tag in STRATA:
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        ok = [r for r in g if r["audit"]["status"] == "ok"]
        counts = {f: sum(r["audit"]["status"] == f for r in g) for f in FAIL}
        for k in LEVELS:
            forced = [r for r in ok if r["audit"]["unique"][k]]
            summary.append(
                dict(
                    support=tag,
                    metric=k,
                    n=len(g),
                    feasible=len(ok),
                    **counts,
                    forced=len(forced),
                    correct=sum(r["results"]["image"][k] for r in forced),
                    uncompiled=sum(1 - r["results"]["image"]["valid"] for r in forced),
                    ambiguous=len(ok) - len(forced),
                )
            )
        for k in FIELDS:

            def delta(rs, k=k):
                d = [r["results"]["image"][k] - r["results"]["shift"][k] for r in rs]
                return (d.count(1), d.count(-1))

            high, low = delta(g)
            pairs.append(
                {
                    "support": tag,
                    "metric": k,
                    "n": len(g),
                    "image": sum(r["results"]["image"][k] for r in g),
                    "shift": sum(r["results"]["shift"][k] for r in g),
                    "higher": high,
                    "lower": low,
                    "same": len(g) - high - low,
                }
            )
    return {"freedom.csv": summary, "pairs.csv": pairs}


@torch.no_grad()
def run(features, data, serial, plain, archive, paired, refs, split, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    m, ff = inputs(archive / "grade", "all", "grade_boundary_bundles")
    b, bf = inputs(split, "all", "grade_geometry_controls")
    fit = archive / "fit"
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and digest(refs) == b["refs"] == m["refs"]
        and FIT == digest(fit / "all/done.json")
    ):
        raise ValueError("Wrong study")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    truth = cohort(paired, refs)
    items = list(records(paired / "geometry.val.jsonl"))
    out = root / "freedom"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "boundary_bundles",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                    "grade_conditional_links",
                    "mask_pair_freedom",
                    "score_prefix_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "propose_bundle_graphs",
                    "plan_conditional_links",
                    "score_coupled_images",
                    "score_anonymous_beam",
                    "train_pair_readout",
                    "decode_boundary_bundles",
                    "audit_stitch_novelty",
                    "train_aligned_quotas",
                )
            ),
            "fit": FIT,
            "paired": cfg["paired"],
            "refs": digest(refs),
            "plan": digest(Path("docs/mask-pair-freedom.md")),
            "splits": [digest(p / "all/done.json") for p in (split, archive / "grade")],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_conditional_masks")[1]
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        obj = json.loads(target_of(items[i - 1]))
        assigned = encode(obj)
        slots = {k: v for k, v in assigned.items() if len(k) == 1}
        solved = resolve(slots, keys, vocab, logits[[i - 1, (i - 1 + 250) % 500]])
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        if (
            items[i - 1]["garment_id"] != truth[i - 1]["garment_id"]
            or not compare(structure(obj), target)["exact"]
        ):
            raise ValueError("Wrong reference")
        results = assess(
            solved, {k: v for k, v in assigned.items() if len(k) == 2}, target, keys
        )
        d = checked(split, bf, i)
        tags = ["all"]
        if d["unseen"]:
            tags.append("unseen")
        if d["novel"]:
            tags.append("new_order")
        if i > 112:
            tags.append("prior")
            if "new_graph" in checked(archive / "grade", ff, i)["tags"]:
                tags.append("new_graph")
        row = json.loads(
            json.dumps(
                {
                    "rank": i,
                    "source": stamp,
                    "tags": tags,
                    "audit": solved,
                    "results": results,
                    "input": [bf[name], ff.get(name)],
                },
                allow_nan=False,
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("masks", i, flush=True)
    if not first and any(
        sum(k in r["tags"] for r in rows) != n for k, n in STRATA.items()
    ):
        raise ValueError("Changed tags")
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "archive",
        "paired",
        "refs",
        "split",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
