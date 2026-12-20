"""Blind generation followed by independent signed program checks on all proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from audit_realized_graphs import named
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import atomic_edges as model
from experiments.structure import decode_atomic as decoder
from experiments.structure import evaluate_recurring as historic
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

DRAW = "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354"
GRADE = "b9ad262a525e4c7aa420049f604aad67231bc8c04f0f0f6bcea44e4c13cc1156"
CATALOG = "f05e79519c2e6b52f3e9bf586eb3385075ab2105cbccedc530dcbe36135a7d85"
PREV = "c7b99ee4a9484ae734d659947962eda9e0ba5437a5d12d59a344da22aaeb5caf"
OLDGRADE = "7f4a2cbe9ec9ac4b8e30535c494cbbc1cb6d814a710b7ce3af156a8025c69b3c"
STUDY = "atomic_test"
ALL = ("typed", "coupled", "bundles", "masks", "free", "marginal", "shuffled")
LEVELS = ("both", "incidence", "oriented", "exact", "kind", "direction", "full")


def workspace(features, data, serial, plain, root, paired):
    folder = root / "typed_draw"
    if digest(folder / "all/done.json") != DRAW:
        raise ValueError("Unrecognized original")
    cfg, files = inputs(folder, "all", "plan_typed_links")
    _, x, src = model.backbone(features, data, serial, plain, "val")
    d = root / model.STUDY
    meta = model.original(root, "all")
    fits = read(d / "all/done.json")
    if (
        cfg["fit"] != model.BASE["all"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != src["paired"]
        or len(x) != 500
        or src["orders"] != meta["orders"]
        or read(d / "protocol.json") != model.stamp(data, plain, src)
        or fits["source"] != digest(d / "protocol.json")
        or fits["base"] != model.BASE["all"]
    ):
        raise ValueError("Changed source")
    keys = list(map(tuple, meta["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in opts]
        for k, opts in zip(keys, meta["vocab"], strict=True)
    ]
    search = Search(keys, vocab)
    return x, files, meta, fits, search


@torch.no_grad()
def execute(features, data, serial, plain, root, paired, ids):
    x, files, meta, fits, search = workspace(
        features, data, serial, plain, root, paired
    )
    path = root / model.STUDY / "all"
    if digest(path / "book.json") != fits["book"] or fits["stitches"] != 301662:
        raise ValueError("Different vocabulary")
    c = model.Vocabulary(read(path / "book.json"))
    keys, vocab = vocabulary(meta)
    domain = dict(zip(keys, vocab, strict=True))
    programs = {m: decoder.Program(c, domain, m) for m in ("free", "masks", "bundles")}
    scores = {}
    for m in model.ARMS:
        rec = fits["fits"][m]
        f = path / (m + ".pt")
        if (
            digest(f) != rec["weights"]
            or rec["source"] != fits["source"]
            or len(rec["loss"]) != 18
        ):
            raise ValueError("Different trained head")
        net = model.Edges(x.size(1), c)
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net.eval()
        states, z = net(x)
        links, _ = c.scores(z)
        if links.max() > 1e-5 or not torch.isfinite(links).all():
            raise ValueError("Invalid conditional probability")
        scores[m] = (states.numpy(), links.numpy(), z.numpy())
    prev = root / "edge_contract_test/execute"
    if digest(prev / "all/done.json") != PREV:
        raise ValueError("Unknown comparison")
    oldfiles = read(prev / "all/done.json")["files"]
    # The catalog is from the same 10,000 training labels, used only for membership.
    yfolder = root / "normalization_fit"
    catalog = read(yfolder / "all/done.json")
    if (
        digest(yfolder / "all/done.json") != CATALOG
        or catalog["source"] != digest(yfolder / "protocol.json")
        or catalog["keys"] != meta["keys"]
        or catalog["vocab"] != meta["vocab"]
        or len(catalog["catalog"]) != 2357
    ):
        raise ValueError("Catalog mismatch")
    bank = set(map(tuple, catalog["catalog"]))

    code = {
        (keys[g], t): int(z)
        for g, t, z in zip(search.groups, search.classes, search.codes, strict=True)
    }
    for i in ids:
        j = i - 1
        prevrow = checked(prev, oldfiles, i)
        if prevrow["input"] != files[f"case_{i:03d}.json"]:
            raise ValueError("Wrong comparison image")
        plans = {m: prevrow["plans"][m] for m in ("typed", "coupled")}
        outside = {m: prevrow["outside"][m] for m in plans}
        for m in ("bundles", "masks", *model.ARMS):
            state, links, raw = scores[m if m in scores else "free"]
            solved = programs.get(m, programs["free"]).solve(state[j], links[j])
            outside[m] = 0
            if "actions" in solved:
                choice = solved.pop("choice")
                solved.update(
                    decoder.attach(
                        c,
                        choice,
                        solved["actions"],
                        solved["ids"],
                        raw[j],
                        m == "marginal",
                    )
                )
                graph = tuple(
                    code.get(
                        (
                            k,
                            int(k in choice) if len(k) == 1 else len(choice.get(k, ())),
                        ),
                        -1,
                    )
                    for k in keys
                )
                outside[m] = int(graph not in bank)
            plans[m] = solved
        for lo, hi in (("bundles", "masks"), ("masks", "free")):
            if (
                "score" in plans[lo]
                and "score" in plans[hi]
                and plans[lo]["score"] > plans[hi]["score"] + 1e-5
            ):
                raise ValueError("Non-nested optima")
        yield {"rank": i, "input": prevrow["input"], "plans": plans, "outside": outside}


def delta(p, target, domain):
    truth = {k[0] for k in target if len(k) == 1}
    seams = sum(len(v) for k, v in target.items() if len(k) == 2)
    valid = "actions" in p
    names = set(p["slots"]) if valid else set()
    count = len(p["stitches"]) if valid else 0
    same = names == truth
    missing = truth - names
    extra = names - truth
    if valid:
        panels, links = named(p)
        pred = encode(
            {
                "panels": [
                    {"name": k, "edges": range(n)} for k, n in sorted(panels.items())
                ],
                "stitches": links,
            }
        )
    else:
        pred = {}
    new_mask = sum(len(k) == 1 and v not in domain[k] for k, v in pred.items())
    new_bundle = sum(len(k) == 2 and v not in domain[k] for k, v in pred.items())
    if new_mask != p.get("new_mask", 0) or new_bundle != p.get("new_bundle", 0):
        raise ValueError("Novelty disagreement")
    return {
        "missing": len(missing),
        "extra": len(extra),
        "too_few": int(valid and len(names) < len(truth)),
        "too_many": int(valid and len(names) > len(truth)),
        "same_names": int(same),
        "under": int(valid and count < seams),
        "over": int(valid and count > seams),
        "seams_missing": max(0, seams - count),
        "seams_extra": max(0, count - seams),
        "names_wrong_count": int(same and count != seams),
        "new_masks": new_mask,
        "new_groups": new_bundle,
        "new_mask": int(new_mask > 0),
        "new_bundle": int(new_bundle > 0),
        "new": int(new_mask + new_bundle > 0),
        "named_exact": int(pred == target),
        "failed": int(not valid),
    }


def coverage(target, book, domain):
    bounds = {p: b - a for p, a, b in book["slots"]}
    atoms = {tuple(k) for k, _ in book["bank"]}
    size = all(
        3 <= len(v) <= bounds.get(k[0], 0) for k, v in target.items() if len(k) == 1
    )
    atomic = all((*k, *t) in atoms for k, v in target.items() if len(k) == 2 for t in v)
    masks = all(v in domain.get(k, ()) for k, v in target.items() if len(k) == 1)
    groups = all(v in domain.get(k, ()) for k, v in target.items() if len(k) == 2)
    return {
        "size": int(size),
        "atoms": int(atomic),
        "old_masks": int(masks),
        "old_groups": int(groups),
        "free": int(size and atomic),
        "masks": int(masks and atomic),
        "bundles": int(masks and groups),
    }


def geometry_options(annotated, geometry):
    # The archived program carries additional per-stitch payload. Both views
    # must agree on sizes, ordered operands and flips before reading options.
    if structure(annotated) != structure(geometry):
        raise ValueError("Unpaired structural labels")
    return encode(geometry)


def grade(root, paired, refs, pred, ids):
    meta = model.original(root, "all")
    book = read(root / model.STUDY / "all/book.json")
    domain = dict(zip(*vocabulary(meta), strict=True))
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    raw = list(records(paired / "geometry.val.jsonl"))
    if [r["garment_id"] for r in raw] != [r["garment_id"] for r in truth]:
        raise ValueError("Wrong reference order")
    old = root / "edge_contract_test/grade"
    if digest(old / "all/done.json") != OLDGRADE:
        raise ValueError("Changed prior grades")
    grades = read(old / "all/done.json")["files"]
    for r in historic.grade(root, paired, refs, pred, ids):
        i = r["rank"]
        row = checked(pred, files, i)
        oldrow = checked(old, grades, i)
        if r["scores"]["coupled"] != oldrow["scores"]["coupled"]:
            raise ValueError("Prior grade drift")
        target = geometry_options(
            json.loads(truth[i - 1]["geometry_text"]), json.loads(target_of(raw[i - 1]))
        )
        cover = coverage(target, book, domain)
        details = {m: delta(row["plans"][m], target, domain) for m in ALL}
        for m, d in details.items():
            s = r["scores"][m]
            if d["named_exact"] and (
                not s["exact"] or not cover[m if m in ("masks", "bundles") else "free"]
            ):
                raise ValueError("Named coverage disagreement")
            if (
                d["under"] + d["over"] + s["stitches"] != s["valid"]
                or d["too_few"] + d["too_many"] + s["panels"] != s["valid"]
            ):
                raise ValueError("Count partition")
        yield {**r, "detail": details, "coverage": cover}


def decision(summary):
    a, n = summary["all", "free"], summary["novel", "free"]
    structural = all(
        n["incidence"] >= summary["novel", m]["incidence"] + 3
        and n["oriented"] > summary["novel", m]["oriented"]
        and a["incidence"] >= summary["all", m]["incidence"] - 5
        and a["full"] >= summary["all", m]["full"] - 2
        for m in ("coupled", "bundles")
    )
    instructions = n["full"] > 0 and all(
        a["full"] >= summary["all", m]["full"] + 5
        and n["incidence"] >= summary["novel", m]["incidence"]
        for m in ("marginal", "shuffled")
    )
    return {"structural": int(structural), "instructions": int(instructions)}


def changes(tag, sub):
    for m in ALL:
        ds = [r["detail"][m] for r in sub]
        new = [r for r in sub if r["detail"][m]["new"]]
        yield {
            "support": tag,
            "method": m,
            "n": len(sub),
            **{k: sum(d[k] for d in ds) for k in ds[0]},
            **{"new_" + k: sum(r["scores"][m][k] for r in new) for k in LEVELS},
        }


def tables(rows):
    counts = []
    pairs = []
    details = []
    summary = {}
    covers = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Lost designs")
        values = {}
        for m in ALL:
            records = [r["scores"][m] for r in sub]
            rec = {
                "support": tag,
                "method": m,
                "n": n,
                **{k: sum(v[k] for v in records) for k in sorted(records[0])},
            }
            if (
                rec["wrong_counts"] + rec["wrong_links"] + rec["incidence"]
                != rec["valid"]
            ):
                raise ValueError("Mismatched failure partition")
            counts.append(rec)
            summary[tag, m] = rec
            values[m] = np.array([[v[k] for k in LEVELS] for v in records])
        details.extend(changes(tag, sub))
        for label in ("all", "added", "supported", "missing"):
            cases = [
                r
                for r in sub
                if label == "all"
                or label
                == (
                    "supported"
                    if r["coverage"]["bundles"]
                    else "added"
                    if r["coverage"]["free"]
                    else "missing"
                )
            ]
            covers.append(
                {
                    "support": tag,
                    "group": label,
                    "n": len(cases),
                    **{
                        "can_" + k: sum(r["coverage"][k] for r in cases)
                        for k in sub[0]["coverage"]
                    },
                    **{
                        "hit_" + k: sum(r["scores"]["free"][k] for r in cases)
                        for k in LEVELS
                    },
                    "named_exact": sum(
                        r["detail"]["free"]["named_exact"] for r in cases
                    ),
                    "new": sum(r["detail"]["free"]["new"] for r in cases),
                }
            )

        for left, right in (("free", m) for m in ALL if m != "free"):
            diff = values[left] - values[right]
            for k, col, ci in zip(
                LEVELS, diff.T, cluster([r["group"] for r in sub], diff), strict=True
            ):
                pairs.append(
                    {
                        "support": tag,
                        "method": left,
                        "baseline": right,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            t: ci[t]
                            for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )

    return {
        "atomic_counts.csv": counts,
        "atomic_pairs.csv": pairs,
        "atomic_changes.csv": details,
        "atomic_coverage.csv": covers,
        "atomic_gate.csv": [decision(summary)],
    }


def run(features, data, serial, plain, root, paired, stage, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if (stage == "grade") != (refs is not None) or first and published:
        raise ValueError("Reference access")
    out = root / STUDY / stage
    out.mkdir(exist_ok=True, parents=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "model": digest(Path(model.__file__)),
        "decoder": digest(Path(decoder.__file__)),
        "previous": PREV,
        "comparison": OLDGRADE,
        "grader": digest(Path(historic.__file__)),
        "parent": digest(Path(model.base.__file__)),
        "spec": digest(model.SPEC),
        "fit": digest(root / model.STUDY / "all/done.json"),
        "paired": digest(paired / "paired.json"),
        "original": DRAW,
        "catalog": CATALOG,
        "helpers": signature(
            (
                "plan_typed_links",
                "audit_bundle_counts",
                "boundary_bundles",
                "read_bundle_roles",
                "anonymous_pattern",
                "train_typed_links",
                "grade_typed_links",
                "grade_conditional_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "audit_ordered_instructions",
                "score_coupled_images",
                "stitch_topology",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
                "audit_realized_graphs",
            )
        ),
    }
    # Accept the original sealed generation only by its exact receipt.
    # Its failed grade pilot wrote no rows. Fresh runs use this version.
    original = root / STUDY / "execute" / "all" / "done.json"
    generation = stamp.copy()
    if (
        original.exists()
        and digest(original)
        == "d67f07828e366cdc58edf09256dc6003f6dd931b4c7900b3336aafaec7ec77ac"
    ):
        generation["code"] = (
            "dcac1789abbf6fa207f65ce522cea114496726bbb4dd8f64f3a91e8c5bfa6f00"
        )
    if stage == "grade":
        pred = root / STUDY / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != generation
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Unsealed outputs")
        stamp.update(
            {
                "references": digest(refs),
                "generation_code": generation["code"],
                "control": GRADE,
                "pred": digest(pred / "all/done.json"),
            }
        )
        stream = grade(root, paired, refs, pred, ids)
    else:
        stamp = generation
        stream = execute(features, data, serial, plain, root, paired, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    saved = {}
    rows = []
    for i, r in zip(ids, stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Missing rank")
        if i % 100 == 0:
            print(stage, i, flush=True)
        obj = json.loads(compact({**r, "source": source}))
        p = out / f"case_{i:03d}.json"
        if published or not first and i in PILOT:
            if read(p) != obj:
                raise ValueError("Drift at rank " + str(i))
        else:
            record_json(p, obj)
        saved[p.name] = digest(p)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Stale report")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("execute", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
