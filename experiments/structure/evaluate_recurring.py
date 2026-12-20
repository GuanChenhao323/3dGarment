"""Blind generation followed by independent signed program checks on all proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_typed_links import pool

from experiments.structure import evaluate_walk as base
from experiments.structure import recurring_structures as model
from sewable.gen.stitch_program import compact

DRAW = "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354"
GRADE = "b9ad262a525e4c7aa420049f604aad67231bc8c04f0f0f6bcea44e4c13cc1156"
CATALOG = "f05e79519c2e6b52f3e9bf586eb3385075ab2105cbccedc530dcbe36135a7d85"
STUDY = "recurring_test"
ALL = ("typed", *model.ARMS)
LEVELS = ("incidence", "oriented", "exact", "kind", "direction", "full")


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
    parent = torch.tensor(meta["parent"])
    scores = {}
    for arm in ALL:
        net = model.Slots(x.size(1), [range(n) for n in meta["width"]])
        if not np.array_equal(search.groups[parent.numpy()], net.group.numpy()):
            raise ValueError("Mismatched menus")
        if arm == "typed":
            file = root / "typed_fit/all/typed.pt"
            expected_hash = meta["fits"]["typed"]["hash"]
        else:
            file = root / model.STUDY / "all" / (arm + ".pt")
            entry = fits["fits"][arm]
            share = model.Share(*model.membership(meta, arm))
            if share.info != entry["info"] or len(entry["loss"]) != 18:
                raise ValueError("Inconsistent ties")
            expected_hash = entry["weights"]
        if digest(file) != expected_hash:
            raise ValueError("Weights changed")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        raw = torch.cat([net.net(x[:112]), net.net(x[112:])])
        if arm != "typed":
            raw = share(raw)
        scores[arm] = (raw.numpy(), pool(raw, parent, len(meta["bank"])).numpy())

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
    for i in ids:
        old = checked(root / "typed_draw", files, i)["plans"]["typed"]
        plans = {}
        outside = {}
        for arm, (raw, z) in scores.items():
            proposal = search.decode(z[i - 1])["joint"]
            v = attach(search, proposal, meta["bank"], raw[i - 1])
            if arm == "typed" and json.loads(compact(v)) != old:
                raise ValueError("Original decode changed")
            outside[arm] = 0
            if "actions" in v:
                selected = search.offsets[:-1] + np.asarray(v["picks"])
                back = search.unpack(selected, *search.costs(z[i - 1]))
                if (
                    back["actions"] != v["actions"]
                    or abs(back["fine"] - v["regret"]) > 1e-5
                ):
                    raise ValueError("Unverified cover")
                outside[arm] = int(tuple(search.codes[selected]) not in bank)
            plans[arm] = v
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "plans": plans,
            "outside": outside,
        }


def grade(root, paired, refs, pred, ids):
    old = root / "typed_grade"
    cfg, f = inputs(old, "all", "grade_typed_links")
    if (
        digest(old / "all/done.json") != GRADE
        or cfg["refs"] != digest(refs)
        or cfg["draw"] != DRAW
    ):
        raise ValueError("Different grade")
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for i in ids:
        previous = checked(old, f, i)
        row = checked(pred, files, i)
        if row["input"] != previous["input"][0]:
            raise ValueError("Unpaired original")
        ref = truth[i - 1]
        target = structure(json.loads(ref["geometry_text"]))
        expected_ops = rings(annotated(target, truth=expected(*reference(ref))), True)
        scores = {}
        for m, p in row["plans"].items():
            hit = tally(p, target, row["plans"]["typed"]["actions"])
            scores[m] = {k: hit[k] for k in METRICS}
            if m == "typed" and scores[m] != previous["scores"]["typed"]:
                raise ValueError("Original mismatch")
            if hit["valid"]:
                ordered = match(
                    rings(annotated(named(p), ops=p["operations"]), True), expected_ops
                )
            else:
                ordered = 0
            outside = row["outside"][m]
            if (ordered > 0) != bool(hit["oriented"]) or (
                previous["novel"] and hit["incidence"] and not outside
            ):
                raise ValueError("Invalid support")
            scores[m].update(
                {
                    "outside": outside,
                    "kind": int(ordered >= 2),
                    "direction": int(ordered >= 3),
                    "full": int(ordered >= 4),
                    "wrong_counts": int(hit["valid"] and not hit["both"]),
                    "wrong_links": int(hit["both"] and not hit["incidence"]),
                }
            )
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "scores": scores,
            **{k: previous[k] for k in ("group", "unseen", "novel")},
        }


def tables(rows):
    counts = []
    pairs = []
    reach = []
    summary = {}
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
        for left, right in (
            ("directed", "typed"),
            ("directed", "structure"),
            ("directed", "permuted"),
            ("structure", "typed"),
            ("permuted", "typed"),
        ):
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
        z = np.stack(list(values.values()))
        for j, k in enumerate(LEVELS):
            reached = z[:, :, j].sum(0)
            reach.append(
                {
                    "support": tag,
                    "metric": k,
                    "n": n,
                    "any": int((reached > 0).sum()),
                    "all": int((reached == len(ALL)).sum()),
                    **{
                        "only_" + m: int(((reached == 1) & (values[m][:, j] > 0)).sum())
                        for m in ALL
                    },
                }
            )
    b = summary["all", "typed"]
    a = summary["all", "directed"]
    q = summary["novel", "typed"]
    r = summary["novel", "directed"]
    if [b["incidence"], b["oriented"], b["exact"], q["incidence"], q["oriented"]] != [
        308,
        296,
        180,
        5,
        4,
    ]:
        raise ValueError("Baseline drift")
    more = (
        r["incidence"] >= q["incidence"] + 3
        and r["oriented"] >= q["oriented"] + 2
        and all(
            r["incidence"] > summary["novel", k]["incidence"]
            for k in ("structure", "permuted")
        )
        and a["incidence"] >= b["incidence"] - 5
        and a["full"] >= b["full"] - 2
    )
    return {
        "recurring_counts.csv": counts,
        "recurring_pairs.csv": pairs,
        "recurring_reach.csv": reach,
        "recurring_gate.csv": [{"repeat": int(more)}],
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
        "spec": digest(model.SPEC),
        "fit": digest(root / model.STUDY / "all/done.json"),
        "paired": digest(paired / "paired.json"),
        "original": DRAW,
        "catalog": CATALOG,
        "helpers": signature(
            (
                "plan_typed_links",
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
    if stage == "grade":
        pred = root / STUDY / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Unsealed outputs")
        stamp.update(
            {
                "references": digest(refs),
                "control": GRADE,
                "pred": digest(pred / "all/done.json"),
            }
        )
        stream = grade(root, paired, refs, pred, ids)
    else:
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
