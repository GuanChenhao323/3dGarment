"""Blind generation followed by independent signed program checks on all proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT, diagnostic
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import edge_contracts as model
from experiments.structure import evaluate_recurring as historic
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

DRAW = "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354"
GRADE = "b9ad262a525e4c7aa420049f604aad67231bc8c04f0f0f6bcea44e4c13cc1156"
CATALOG = "f05e79519c2e6b52f3e9bf586eb3385075ab2105cbccedc530dcbe36135a7d85"
STUDY = "edge_contract_test"
ALL = ("typed", "marginal", *model.ARMS, "off", "shift")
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
    c = model.Contracts(meta)
    scores = {}
    for arm in model.ARMS:
        entry = fits["fits"][arm]
        f = root / model.STUDY / "all" / (arm + ".pt")
        net = model.Planner(x.size(1), c)
        if (
            digest(f) != entry["weights"]
            or len(entry["loss"]) != 18
            or entry["source"] != fits["source"]
            or entry["info"]["active"] != 603324
            or not np.array_equal(search.groups, c.group.numpy())
        ):
            raise ValueError("Changed training")
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        net.eval()
        g, p = net(x)
        l, a = c.terms(p)
        if a.max() > 1e-5 or not torch.isfinite(a).all():
            raise ValueError("Invalid mass")
        scores[arm] = (l.numpy(), (g if arm == "separate" else g + 0.5 * a).numpy())
        if arm == "coupled":
            scores["off"] = (l.numpy(), g.numpy())
            shifted, delta = c.terms(p.roll(250, 0))
            scores["shift"] = (shifted.numpy(), (g + 0.5 * delta).numpy())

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
        old = checked(root / "typed_draw", files, i)["plans"]
        plans = {}
        outside = {}
        graphs = {}
        for arm in ALL:
            if arm in scores:
                raw, z = scores[arm]
                proposal = search.decode(z[i - 1])["joint"]
                v = attach(search, proposal, meta["bank"], raw[i - 1])
            else:
                v = dict(old[arm])
                if arm == "marginal" and "actions" in v:
                    v["operations"] = v["mode"]
            graphs[arm] = None
            outside[arm] = 0
            if "actions" in v:
                selected = search.offsets[:-1] + np.asarray(v["picks"])
                graphs[arm] = tuple(search.codes[selected])
                if arm in scores:
                    back = search.unpack(selected, *search.costs(z[i - 1]))
                    if (
                        back["actions"] != v["actions"]
                        or abs(back["fine"] - v["regret"]) > 1e-5
                    ):
                        raise ValueError("Invalid cover")
                outside[arm] = int(graphs[arm] not in bank)
            plans[arm] = v
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "plans": plans,
            "outside": outside,
            "changed": {m: int(graphs[m] != graphs["coupled"]) for m in ALL},
        }


def grade(root, paired, refs, pred, ids):
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for row in historic.grade(root, paired, refs, pred, ids):
        j = row["rank"]
        src = checked(pred, files, j)
        commands = expected(*reference(truth[j - 1]))
        if set(src["plans"]) != set(ALL):
            raise ValueError("Missing prediction")
        report = {
            m: diagnostic(p, commands)["operations"] for m, p in src["plans"].items()
        }
        yield {**row, "changed": src["changed"], "seams": report}


def decision(summary):
    a = summary["all", "coupled"]
    n = summary["novel", "coupled"]
    matches = ("separate", "shuffled")
    graphs = (
        n["incidence"] >= 8
        and all(
            n["incidence"] >= summary["novel", m]["incidence"] + 2
            and n["oriented"] > summary["novel", m]["oriented"]
            for m in matches
        )
        and all(
            n["incidence"] > summary["novel", m]["incidence"] for m in ("off", "shift")
        )
        and all(
            a["incidence"] >= summary["all", m]["incidence"] - 5
            and a["full"] >= summary["all", m]["full"] - 2
            for m in ("typed", "separate")
        )
    )
    programs = n["full"] > 0 and all(
        a["full"] >= summary["all", m]["full"] + 5
        and a["incidence"] >= summary["all", m]["incidence"]
        for m in matches
    )
    return {"graph_repeat": int(graphs), "program_repeat": int(programs)}


def changes(tag, sub):
    for m in ALL:
        if m == "coupled":
            continue
        for changed in (0, 1):
            subset = [r for r in sub if r["changed"][m] == changed]
            d = {
                "support": tag,
                "baseline": m,
                "different_named_graph": changed,
                "n": len(subset),
            }
            for a, key in (("coupled", "new"), (m, "base")):
                for k in (
                    "target",
                    "pred",
                    "match",
                    "side",
                    "three",
                    "other_match",
                    "other_hits",
                ):
                    d[key + "_" + k] = sum(int(r["seams"][a][k]) for r in subset)
                for k in ("both", "incidence", "direction", "full"):
                    d[key + "_" + k] = sum(r["scores"][a][k] for r in subset)
            yield d


def tables(rows):
    counts = []
    pairs = []
    details = []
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
        details.extend(changes(tag, sub))
        for left, right in (("coupled", m) for m in ALL if m != "coupled"):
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
    b = summary["all", "typed"]

    q = summary["novel", "typed"]

    if [b["incidence"], b["oriented"], b["exact"], q["incidence"], q["oriented"]] != [
        308,
        296,
        180,
        5,
        4,
    ]:
        raise ValueError("Baseline drift")

    return {
        "contract_counts.csv": counts,
        "contract_pairs.csv": pairs,
        "contract_changes.csv": details,
        "contract_gate.csv": [decision(summary)],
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
