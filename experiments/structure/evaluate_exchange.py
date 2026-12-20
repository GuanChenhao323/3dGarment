"""Generate with exchange-trained models and compare against the archived Typed baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from score_coupled_images import cohort
from seam_fragments import signature
from train_typed_links import pool

from experiments.structure import evaluate_recurring as historic
from experiments.structure import evaluate_walk as base
from experiments.structure import exchanged_training as model
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

DRAW = "fb6b0219a91d8e87173fff9b7ffcbcbfc4211c723ab368198d9ec2feaf0d2354"
GRADE = "b9ad262a525e4c7aa420049f604aad67231bc8c04f0f0f6bcea44e4c13cc1156"
CATALOG = "f05e79519c2e6b52f3e9bf586eb3385075ab2105cbccedc530dcbe36135a7d85"
STUDY = "exchanged_test"
ALL = ("typed", *model.ARMS)
LEVELS = ("incidence", "oriented", "exact", "kind", "direction", "full")


def broad(dec, geometry):
    assignment = encode(geometry)
    if set(assignment).difference(dec.keys):
        raise ValueError("Unknown key")
    out = []
    for i, key in enumerate(dec.keys):
        option = assignment.get(key, ())
        code = int(bool(option)) if len(key) == 1 else len(option)
        a, b = dec.offsets[i : i + 2]
        columns = np.flatnonzero(dec.classes[a:b] == code)
        if len(columns) == 0:
            raise ValueError("Unknown multiplicity")
        out.append(int(dec.codes[a + columns[0]]))
    return tuple(out)


def workspace(features, data, serial, plain, root, paired):
    x, files, meta, _, search = historic.workspace(
        features, data, serial, plain, root, paired
    )
    d = root / model.STUDY
    fits = read(d / "all/done.json")
    old = read(root / historic.model.STUDY / "protocol.json")
    cfg = read(d / "protocol.json")
    if (
        fits["source"] != digest(d / "protocol.json")
        or cfg["protocol"] != old["protocol"]
        or cfg["code"] != digest(Path(model.__file__))
        or cfg["spec"] != digest(model.SPEC)
        or cfg["helpers"] != signature(cfg["helpers"])
        or fits["base"] != model.BASE["all"]
        or fits["exchange"] != digest(d / "all/exchange.json")
    ):
        raise ValueError("Changed training")
    return x, files, meta, fits, search


@torch.no_grad()
def execute(features, data, serial, plain, root, paired, ids):
    x, files, meta, fits, search = workspace(
        features, data, serial, plain, root, paired
    )
    parent = torch.tensor(meta["parent"])
    scores = {}
    for arm in model.ARMS:
        net = model.Slots(x.size(1), [range(n) for n in meta["width"]])
        if not np.array_equal(search.groups[parent.numpy()], net.group.numpy()):
            raise ValueError("Mismatched menus")
        file = root / model.STUDY / "all" / (arm + ".pt")
        entry = fits["fits"][arm]
        if (
            len(entry["loss"]) != 18
            or entry["source"] != fits["source"]
            or digest(file) != entry["weights"]
        ):
            raise ValueError("Weight drift")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        raw = torch.cat([net.net(x[:112]), net.net(x[112:])])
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
        plans = {"typed": old}
        chosen = search.offsets[:-1] + np.asarray(old["picks"])
        outside = {"typed": int(tuple(search.codes[chosen]) not in bank)}
        for arm, (raw, z) in scores.items():
            proposal = search.decode(z[i - 1])["joint"]
            v = attach(search, proposal, meta["bank"], raw[i - 1])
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


def anonymous(dec):
    from collections import defaultdict

    import networkx as nx

    classes = dict(zip(dec.codes, dec.classes, strict=True))

    def graph(row):
        g = nx.MultiGraph()
        for key, item in zip(dec.keys, row, strict=True):
            k = int(classes[item])
            if len(key) == 1 and k:
                g.add_node(key[0])
            if len(key) == 2 and k:
                if not set(key) <= set(g.nodes):
                    raise ValueError("Missing slot")
                for _ in range(k):
                    g.add_edge(*key)
        return g

    def signature(g):
        return tuple(sorted(d for _, d in g.degree))

    index = defaultdict(list)

    def add(row):
        g = graph(row)
        index[signature(g)].append(g)

    def includes(row):
        g = graph(row)
        return any(nx.is_isomorphic(g, h) for h in index[signature(g)])

    return add, includes


def grade(root, paired, refs, pred, ids):
    meta = model.original(root, "all")
    from audit_bundle_counts import vocabulary

    dec = Search(*vocabulary(meta))
    recipe = read(root / model.STUDY / "all/exchange.json")
    new = set(map(tuple, recipe["catalog"]))
    if len(new) != recipe["info"]["new_graphs"]:
        raise ValueError("Catalog drift")
    add, includes = anonymous(dec)
    for vector in new:
        add(vector)
    targets = cohort(paired, refs)
    rows = list(records(paired / "geometry.val.jsonl"))
    if len(rows) != 500:
        raise ValueError("Population drift")
    for r in historic.grade(root, paired, refs, pred, ids):
        j = r["rank"] - 1
        if rows[j]["garment_id"] != targets[j]["garment_id"]:
            raise ValueError("Unpaired geometries")
        c = broad(dec, json.loads(target_of(rows[j])))
        hit = includes(c)
        if c in new and not hit:
            raise ValueError("Invalid membership")
        yield {**r, "exposed": int(c in new), "anon_exposed": int(hit)}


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
                "anon_exposed": sum(r["anon_exposed"] for r in sub),
                "anon_hits": sum(
                    r["anon_exposed"] * r["scores"][m]["incidence"] for r in sub
                ),
                "exposed": sum(r["exposed"] for r in sub),
                "exposed_hits": sum(
                    r["exposed"] * r["scores"][m]["incidence"] for r in sub
                ),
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
            ("transport", "typed"),
            ("transport", "static"),
            ("transport", "permuted"),
            ("static", "typed"),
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
    a = summary["all", "transport"]
    q = summary["novel", "typed"]
    r = summary["novel", "transport"]
    if [b["incidence"], b["oriented"], b["exact"], q["incidence"], q["oriented"]] != [
        308,
        296,
        180,
        5,
        4,
    ]:
        raise ValueError("Baseline drift")
    more = (
        r["incidence"] >= q["incidence"] + 4
        and r["oriented"] >= q["oriented"] + 3
        and all(
            r["incidence"] > summary["novel", k]["incidence"]
            for k in ("static", "permuted")
        )
        and a["incidence"] >= b["incidence"] - 5
        and a["full"] >= b["full"] - 2
    )
    return {
        "exchanged_counts.csv": counts,
        "exchanged_pairs.csv": pairs,
        "exchanged_reach.csv": reach,
        "exchanged_gate.csv": [{"repeat": int(more)}],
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
        "historic": digest(Path(historic.__file__)),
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
                "geometry": digest(paired / "geometry.val.jsonl"),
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
