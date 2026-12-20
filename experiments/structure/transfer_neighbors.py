"""Cross frozen single-stitch decoders with the archived Coupled graph."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import assist_join_counts as aid
from experiments.structure import decode_neighbors as dec
from experiments.structure import evaluate_walk as base
from experiments.structure import execute_join_counts as draw
from experiments.structure import execute_neighbors as execute
from experiments.structure import sewn_neighbors as model
from experiments.structure.execute_neighbors import FIT, PREV, check
from sewable.gen.stitch_program import compact

STUDY = "neighbor_transfer"
SPEC = Path("docs/neighbor-transfer.md")
BLIND = "d5ab24fe65fa415397ec760aac6a709d2ff79af045133864c840cd22f27e88fc"
GRADE = "f7fe0b96e94d90fd79a61afa5fcf0a85f85c2efd8b9eae9e7ff5fa8ee0ddfff4"
ARMS = ("original", "coupled", "base", "neighbor")


def key(p):
    return aid.compare(named(p))[:3]


@torch.no_grad()
def generate(features, data, serial, plain, root, paired, ids):
    x, files, _meta, fits, _ = draw.prev.workspace(
        features, data, serial, plain, root, paired
    )
    a = model.vocabulary(root)
    path = root / model.STUDY
    rec = read(path / "all/done.json")
    if (
        digest(path / "all/done.json") != FIT
        or digest(path / "all/table.json") != rec["table"]
        or rec["source"] != digest(path / "protocol.json")
        or read(path / "protocol.json")["code"] != digest(Path(model.__file__))
    ):
        raise ValueError("Changed transition prior")
    prior = dec.Prior(a, read(path / "all/table.json"))
    state, z = draw.load_model(
        draw.atom.Edges(x.size(1), a),
        root / draw.atom.STUDY / "all/free.pt",
        fits["fits"]["free"]["weights"],
        x,
    )
    links = a.scores(z)[0].numpy().astype(float)
    archive = root / draw.STUDY / "execute"
    old = check(archive, PREV)

    cached = root / execute.STUDY / "execute"
    neighbors = check(cached, BLIND)
    for i in ids:
        e = checked(archive, old, i)
        priorrow = checked(cached, neighbors, i)
        if e["input"] != files[f"case_{i:03d}.json"] or priorrow["input"] != e["input"]:
            raise ValueError("Input mismatch")
        p = e["plans"]["coupled"]
        same = key(p) == key(e["plans"]["predicted"])
        if same:
            plans = {
                "base": e["plans"]["predicted"],
                "neighbor": priorrow["plans"]["neighbor"],
            }
        else:
            j = i - 1
            problem = dec.Problem(prior, named(p), state[j].numpy(), links[j])
            initial = problem.solve("base")
            plans = {
                "base": initial,
                "neighbor": problem.solve(
                    "neighbor", initial if "raw" in initial else None
                ),
            }
            for v in plans.values():
                if "actions" in v:
                    v.update(
                        draw.old.attach(
                            a,
                            v.pop("choice"),
                            v["actions"],
                            v["ids"],
                            z[j].numpy(),
                            False,
                        )
                    )
        for v in plans.values():
            if "actions" in v and key(v) != key(p):
                raise ValueError("Graph changed")
        yield {"rank": i, "input": e["input"], "same": int(same), "plans": plans}


def grade(root, paired, refs, pred, ids):
    files = read(pred / "all/done.json")["files"]
    prev = root / execute.STUDY / "grade"
    archived = check(prev, GRADE)
    if read(prev / "protocol.json")["refs"] != digest(refs):
        raise ValueError("Different evidence")
    old = root / draw.STUDY / "execute"
    proposals = check(old, PREV)
    truth = cohort(paired, refs)
    for i in ids:
        row = checked(pred, files, i)
        before = checked(prev, archived, i)
        e = checked(old, proposals, i)
        if e["input"] != row["input"]:
            raise ValueError("Not paired")
        t = truth[i - 1]
        target = structure(json.loads(t["geometry_text"]))
        ordered = rings(annotated(target, truth=expected(*reference(t))), True)
        previous = before["scores"]["image"]
        scores = {"original": previous["neighbor"], "coupled": previous["coupled"]}
        for m, p in row["plans"].items():
            s = aid.score(p, target, ordered, e["plans"]["typed"]["actions"])
            if s["valid"] and s["incidence"] != scores["coupled"]["incidence"]:
                raise ValueError("Incidence drift")
            if (
                row["same"]
                and s != previous["neighbor" if m == "neighbor" else "predicted"]
            ):
                raise ValueError("Cache drift")
            scores[m] = s
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            "same": row["same"],
            "scores": scores,
            **{k: before[k] for k in ("novel", "unseen", "group")},
        }


def decision(s):
    return {
        "promote": int(
            all(
                s[t, "neighbor"][k] >= s[t, "coupled"][k]
                for t in ("all", "novel")
                for k in ("oriented", "full")
            )
            and any(
                s["all", "neighbor"][k] >= s["all", "coupled"][k] + 5
                for k in ("oriented", "full")
            )
        )
    }


def tables(rows):
    summary = {}
    pairs = []
    routes = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing inputs")
        vals = {}
        for m in ARMS:
            records = [r["scores"][m] for r in sub]
            summary[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                "reuse": sum(r["same"] for r in sub),
                **aid.grade.totals(records),
            }
            vals[m] = np.array([[r[k] for k in aid.LEVELS] for r in records])
        for m in ARMS[:-1]:
            diff = vals["neighbor"] - vals[m]
            for k, col, ci in zip(
                aid.LEVELS,
                diff.T,
                cluster([r["group"] for r in sub], diff),
                strict=True,
            ):
                pairs.append(
                    {
                        "support": tag,
                        "baseline": m,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            q: ci[q]
                            for q in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
        for old, new in ((0, 0), (0, 1), (1, 0), (1, 1)):
            cases = [
                r["scores"]
                for r in sub
                if (
                    r["scores"]["original"]["incidence"],
                    r["scores"]["coupled"]["incidence"],
                )
                == (old, new)
            ]
            for k in ("oriented", "full"):
                d = [s["neighbor"][k] - s["original"][k] for s in cases]
                routes.append(
                    {
                        "support": tag,
                        "old": old,
                        "new": new,
                        "metric": k,
                        "n": len(d),
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
    return {
        "transfer_neighbors.csv": list(summary.values()),
        "transfer_neighbor_pairs.csv": pairs,
        "transfer_neighbor_routes.csv": routes,
        "transfer_neighbor_gate.csv": [decision(summary)],
    }


def run(features, data, serial, plain, root, paired, first, published, refs):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if first and published:
        raise ValueError("Invalid replay")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    stage = "grade" if refs else "execute"
    out = root / STUDY / stage
    out.mkdir(parents=True, exist_ok=True)
    if read(root / execute.STUDY / "execute/protocol.json") != execute.protocol(paired):
        raise ValueError("Changed decoder")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": execute.protocol(paired),
        "receipt": BLIND,
    }
    if refs:
        pred = root / STUDY / "execute"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Unsealed output")
        stamp.update(
            {
                "refs": digest(refs),
                "pred": digest(pred / "all/done.json"),
                "control": GRADE,
            }
        )
        stream = grade(root, paired, refs, pred, ids)
    else:
        stream = generate(features, data, serial, plain, root, paired, ids)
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
    p.add_argument("--refs", type=Path)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
