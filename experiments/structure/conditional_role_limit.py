"""Reference-selected sewn structures with frozen per-image local role offers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import MAX_LIVE
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from ordered_dictionary import Library, solve
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_recurring as ev
from experiments.structure import recurring_structures as model
from sewable.gen.stitch_program import compact

LIMIT = "1a6009dba1242b9c58d181f02d3a28ecb1125570217c541c61823ba5f4773173"
SPEC = Path("docs/conditional-role-limit.md")
STUDY = "conditional_role_limit"
NAMES = (*ev.ALL, "frequency", "shifted")
METRICS = ("signed", "kind", "direction", "full")


def restrict(bank, z, k):
    if k not in (1, 2) or z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Invalid offers")
    j = 0
    result = []
    for entries in bank:
        n = len(entries)
        ids = np.argsort(-z[j : j + n], kind="stable")[:k]
        result.append([entries[i] for i in ids])
        j += max(1, n)
    if j != len(z):
        raise ValueError("Incorrect logit count")
    return result


@torch.no_grad()
def logits(root, x, meta, fits):
    scores = {}
    for arm in ev.ALL:
        net = model.Slots(x.size(1), [range(n) for n in meta["width"]])
        if arm == "typed":
            path = root / "typed_fit/all/typed.pt"
            h = meta["fits"]["typed"]["hash"]
        else:
            path = root / model.STUDY / "all" / (arm + ".pt")
            h = fits["fits"][arm]["weights"]
        if digest(path) != h:
            raise ValueError("Changed weights")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        if arm != "typed":
            z = model.Share(*model.membership(meta, arm))(z)
        scores[arm] = z.numpy()
    scores["shifted"] = np.roll(scores["directed"], 250, axis=0)
    freq = np.array(
        [f for items in meta["bank"] for f in ([v[2] for v in items] or [0])],
        dtype=float,
    )
    scores["frequency"] = np.broadcast_to(freq, scores["typed"].shape)
    return scores


def evaluate(bank, dec, scores, plans, marks, target, limit):
    truth = rings(target, False), rings(target, True)
    choices = {}
    for name, z in scores.items():
        b = restrict(bank, z, 1)
        choices[name] = b
        if name in ev.ALL:
            p = plans[name]
            if "actions" in p:
                raw = {"actions": p["actions"], "picks": p["picks"]}
                check = attach(dec, raw, b, np.zeros(len(b)))
                if json.loads(compact(check["operations"])) != p["operations"]:
                    raise ValueError("Different blind attachment")
        choices[name + "_two"] = restrict(bank, z, 2)
    choices["all"] = bank
    result = {
        key: solve(Library(dec, b), target, truth, "sewn") for key, b in choices.items()
    }
    # The archived witness stores each (column, vector) tuple as a JSON array.
    if json.loads(compact(result["all"])) != limit:
        raise ValueError("Different full dictionary witness")
    for name in scores:
        a = result[name]["level"]
        b = result[name + "_two"]["level"]
        blind = (
            sum(marks[name][k] for k in ("oriented", "kind", "direction", "full"))
            if name in ev.ALL
            else 0
        )
        levels = [blind, a, b, limit["level"]]
        resolved = [i for i in levels if i >= 0]
        if resolved != sorted(resolved):
            raise ValueError("Non-nested coverage")
    return result


def tables(rows):
    items = []
    for m in rows[0]["result"]:
        levels = np.array([r["result"][m]["level"] for r in rows])
        items.append(
            {
                "method": m,
                "n": len(rows),
                "unknown": int((levels < 0).sum()),
                **{k: int((levels >= j).sum()) for j, k in enumerate(METRICS, 1)},
                "max_nodes": max(r["result"][m]["nodes"] for r in rows),
            }
        )
    if len(rows) == 42 and [items[-1][k] for k in METRICS] != [42, 39, 39, 3]:
        raise ValueError("Population drift")
    return {"rolelimit_counts.csv": items}


def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = root / ev.STUDY
    old = root / "typed_vocabulary_limit"
    src = {}
    for key, p in (("draw", d / "execute"), ("grade", d / "grade"), ("ceiling", old)):
        ev.base.check(p, "all")
        src[key] = digest(p / "all/done.json")
    if src != {
        "draw": "3b4c8b24942e581aeaf729c332c901f9370235b5865b1adfe927ff07259ce316",
        "grade": "6a3def2ef329150c117b027c36dd5ff78575ddc88216b5958449f0a3bee5d07d",
        "ceiling": LIMIT,
    }:
        raise ValueError("Source drift")
    x, files, meta, fits, dec = ev.workspace(
        features, data, serial, plain, root, paired
    )
    cfg = read(d / "grade/protocol.json")
    if (
        cfg["references"] != digest(refs)
        or cfg["code"] != digest(Path(ev.__file__))
        or cfg["model"] != digest(Path(model.__file__))
        or cfg["fit"] != digest(root / model.STUDY / "all/done.json")
        or cfg["helpers"] != signature(cfg["helpers"])
    ):
        raise ValueError("Inconsistent fit or grade")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": src,
        "helpers": signature(
            (
                "ordered_dictionary",
                "read_bundle_roles",
                "boundary_bundles",
                "audit_ordered_instructions",
                "anonymous_pattern",
            )
        ),
    }
    pred = read(d / "execute/all/done.json")["files"]
    grades = read(d / "grade/all/done.json")["files"]
    prev = read(old / "all/done.json")["files"]
    ids = [i for i in range(1, 501) if checked(d / "grade", grades, i)["novel"]]
    if len(ids) != 42:
        raise ValueError("Changed novel subset")
    scores = logits(root, x, meta, fits)
    truth = cohort(paired, refs)
    out = root / STUDY
    part = "first" if first else "all"
    if first:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    else:
        ev.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Pilot drift")
    if published:
        ev.base.check(out, part)
    saved = {}
    rows = []
    for i in ids[:4] if first else ids:
        name = f"case_{i:03d}.json"
        v = checked(d / "execute", pred, i)
        g = checked(d / "grade", grades, i)
        u = checked(old, prev, i)
        if not u["novel"] or v["input"] != files[name] or g["input"] != pred[name]:
            raise ValueError("Unmatched inputs")
        r = truth[i - 1]
        graph = structure(json.loads(r["geometry_text"]))
        if len(graph[1]) > MAX_LIVE:
            raise ValueError("Need a pointer constraint")
        target = annotated(graph, truth=expected(*reference(r)))
        result = evaluate(
            meta["bank"],
            dec,
            {k: z[i - 1] for k, z in scores.items()},
            v["plans"],
            g["scores"],
            target,
            u["result"]["sewn"],
        )
        row = json.loads(
            compact(
                {
                    "source": digest(out / "protocol.json"),
                    "rank": i,
                    "inputs": [pred[name], grades[name], prev[name]],
                    "result": result,
                }
            )
        )
        if published or not first and i in ids[:4]:
            if read(out / name) != row:
                raise ValueError("Changed witness")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if len(rows) % 10 == 0:
            print("checked", len(rows), flush=True)
    extra = tables(rows) if not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            f.read_bytes() != render(v)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Report drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
