"""Probe auxiliary predictions with reference prefixes and image interventions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_part_aux import restore
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_pair_readout import backbone
from train_part_aux import WEIGHTS, panel_labels, states
from train_position_stream import paired as tensorize

from sewable.gen.train import target_of

TASKS = ("identity", "degree", "first_event")


def load_aux(root, meta, m):
    f = root / (m + ".aux.pt")
    if digest(f) != read(root / (m + ".json"))["aux"]:
        raise ValueError("Changed classifier")
    heads = nn.ModuleList(
        nn.Linear(96, w) for w in (len(meta["names"]), meta["degrees"])
    )
    heads.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    return heads.eval()


def classify(net, heads, m, x, rows):
    h = states(net, x, rows)
    result = {"first_event": net.next_event(h).argmax(-1)}
    for j, w in enumerate(WEIGHTS[m]):
        if w:
            result[TASKS[j]] = heads[j](h).argmax(-1)
    return result


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        for part in row["panels"]:
            groups[tuple(row["tokens"][: part["start"]])].append(part)
    return groups


def count(g, task, m, scope):
    rows = [
        v
        for k, v in g.items()
        if (
            scope == "all"
            or (scope == "first" and not k)
            or (scope == "later" and k)
            or (scope == "ambiguous" and k and len({a["truth"][task] for a in v}) > 1)
        )
    ]
    n = sum(map(len, rows))
    if not n:
        return None
    a = b = unk = 0
    expected = 0.0
    for batch in rows:
        hist = Counter(r["aligned"][m][task] for r in batch)
        for r in batch:
            y = r["truth"][task]
            unk += int(y < 0)
            a += int(y == r["aligned"][m][task])
            b += int(y == r["shifted"][m][task])
            expected += hist[y] / len(batch)
    return {
        "method": m,
        "metric": task,
        "scope": scope,
        "prefixes": len(rows),
        "panels": n,
        "unknown": unk,
        "correct": a,
        "shifted": b,
        "exchange_milli": round(expected * 1000),
    }


def summarize(rows):
    result = []
    g = group_rows(rows)
    for task in TASKS:
        for m in rows[0]["panels"][0]["aligned"]:
            if task not in rows[0]["panels"][0]["aligned"][m]:
                continue
            for scope in ("all", "first", "later", "ambiguous"):
                v = count(g, task, m, scope)
                if v:
                    result.append({"n": len(rows), **v})
    return {"summary.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, paired, probe, root, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets = restore(root, cfg, plain, x, first)
    meta = read(root / "protocol.json")
    aux = {m: load_aux(root, meta, m) for m in nets}
    _, pf = inputs(probe, "all", "probe_panel_order")
    file = paired / "geometry.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["small"]
        or len(x) != 500
        or cfg["paired"] != digest(paired / "paired.json")
        or digest(file) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
    ):
        raise ValueError("Wrong development archive")
    lookup = {k: i for i, k in enumerate(meta["names"])}
    cases = list(records(file))
    if len(cases) != 500:
        raise ValueError("Missing cases")
    n = 8 if first else 500
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_part_aux",
                    "predict_part_aux",
                    "train_position_stream",
                    "train_pair_readout",
                    "audit_stitch_novelty",
                    "draw_port_stream",
                    "direct_gather_mode",
                    "compare_vertex_transfer",
                )
            ),
            "paired": cfg["paired"],
            "fit": digest(root / "done.json"),
            "probe": digest(probe / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for start in range(0, n, 8):
        idx = list(range(start, min(start + 8, n)))
        actions = [checked(probe, pf, i + 1)["actions"]["all"] for i in idx]
        batch = nn.utils.rnn.pad_sequence(
            [tensorize(a)[0] for a in actions], batch_first=True
        )
        outp = {}
        for key, source in (
            ("aligned", idx),
            ("shifted", [(j - 1) % 500 for j in idx]),
        ):
            outp[key] = {
                m: classify(net, aux[m], m, x[source], batch) for m, net in nets.items()
            }
        for j, i in enumerate(idx):
            t = actions[j]
            labels = panel_labels(json.loads(target_of(cases[i])), t)
            row = {"rank": i + 1, "source": stamp, "tokens": t, "panels": []}
            for pos, name, d in labels:
                entry = {
                    "start": pos,
                    "truth": {
                        "identity": lookup.get(name, -1),
                        "degree": d if d < meta["degrees"] else -1,
                        "first_event": t[pos],
                    },
                }
                for key, output in outp.items():
                    entry[key] = {
                        m: {k: int(v[j, pos]) for k, v in pred.items()}
                        for m, pred in output.items()
                    }
                row["panels"].append(entry)
            rows.append(row)
            f = out / f"case_{i + 1:03d}.json"
            record_json(f, row)
            files[f.name] = digest(f)
    if not first and sum(len(r["panels"]) for r in rows) != 5095:
        raise ValueError("Panel count changed")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "probe", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
