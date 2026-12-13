"""Reference-selected restarts at already observed first panels, with equal beam budgets."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, END, FREE, LIMIT, NEXT, OPEN, PAD, START, VOCAB
from beam_anonymous import WIDTH, mask
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N, images, roster
from index_panel_starts import insert
from predict_contact_order import restore, unpack_tree
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from trace_panel_search import edges, partners, survival, unsigned_token
from train_contact_order import ARMS
from train_pair_readout import backbone


def trim(tree, n):
    return {k: trim(v, n - 1) for k, v in tree.items()} if n else {}


def collapse(paths):
    result = {}
    for row in paths:
        insert(result, map(unsigned_token, row))
    return result


def first_options(g):
    mate = partners(g)
    return {tuple(edges(p, n, j, [], mate)) for p, n in g[0].items() for j in range(n)}


@torch.no_grad()
def replay(net, x, forced, limit):
    """Prefix-constrained width-eight expansion. A forced step has a single legal successor."""
    n = len(x)
    if net.training or not 0 < limit <= LIMIT or len(forced) != n:
        raise ValueError("Invalid restart")
    z = n * WIDTH
    img = net.image(x).repeat_interleave(WIDTH, dim=0)
    prev = torch.full((z, 1), START, dtype=torch.long)
    states = torch.zeros(z, 4, dtype=torch.long)
    done = torch.zeros(z, dtype=torch.bool)
    logp = torch.full((n, WIDTH), -torch.inf)
    logp[:, 0] = 0
    memory = None
    paths = [set() for _ in range(n)]
    histories = [() for _ in range(z)]
    for t in range(limit):
        h, memory = net.forward_plan(
            net.features(img, prev, states[:, None, :3]), memory
        )
        scores = net.next_event(h[:, 0]).log_softmax(-1)
        if not torch.isfinite(scores).all():
            raise ValueError("Bad logits")
        scores[done, PAD] = 0
        allowed = mask(states, done)
        if any(t < len(p) for p in forced):
            req = torch.tensor(
                [p[t] if t < len(p) else -1 for p in forced]
            ).repeat_interleave(WIDTH)
            allowed &= (req[:, None] < 0) | (torch.arange(VOCAB) == req[:, None])
        scores.masked_fill_(~allowed, -torch.inf)
        values = logp[:, :, None] + scores.view(n, WIDTH, VOCAB)
        logp, ix = values.flatten(1).topk(WIDTH, dim=1, sorted=True)
        if not torch.isfinite(logp[:, 0]).all():
            raise ValueError("Illegal forced prefix")
        src = (ix // VOCAB + WIDTH * torch.arange(n)[:, None]).flatten()
        action = (ix % VOCAB).flatten()
        action[~torch.isfinite(logp.flatten())] = PAD
        updated = []
        for j, (a, k) in enumerate(zip(action.tolist(), src.tolist(), strict=True)):
            path = histories[k]
            if a != PAD:
                path = path + (a,)
                paths[j // WIDTH].add(path)
            updated.append(path)
        histories = updated
        memory = tuple(v.index_select(1, src) for v in memory)
        states = states[src]
        done = done[src] | (action == END)
        states[:, 0] += action == NEXT
        states[:, 1] += action >= FREE
        states[action == NEXT, 1] = 0
        states[:, 2] += (action >= OPEN) & (action < CLOSE)
        states[:, 2] -= (action >= CLOSE).long()
        states[:, 3] += action >= CLOSE
        prev = action[:, None]
        if (done | ~torch.isfinite(logp.flatten())).all():
            break
    return paths


def assess(g, start, paths):
    fixed = start + (NEXT,)
    compatible = [p for p in paths if p[: len(fixed)] == fixed]
    s = survival(g, collapse(compatible))
    if bool(s["panel1"]) != (fixed in paths):
        raise ValueError("Invalid reference start")
    return [s[k] for k in ("panel1", "edges2", "panel2")]


def evaluate(net, x, targets, trees):
    longest = max(max(t[0].values()) for t in targets)
    paths = replay(net, x, [()] * len(x), longest + 1)
    out = [[] for g in targets]
    requests = []
    for i, (p, g, tree) in enumerate(zip(paths, targets, trees, strict=True)):
        if collapse(p) != trim(tree, longest + 1):
            raise ValueError("Replay differs from archived tree")
        valid = first_options(g)
        starts = [v for v in sorted(p) if tuple(map(unsigned_token, v)) in valid]
        check = survival(g, tree)
        if bool(starts) != bool(check["edges1"]) or any(
            v + (NEXT,) in p for v in starts
        ) != bool(check["panel1"]):
            raise ValueError("Missed a start")
        requests.extend((i, start) for start in starts)
    for lo in range(0, len(requests), 32):
        block = requests[lo : lo + 32]
        idx = [i for i, _ in block]
        cap = max(len(p) + 2 + max(targets[i][0].values()) for i, p in block)
        free, forced = [
            replay(net, x[idx], [p + suffix for i, p in block], cap)
            for suffix in ((), (NEXT,))
        ]
        for (i, p), a, b in zip(block, free, forced, strict=True):
            res = {
                "path": list(p),
                "prior": int(p + (NEXT,) in paths[i]),
                "free": assess(targets[i], p, a),
                "forced": assess(targets[i], p, b),
            }
            if not res["forced"][0]:
                raise ValueError("Missing forced separator")
            out[i].append(res)
    return out


def metrics(rows):
    vals = {
        k: [max((v[k][i] for v in rows), default=0) for i in range(3)]
        for k in ("free", "forced")
    }
    a, b = vals.values()
    return {
        "eligible": int(bool(rows)),
        "starts": len(rows),
        "prior": max((v["prior"] for v in rows), default=0),
        "free1": a[0],
        "forced1": b[0],
        "free_edges": a[1],
        "forced_edges": b[1],
        "free2": a[2],
        "forced2": b[2],
        "gain": int(b[2] > a[2]),
        "loss": int(b[2] < a[2]),
    }


def run(features, data, serial, plain, fit, audit, pred, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, proof = restore(fit, plain, x, cfg, False)
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    cases = roster()
    a, b = [read(d / "protocol.json") for d in (audit, pred)]
    pa, pb = [read(d / "all/done.json") for d in (audit, pred)]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or b["small"]
        or b["fit"] != proof
        or a["source"][1:3] != b["external"]
        or a["paired"] != cfg["paired"]
        or b["paired"] != cfg["paired"]
        or pa["source"] != digest(audit / "protocol.json")
        or pb["source"] != digest(pred / "protocol.json")
        or a["helpers"] != signature(a["helpers"])
        or b["helpers"] != signature(b["helpers"])
    ):
        raise ValueError("Unexpected study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "index_panel_starts",
                    "predict_contact_order",
                    "trace_panel_search",
                    "beam_anonymous",
                )
            ),
            "inputs": [digest(d / "all/done.json") for d in (audit, pred)],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    saved = {}
    all_rows = []
    for arm in ("original", "foreground"):
        for lo in range(0, N if first else N * SAMPLE, N):
            hashes, keep, img = images(cases[lo : lo + N], state, arm == "foreground")
            if len(keep) != N:
                raise ValueError("Missing image")
            targets = []
            blind = []
            for j, h in enumerate(hashes):
                name = f"{arm}_{lo + j + 1:03d}.json"
                if (
                    digest(audit / name) != pa["files"][name]
                    or digest(pred / name) != pb["files"][name]
                ):
                    raise ValueError("Changed input")
                u = read(audit / name)
                v = read(pred / name)
                if u["family"] != cases[lo + j]["family"] or v["image"] != h:
                    raise ValueError("Unpaired")
                targets.append(shape([z[0] for z in u["steps"]]))
                blind.append(v)
            grades = {
                m: evaluate(
                    nets[m], img, targets, [unpack_tree(r[m]["tree"]) for r in blind]
                )
                for m in ARMS
            }
            for j in range(N):
                name = f"{arm}_{lo + j + 1:03d}.json"
                entry = {
                    "source": stamp,
                    "family": cases[lo + j]["family"],
                    "input": arm,
                    "target": pa["files"][name],
                    "pred": pb["files"][name],
                    **{m: grades[m][j] for m in ARMS},
                }
                dest = out / name
                if not first and lo == 0:
                    if digest(dest) != pilot["files"][name] or read(dest) != entry:
                        raise ValueError("Pilot changed")
                else:
                    record_json(dest, entry)
                saved[name] = digest(dest)
                all_rows.append(entry)
            print(arm, lo + N, flush=True)
    table = []
    for s in ("all", *FAMILIES):
        for arm in ("original", "foreground"):
            group = [
                r
                for r in all_rows
                if r["input"] == arm and (s == "all" or s == r["family"])
            ]
            for m in ARMS:
                vals = [metrics(z[m]) for z in group]
                table.append(
                    {
                        "support": s,
                        "input": arm,
                        "method": m,
                        "n": len(vals),
                        **{k: sum(v[k] for v in vals) for k in vals[0]},
                    }
                )
    finish(out, "first" if first else "all", saved, {"restarts.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "data", "serial", "plain", "fit", "audit", "pred", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
