"""Decode selected opening-bit beams with the frozen vector and amount networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN, START, context, plan
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_part_aux import restore
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from probe_vertex_amount import replace_ratio
from seam_fragments import signature
from train_opening_bits import VARIANTS
from train_pair_readout import backbone, encode
from train_panel_vectors import load
from train_stitch_vertex import combine, features, links

ARMS = ("plain", "restored", "canonical", "typed", "flag", "swap")


def selected(b):
    if choices(b["beam"]) != b["picks"]:
        raise ValueError("Bad ranking")
    j = b["picks"]["mean"]
    if j is None:
        return None
    a = b["beam"][j]
    return a.get("code", a["actions"])


@torch.no_grad()
def fill(net, images, paths):
    # Restore storage order causally. The GRU never sees a gold or generated order bit.
    if len(paths) != len(images) or net.training:
        raise ValueError("Unexpected inputs")
    n = len(paths)
    clean = [canonical(t) if t else [] for t in paths]
    if not any(clean):
        return paths
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(t, dtype=torch.long) for t in clean], batch_first=True
    )
    states = torch.nn.utils.rnn.pad_sequence(
        [
            torch.tensor(context(t) if t else [], dtype=torch.long).reshape(-1, 4)
            for t in clean
        ],
        batch_first=True,
    )
    img = net.image(images)
    prev = torch.full((n, 1), START, dtype=torch.long)
    mem = None
    for j in range(tokens.size(1)):
        h, mem = net.forward_plan(
            net.features(img, prev, states[:, j : j + 1, :3]), mem
        )
        logits = net.next_event(h[:, 0])
        if not torch.isfinite(logits).all():
            raise ValueError("Bad storage scores")
        now = tokens[:, j]
        idx = torch.where((now >= OPEN) & (now < CLOSE))[0]
        now[idx] += 2 * (logits[idx, now[idx] + 2] > logits[idx, now[idx]]).long()
        prev = now[:, None]
    result = [
        row[: len(t)] if t else None
        for row, t in zip(tokens.tolist(), clean, strict=True)
    ]
    if any(canonical(a or []) != b for a, b in zip(result, clean, strict=True)):
        raise ValueError("Graph changed")
    return result


def flags(t, code):
    if canonical(t) != canonical(code):
        raise ValueError("Mismatched path")
    return [(code[i] - OPEN) // 2 for i in plan(t)[2]]


def forced(net, x, classifier, layer, tokens, code, rules):
    if not rules:
        return []
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (base, sides), logits, mask = features(h[0], k[0], v[0], tokens, classifier)
    prog = logits["program"]
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    _, _, amount = layer(combine(base, sides, "paired"), edges, prog, False)
    scores = prog.clone()
    scores[:, 8:] = amount
    both = replace_ratio(
        [["gather", side, 1.1] for side in prog[:, 3:5].argmax(1).tolist()],
        scores.numpy(),
    )
    if any(c and c != b for c, b in zip(rules, both, strict=True)):
        raise ValueError("Different frozen donor")
    return [v if f else 0 for v, f in zip(both, flags(tokens, code), strict=True)]


def project(task):
    f, meta, entries = task
    if not f.exists():
        steps = {
            m: solve(d["drawing"], {"independent": d["rules"]})["independent"]
            for m, d in entries.items()
        }
        record_json(f, {**meta, "entries": entries, "steps": steps})
    x = read(f)
    if (
        any(x[k] != v for k, v in meta.items())
        or entries != x["entries"]
        or set(entries) != set(x["steps"])
    ):
        raise ValueError("Stale drawing")
    return f.name, digest(f)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    folder,
    prior,
    pred,
    base,
    out,
    first,
    workers,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = receivers(fit, cfg, plain, relations, False)
    vec, short = load(folder, cfg, plain, relations, fit)
    classifier = heads(relations, plain, cfg)
    pm, pf = inputs(pred, "all", "predict_opening_bits")
    bm, bf = inputs(base, "all", "draw_panel_vectors")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or short
        or pm["small"]
        or bm["small"]
        or not cfg["paired"] == pm["paired"] == bm["paired"]
        or bm["fit"] != digest(folder / "done.json")
    ):
        raise ValueError("Changed inputs")
    control = restore(prior, cfg, plain, x, False)["plain"]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **bm["helpers"],
                **signature(
                    (
                        "predict_opening_bits",
                        "draw_prefix_beam",
                        "draw_panel_vectors",
                        "train_panel_vectors",
                        "predict_receiver",
                    )
                ),
            },
            "prior": digest(prior / "done.json"),
            "fit": digest(fit / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "base": digest(base / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    n = 8 if first else 500

    for start in range(0, n, 8):
        modes = ("plain", *VARIANTS)
        ids = list(range(start + 1, min(start + 8, n) + 1))
        batch = [checked(pred, pf, i) for i in ids]
        seq = [selected(b[m]) for b in batch for m in modes]
        restored = fill(
            control,
            x[start : start + len(ids)].repeat_interleave(len(modes), dim=0),
            seq,
        )
        for j, (i, b) in enumerate(zip(ids, batch, strict=True)):
            f = out / f"case_{i:03d}.json"
            old = checked(base, bf, i)
            if b["input"] != old["path"]:
                raise ValueError("Path mismatch")
            use = {"plain": "plain"}
            paths = {"plain": selected(b["plain"])}
            entries = {}
            img = x[i - 1 : i]
            store = {}
            for m, t in zip(
                ("restored", *VARIANTS), restored[3 * j : 3 * j + 3], strict=True
            ):
                paths[m] = t
                use[m] = next((k for k in ("plain", *entries) if paths[k] == t), m)
                key = tuple(t or [])
                if key not in store:
                    raw = render_choice(
                        net, img, classifier, layers["independent"], t, i, 1.1
                    )
                    rules = raw["rules"].get("independent", [])
                    ds = proposals(net, img, t, vec, classifier, raw["drawing"], rules)[
                        "late"
                    ]
                    store[key] = raw, rules, ds
                raw, rules, ds = store[key]
                if use[m] == "plain" and (
                    old["rules"] != rules or ds != old["drafts"]["late"]
                ):
                    raise ValueError("Failed Plain replay")
                if use[m] == m:
                    entries[m] = {"rules": rules, "drawing": ds["drawing"]}
            # Two interventions: solve the exact same Late drawing, or also change its closure.
            new = forced(
                net,
                img,
                classifier,
                layers["independent"],
                t,
                selected(b["typed"]),
                rules,
            )
            if new == rules:
                use["flag"] = use["swap"] = use["typed"]
            else:
                d = proposals(net, img, t, vec, classifier, raw["drawing"], new)["late"]
                if d["vectors"] != ds["vectors"]:
                    raise ValueError("Different pre-closure vectors")
                entries["swap"] = {"rules": new, "drawing": ds["drawing"]}
                use["swap"] = "swap"
                use["flag"] = "swap" if d["drawing"] == ds["drawing"] else "flag"
                if use["flag"] == "flag":
                    entries["flag"] = {"rules": new, "drawing": d["drawing"]}
            meta = {
                "rank": i,
                "source": stamp,
                "input": pf[f.name],
                "base": bf[f.name],
                "use": use,
                "paths": paths,
                "on": sum(bool(a) and not b for a, b in zip(new, rules, strict=True)),
                "off": sum(bool(b) and not a for a, b in zip(new, rules, strict=True)),
            }
            tasks.append((f, meta, entries))
        if len(tasks) % 80 == 0:
            print("drawn", len(tasks), flush=True)
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(project, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "folder",
        "prior",
        "pred",
        "base",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
