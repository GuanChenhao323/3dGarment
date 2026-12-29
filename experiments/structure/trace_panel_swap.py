"""Cross panel assignments and outline sources at each gain or loss of complete matching."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import screen_panel_swap as screen
from experiments.structure.feedback_trace import parsed
from sewable.eval.metrics import match_panels
from sewable.eval.sewability import intent_transfer

STUDY = "panel_swap_trace"
SPEC = Path("docs/panel-swap-trace.md")
store = screen.store
draw = screen.draw
loss = draw.train.swap
KINDS = ("panel_only", "edge_only", "either", "both_needed", "rejected")


def classify(panel, edge):
    if panel:
        return "either" if edge else "panel_only"
    return "edge_only" if edge else "both_needed"


def transposition(a, b):
    if set(a) != set(b):
        return ()
    keys = tuple(sorted(k for k in a if a[k] != b[k]))
    if len(keys) != 2:
        return ()
    i, j = keys
    return keys if a[i] == b[j] and a[j] == b[i] else ()


def descriptors(p, keys):
    rows = [torch.as_tensor(p.panels[x].vertices, dtype=torch.double) for x in keys]
    y = torch.cat(rows)
    top = loss.feedback.base.topology(
        [len(x) for x in rows], torch.empty((0, 2), dtype=torch.long), len(y)
    )
    return loss.support(y, top)


def contrast(w, l, target):
    def gap(z):
        return float((z - target.flip(0)).abs().mean() - (z - target).abs().mean())

    a, b = gap(w), gap(l)
    return {
        "excluded": int(float((target[0] - target[1]).abs().mean()) < 1.0),
        "prefer_win": int(a > 1e-8),
        "prefer_loss": int(b < -1e-8),
        "gaps": [a, b],
    }


def explain(w, l, ref, scores):
    gt, truth = ref
    mp = [match_panels(x, gt) for x in (w, l)]

    def matched(p, j):
        _, info = intent_transfer(p, gt, truth, matching=mp[j])
        n = info["n_gt_match"]
        return n, int(n == len(gt.stitches) == len(p.stitches) > 0)

    if set(w.panels) != set(l.panels) or len(w.stitches) != len(l.stitches):
        raise ValueError("Graph changed")
    for j, p in enumerate((w, l)):
        if matched(p, j) != (scores[j]["matched"], 1 - j):
            raise ValueError("Replayed assignment differs")
    panel = matched(l, 0)
    edge = matched(w, 1)
    maps = [{u: v for u, v, _ in m["pairs"]} for m in mp]
    pair = transposition(*maps)
    result = {"kind": classify(panel[1], edge[1]), "panel": panel, "edge": edge}
    if pair:
        target = descriptors(gt, [maps[0][x] for x in pair])
        result["proxy"] = contrast(descriptors(w, pair), descriptors(l, pair), target)
    return result


def evaluate(i, items, sig, ref):
    pre, row, old = items
    if (
        pre["input"][draw.STUDY] != sig[draw.STUDY]
        or pre["input"]["corner_draw"] != sig["corner_draw"]
        or row["input"]["corner_draw"] != sig["corner_draw"]
    ):
        raise ValueError("Different drawings")
    scores = pre["scores"]
    cases = []
    designs = {
        "coupled": draw.entry(old, "coupled_image")["drawing"],
        **{k: v["drawing"] for k, v in row["drawings"].items()},
    }
    cache = {}
    gt = None
    for a, b in screen.CONTRASTS:
        if scores[a]["complete"] == scores[b]["complete"]:
            continue
        w, l = (a, b) if scores[a]["complete"] else (b, a)
        if not scores[l]["valid"]:
            info = {"kind": "rejected"}
        else:
            if gt is None:
                gt = screen.audit.reference(ref)
            for k in (w, l):
                if k not in cache:
                    cache[k] = parsed(designs[k]["geometry"])
            info = explain(cache[w], cache[l], gt, [scores[w], scores[l]])
        cases.append(
            {"arm": a, "control": b, "event": "gain" if w == a else "loss", **info}
        )
    return {"cases": cases}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Population")
    totals = []
    for a, b in screen.CONTRASTS:
        for name in ("gain", "loss"):
            items = [
                z
                for r in rows
                for z in r["cases"]
                if (z["arm"], z["control"], z["event"]) == (a, b, name)
            ]
            cnt = Counter(r["kind"] for r in items)
            q = [r["proxy"] for r in items if "proxy" in r]
            totals.append(
                {
                    "arm": a,
                    "control": b,
                    "event": name,
                    "n": len(items),
                    **{k: cnt[k] for k in KINDS},
                    "swaps": len(q),
                    "excluded": sum(z["excluded"] for z in q),
                    "win": sum(z["prefer_win"] for z in q),
                    "loss": sum(z["prefer_loss"] for z in q),
                    "agree": sum(z["prefer_win"] * z["prefer_loss"] for z in q),
                    "eligible_agree": sum(
                        z["prefer_win"] * z["prefer_loss"] * (1 - z["excluded"])
                        for z in q
                    ),
                }
            )
    return {"panel_swap_trace.csv": totals}


def run(root, paired, refs, archive, full, published):
    torch.set_num_threads(1)
    cfg = read(root / screen.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(screen.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Wrong screen")
    tag = {
        "archives": {
            screen.STUDY: archive,
            draw.STUDY: cfg["archives"][draw.STUDY],
            "corner_draw": draw.ARCHIVES["corner_draw"],
        },
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [digest(Path(m.__file__)) for m in (loss, screen, draw)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
