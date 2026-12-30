"""Re-evaluate joint success with 1 mm panel spacing on all three fixed pipelines."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import panel_phase_check as phase

STUDY = "panel_resolution_check"
SPEC = Path("docs/panel-resolution-check.md")
prev = phase.prev
store = prev.store
screen = prev.screen
ARCHIVES = {
    **phase.ARCHIVES,
    phase.STUDY: "d591897860b03a6b5bb91f748cda99972276eb8b717c4fe4f9bb2c74e4d7b737",
    "corner_draw": prev.ARCHIVES["corner_draw"],
}
REASONS = ("cut", "own", "count", "reuse", "replay")
METRICS = ("official", "one_mm", "both")


def reason(z, n, m, cached):
    if z["t1_fail"]:
        return "cut"
    if not z["self_pass"]:
        return "own"
    if n != m:
        return "count"
    return "reuse" if cached else "replay"


def evaluate(items, sig, ref, i):
    old, projected, replay, corner = items
    if (
        old["input"]["corner_draw"] != sig["corner_draw"]
        or any(replay["input"][k] != sig[k] for k in phase.ARCHIVES)
        or not old["selected"]
    ):
        raise ValueError("Different inputs")
    z = {**projected["entries"], "coupled": prev.draw.entry(corner, "coupled_image")}
    truth = phase.audit.reference(ref)
    targets = {}
    result = {}
    for m, d in z.items():
        hist = old["scores"][m]["final"]
        obj = d["drawing"]["geometry"]
        if d["solutions"]["image"]["status"] != "ok" or not hist["valid"]:
            raise ValueError("Unexpected rejection")
        cached = m in phase.ARMS and replay["selected"]
        mode = reason(hist, len(obj["stitches"]), len(truth[0].stitches), cached)
        check = None
        if mode == "replay":
            if not targets:
                targets["one_mm"] = phase.panels(truth[0], "one_mm")
                if i <= 8:
                    targets["official"] = phase.panels(truth[0], "official")
            graded = phase.replay(d, truth, targets)
            if i <= 8 and any(graded["official"][k] != hist[k] for k in phase.FIELDS):
                raise ValueError("Pilot drift")
            check = graded["one_mm"]
        elif mode == "reuse":
            check = replay["results"][m]["one_mm"]
        elif hist["joint"] or (cached and replay["results"][m]["one_mm"]["joint"]):
            raise ValueError("Invalid exclusion")
        if check is not None and any(
            check[k] != hist[k] for k in ("t1_fail", "self_pass")
        ):
            raise ValueError("Changed invariant")
        a = hist["joint"]
        b = check["joint"] if check else 0
        result[m] = {
            "reason": mode,
            "official": a,
            "one_mm": b,
            "both": a * b,
            "check": check,
        }
    return {**{k: old[k] for k in ("group", "unseen", "novel")}, "scores": result}


def tables(rows):
    counts = []
    pairs = []
    for g, n in screen.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for m in screen.MODES:
            vals = [r["scores"][m] for r in seq]
            s = {k: sum(v[k] for v in vals) for k in METRICS}
            counts.append(
                {
                    "group": g,
                    "arm": m,
                    "n": n,
                    **s,
                    "gain": s["one_mm"] - s["both"],
                    "loss": s["official"] - s["both"],
                    **{k: sum(r["reason"] == k for r in vals) for k in REASONS},
                }
            )
        for a, b in screen.CONTRASTS:
            diff = [
                [r["scores"][a][k] - r["scores"][b][k] for k in METRICS] for r in seq
            ]
            for j, t in enumerate(screen.intervals(seq, METRICS, diff)):
                pairs.append(
                    {
                        "group": g,
                        "arm": a,
                        "control": b,
                        **t,
                        "kept_gain": sum(d[0] == d[j] == 1 for d in diff),
                        "kept_loss": sum(d[0] == d[j] == -1 for d in diff),
                    }
                )
    return {"panel_resolution.csv": counts, "panel_resolution_pairs.csv": pairs}


def run(root, paired, refs, full, published):
    cfg = read(root / phase.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(phase.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Cohort drift")
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(m.__file__))
            for m in (phase, prev, screen, phase.metrics, store)
        ],
    }
    pop = store.old.cohort(paired, refs)
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], i),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
