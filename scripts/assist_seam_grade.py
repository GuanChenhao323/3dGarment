"""Optional reverse-order workers for the sealed 500-design seam trade grader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_seam_trade import evaluate
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature


def far(out, i):
    return (
        i > 24
        and not (out / f"case_{i - 16:03d}.json").exists()
        and not (out / "all/done.json").exists()
    )


def publish(path, value):
    # Only link a fully written, immutable row. A competing result must agree.
    with TemporaryDirectory(dir=path.parent) as folder:
        buf = Path(folder) / path.name
        record_json(buf, value)
        try:
            path.hardlink_to(buf)
        except FileExistsError:
            if digest(path) != digest(buf):
                raise ValueError("Conflicting result")


def compute(args):
    return evaluate(*args)


def run(paired, refs, base, baseline, src, score, audit, pred, out, workers):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, sf = inputs(src, "all", "predict_gather_contrast")
    sm, cf = inputs(score, "all", "grade_gather_contrast")
    am, af = inputs(audit, "all", "audit_contrast_transfer")
    pm, pf = inputs(pred, "all", "redistribute_seam_error")
    cfg = read(out / "protocol.json")
    stamp = digest(out / "protocol.json")
    if (
        not sm["pred"] == pm["pred"] == digest(src / "protocol.json")
        or sm["refs"] != digest(refs)
        or sm["baseline"] != digest(baseline / "all/done.json")
        or am["grade"] != digest(score / "protocol.json")
        or len(pf) != 500
        or cfg["code"] != digest(Path(__file__).with_name("grade_seam_trade.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["pred"] != digest(pred / "protocol.json")
        or cfg["audit"] != digest(audit / "protocol.json")
        or read(out / "input_all.json")
        != {
            "source": stamp,
            "input": digest(pred / "all/done.json"),
            "audit": digest(audit / "all/done.json"),
        }
    ):
        raise ValueError("Wrong frozen split")
    examples = cohort(paired, refs)
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for high in range(500, 24, -workers):
            if not far(out, high):
                break
            batch = []
            for i in range(high, max(high - workers, 24), -1):
                path = out / f"case_{i:03d}.json"
                if path.exists():
                    continue
                key = path.name
                d, old, s, c, a, v = [
                    checked(root, seal, i)
                    for root, seal in (
                        (base, bf),
                        (baseline, gf),
                        (src, sf),
                        (score, cf),
                        (audit, af),
                        (pred, pf),
                    )
                ]
                if (
                    not old["input"] == s["base"] == v["base"] == bf[key]
                    or not c["input"] == v["input"] == sf[key]
                    or a["input"] != cf[key]
                ):
                    raise ValueError("Unpaired")
                meta = {
                    "rank": i,
                    "source": stamp,
                    "input": pf[key],
                    "unseen": c["unseen"],
                    "other": c["other"],
                    "audit": af[key],
                }
                batch.append((path, meta, (examples[i - 1], d, old, s, c, a, v)))
            for (path, meta, _), arms in zip(
                batch, pool.map(compute, [t[2] for t in batch]), strict=True
            ):
                if not far(out, meta["rank"]):
                    break
                publish(path, {**meta, "arms": arms})
                n += 1
                if n % 50 == 0:
                    print(n, flush=True)
    print("prepared", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "base",
        "baseline",
        "src",
        "score",
        "audit",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
