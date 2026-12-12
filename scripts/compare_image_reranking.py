"""Compare the same images before/after partner reassignment. Do not assume the same seam map."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_coupled_images import load
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

METRICS = (
    "exact",
    "complete",
    "t2",
    "directed",
    "t1_fail",
    "stable_cut",
    "post_complete",
    "iou_ppm",
    "f1_ppm",
)


def compare(a, b, unseen):
    out = []
    for subset, mask in (
        ("total", np.ones_like(unseen)),
        ("seen", ~unseen),
        ("unseen", unseen),
    ):
        if not mask.any():
            continue
        for mode, m in a:

            def matrix(data, mode=mode, m=m, mask=mask):
                return np.array(
                    [[r[k] for k in METRICS] for r in data[mode, m]], dtype=float
                )[mask]

            left, right = matrix(a), matrix(b)
            delta = (right - left) / np.array(
                [1e6 if k.endswith("_ppm") else 1 for k in METRICS]
            )
            limits = interval(delta)
            for j, k in enumerate(METRICS):
                col = delta[:, j]
                mu, lo, hi = limits[j]

                def scale(values, k=k):
                    return (
                        round(values.mean())
                        if k.endswith("_ppm")
                        else int(values.sum())
                    )

                out.append(
                    {
                        "support": subset,
                        "mode": mode,
                        "method": m,
                        "metric": k,
                        "n": len(col),
                        "baseline": scale(left[:, j]),
                        "reranked": scale(right[:, j]),
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": mu,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return out


def run(old, score, structure, shape, new, out, pilot):
    a, u = load(old, score, structure, shape, pilot)
    b, v = load(new / "old", new / "score", new / "structure", new / "shape", pilot)
    file = "pilot.csv" if pilot else "scores.csv"
    fp = read(new / "graphs/protocol.json")
    if (
        not np.array_equal(u, v)
        or read(score / "protocol.json")["paired"]
        != read(new / "score/protocol.json")["paired"]
        or read(structure / "protocol.json")["plans"] != fp["original"]
        or read(new / "structure/protocol.json")["plans"]
        != digest(new / "graphs/protocol.json")
    ):
        raise ValueError("Not a paired intervention")
    same = {r["rank"] for r in read(new / "reused_final.json")["cases"]}
    for data, folder in [(a, structure), (b, new / "structure")]:
        metadata = [r for r in rows(folder / "rows.csv") if r["method"] == "joint"]
        for group in data.values():
            for i, r in enumerate(group):
                r["exact"] = int(metadata[i]["exact"])
    for i in range(len(u)):
        if i + 1 in same and any(a[k][i] != b[k][i] for k in a):
            raise ValueError("Identical inputs produced different scores")
    table = compare(a, b, u)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "same": len(same),
            "sources": [
                digest(d / f)
                for d, f in (
                    (old, "scores.csv"),
                    (score, file),
                    (shape, file),
                    (structure, "rows.csv"),
                    (new / "old", "scores.csv"),
                    (new / "score", file),
                    (new / "shape", file),
                    (new / "structure", "rows.csv"),
                )
            ],
        },
    )
    write(out / "contrasts.csv", table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "score", "structure", "shape", "new", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
