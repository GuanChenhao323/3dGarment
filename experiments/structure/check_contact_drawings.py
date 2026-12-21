"""Rebuild published whole-design comparisons and decompose the rejection penalty."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from draw_port_stream import checked
from predict_stitch_program import digest, read

from experiments.structure import grade_contact_drawings as replay

FULL = "e2a5c956d1ef7b30a7eddbf123293bbe1a851f034a58813f971db528e79a7ad0"
REPORT = Path("reports/contact_generation_effects.csv")


def validated(root, paired, refs):
    folder = root / replay.study.STUDY / "geometry"
    receipt = replay.study.previous.verify(folder, FULL)
    protocol = folder / "protocol.json"
    if read(protocol) != replay.protocol(paired, refs):
        raise ValueError("Input configuration changed")
    source = digest(protocol)
    drawings, labels, old, added = replay.archives(root, paired, refs)
    for i in range(1, 501):
        key = f"case_{i:03d}.json"
        a = checked(*receipt, i)
        g = checked(*labels, i)
        d = checked(*drawings, i)
        b = checked(*added, i)
        owner = b["owners"]["partners"]
        previous = {**checked(*old, i)["scores"], **b["scores"]}[owner]
        if (
            a["source"] != source
            or a["rank"] != i
            or a["input"] != drawings[1][key]
            or a["grade"] != labels[1][key]
            or a["discrete"] != g["scores"]
            or d["input"] != g["input"]
            or any(a[k] != g[k] for k in ("group", "novel", "unseen"))
            or a["scores"]["coupled"] != previous
        ):
            raise ValueError("Unpaired evidence")
        for m in replay.study.ARMS:
            h = a["scores"][m]
            replay.study.previous.check(h, g["scores"][m]["exact"])
            if h["raw"]["generation_rejected"] != int(d["owners"][m] == "rejected"):
                raise ValueError("Unexpected rejection")
        yield a


def decompose(data):
    rows = []
    for t, n in replay.SUPPORT.items():
        part = [a for a in data if t == "all" or a[t]]
        assert len(part) == n
        groups = [a["group"] for a in part]
        for m in ("local", "unconditional"):
            rejected = np.array(
                [r["scores"][m]["raw"]["generation_rejected"] for r in part], dtype=bool
            )
            for p in ("raw", "program"):
                for metric in ("iou_ppm", "f1_ppm", "t2", "verified", "joint"):
                    scale = 1000000 if metric.endswith("_ppm") else 1
                    diff = (
                        np.array(
                            [
                                r["scores"][m][p][metric]
                                - r["scores"]["coupled"][p][metric]
                                for r in part
                            ]
                        )
                        / scale
                    )
                    for key, mask in (("rejected", rejected), ("generated", ~rejected)):
                        v = diff * mask
                        (ci,) = cluster(groups, v[:, None])
                        rows.append(
                            {
                                "support": t,
                                "layout": m,
                                "method": p,
                                "metric": metric,
                                "part": key,
                                "n": n,
                                "count": int(mask.sum()),
                                "rise": int((v > 0).sum()),
                                "fall": int((v < 0).sum()),
                                **{k: ci[k] for k in ("delta_ppm", "lo_ppm", "hi_ppm")},
                            }
                        )
    return rows


def run(root, paired, refs, published):
    rows = list(validated(root, paired, refs))
    for name, table in replay.tables(rows).items():
        for dest in (Path("reports"), root / replay.study.STUDY / "geometry/all"):
            if render(table) != (dest / name).read_bytes():
                raise ValueError(f"Report drift {name}")
    result = render(decompose(rows))
    if published:
        if result != REPORT.read_bytes():
            raise ValueError("Decomposition drift")
        print("500 verified", FULL)
    else:
        print(result.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
