"""Measure native rank and graph-compatible panel assignments of screened hits."""

import argparse
import json
from pathlib import Path

from audit_splice_matches import inspect
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature

from sewable.gen.stitch_program import compact

ROOTS = (
    "trace_screened_hits",
    "score_screened_panels",
    "draw_screened_panels",
    "predict_completed_pairs",
)


def assess(ref, hit, screen, draw, n):
    rows = []
    for m, r in hit["results"].items():
        idx = r["index"]
        if screen["results"][m]["hits"] != [idx]:
            raise ValueError("Changed structural hit")
        offset = n + (screen["results"]["novel"]["size"] if m == "mask" else 0)
        j = offset + idx
        ids = list(range(n)) + list(
            range(offset, offset + screen["results"][m]["size"])
        )
        rank = sorted(ids, key=lambda k: -draw["scores"][k][0]).index(j) + 1
        res = inspect({**r["entry"], "stats": r["stats"]}, ref)
        native = draw["choices"]["native_" + m] == j
        if native != (rank == 1):
            raise ValueError("Changed top candidate")
        metrics = res["metrics"]
        metrics.update(
            first=int(native),
            eight=int(rank <= 8),
            order=int(draw["choices"]["order_" + m] == j),
            verified=r["stats"]["verified"],
            gathers=sum(bool(x) for x in r["entry"]["rules"]),
        )
        rows.append(
            {"method": m, "runs": screen["novel_runs"], "position": rank, **res}
        )
    return rows


def report(rows):
    table = []
    for m in ("novel", "mask"):
        for name, group in (
            ("all", rows),
            ("runs", [r for r in rows if r["runs"]]),
            ("incomplete", [r for r in rows if not r["metrics"]["complete"]]),
            ("verified", [r for r in rows if r["metrics"]["verified"]]),
        ):
            g = [r for r in group if r["method"] == m]
            if g:
                table.append(
                    {
                        "support": name,
                        "method": m,
                        "n": len(g),
                        "best_position": min(r["position"] for r in g),
                        **{
                            k: sum(r["metrics"][k] for r in g)
                            for k in g[0]["metrics"]
                            if not k.endswith(("_um", "_ppm"))
                        },
                    }
                )
    return {"indices.csv": table}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(p, "all", name) for p, name in zip(roots, ROOTS, strict=True)),
        strict=True,
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[0]["privileged"]
        or meta[0]["refs"] != digest(refs)
        or meta[0]["inputs"][1] != hashes[1]
        or meta[2]["paired"] != digest(paired / "paired.json")
        or meta[2]["inputs"][0] != digest(roots[3] / "protocol.json")
        or meta[2]["inputs"][2] != meta[1]["inputs"][-1]
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "refs": digest(refs),
            "helpers": {
                **meta[0]["helpers"],
                **signature((*ROOTS, "match_witness", "audit_splice_matches")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_screened_matches")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = f"case_{i:03d}.json"
        if f not in locks[0]:
            continue
        a, b, d, p = [checked(r, h, i) for r, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if a["input"] != [d["input"][2], hh[1]] or d["input"][0] != hh[3]:
            raise ValueError("Wrong case")
        group = assess(ref, a, b, d, len(p["plain"]["beam"]))
        row = {"rank": i, "input": hh, "source": stamp, "results": group}
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if f in pilot and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        rows.extend(group)
        if first and len(files) == 2:
            break
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
