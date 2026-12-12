"""Score free-run predictions against the same sealed plain image output."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from score_visual_query import fidelity, metrics, reference, summarize
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

# The shared reporting API uses these three internal slots for baseline, control and treatment.
NAMES = {"plain": "plain", "pooled": "blind", "query": "image"}


def report(rows, full):
    table, effects = summarize(
        [{**r, **{k: r[v] for k, v in NAMES.items()}} for r in rows], full
    )
    for x in table + effects:
        for k in ("method", "control"):
            if k in x:
                x[k] = NAMES[x[k]]
    return table, effects


def compatible(base, d):
    if base["status"] != "ok":
        return d == base
    if d["status"] not in ("ok", "generation_rejected"):
        return False
    return contour_key(*structure(base["geometry"]), True) == contour_key(
        *structure(d["geometry"]), True
    )


def run(paired, refs, serial, grade, pred, base, draw, out, full):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, pairs, unseen = sources(paired, refs, serial, grade, pred)
    ctrl = read(draw / "protocol.json")
    lock = read(base / "full/done.json")
    if (
        ctrl["code"] != digest(Path(__file__).with_name("predict_free_runs.py"))
        or ctrl["helpers"] != signature(ctrl["helpers"])
        or ctrl["base"] != digest(pred / "sealed.json")
        or read(base / "protocol.json")["refs"] != digest(refs)
        or lock["source"] != digest(base / "protocol.json")
    ):
        raise ValueError("Changed inputs")
    data = {"plain": [x for x, _ in pairs]}
    for m in ("blind", "image"):
        d = draw / m
        sealed = read(d / "sealed.json")
        if (
            sealed["mode"] != m
            or sealed["source"] != digest(draw / "protocol.json")
            or sealed["fit"] != digest(draw / (m + ".json"))
            or any(
                sealed["files"][k] != digest(d / k) for k in ("paths.json", "draw.json")
            )
        ):
            raise ValueError("Missing prediction seal")
        data[m] = read(d / "draw.json")
    if len(cases) not in (32, 500) or any(len(v) != len(cases) for v in data.values()):
        raise ValueError("Dropped inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "base": digest(base / "full/done.json"),
            "pred": [digest(draw / m / "sealed.json") for m in ("blind", "image")],
            "helpers": signature(
                (
                    "score_visual_query",
                    "score_serial_plain",
                    "stitch_topology",
                    "summarize_visual_mates",
                    "audit_metric_evidence",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    folder = out / ("full" if full else "topology")
    folder.mkdir(exist_ok=True)
    scores = read(out / "topology/done.json") if full else None
    rows = []
    files = {}
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        old = read(base / "full" / name)
        if (
            digest(base / "full" / name) != lock["files"][name]
            or old["rank"] != i
            or old["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Different case")
        path = folder / name
        if full and (
            scores["source"] != stamp
            or scores["files"][name] != digest(out / "topology" / name)
        ):
            raise ValueError("Changed graph")
        if not path.exists():
            row = {"rank": i, "unseen": unseen[i - 1], "source": stamp}
            gt = structure(json.loads(c["geometry_text"]))
            cache = {}
            raw = data["plain"][i - 1]
            ctx = None
            for m, items in data.items():
                d = items[i - 1]
                if d["rank"] != i or not compatible(raw, d):
                    raise ValueError("Changed sewing structure")
                x = metrics(d, gt, keys)
                if full:
                    if x != read(out / "topology" / name)[m]:
                        raise ValueError("Different topology")
                    if d == raw:
                        x.update(old["plain"])
                    else:
                        if ctx is None:
                            ctx = reference(c)
                        key = json.dumps(d, sort_keys=True)
                        if key not in cache:
                            cache[key] = fidelity(d, *ctx)
                        x.update(cache[key])
                if m == "plain" and any(old["plain"][k] != v for k, v in x.items()):
                    raise ValueError("Different control")
                row[m] = x
            record_json(path, row)
        row = read(path)
        if row["rank"] != i or row["source"] != stamp or row["unseen"] != unseen[i - 1]:
            raise ValueError("Changed output")
        rows.append(row)
        files[name] = digest(path)
        if i % 100 == 0:
            print(folder.name, i, flush=True)
    t, e = report(rows, full)
    write(folder / "summary.csv", t)
    write(folder / "contrasts.csv", e)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", folder.name, len(rows), len(t), len(e), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "base", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
