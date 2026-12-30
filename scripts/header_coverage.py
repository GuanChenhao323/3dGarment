"""Cross-check early counts from the two frozen decoders against missing layouts and T2."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_paired_development import BATCH, checked_batch
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES
from draw_port_stream import checked
from paired8_transfer import load_sources
from predict_stitch_program import batches, digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_prefix import MATCH

from sewable.gen.train import target_of

SPEC = Path("docs/header-coverage.md")
ARMS = ("geometry", "program")
TRAIN = "93d80ffbb0d6e70f1810ef5a8635fc8f828a1ef49442b606e014d9ec348db759"
HEADERS = "bfbf9bd54e226a777f87e165d544a4dc4c5094e8c86b334d0f4d298d5e9f10c4"
PLANS = "c271f9c3b8b92a98ac972c37d9b4a306ec3363c2e83d43566666fa5e44b5df74"


def shape(x):
    return len(x["panels"]), len(x["stitches"])


def inventory(data):
    meta = read(data / "paired.json")
    if digest(data / "paired.json") != TRAIN:
        raise ValueError("Training manifest drift")
    paths = [data / (k + ".train.jsonl") for k in ARMS]
    if any(
        digest(p) != meta["train"][k]["sha256"]
        for k, p in zip(ARMS, paths, strict=True)
    ):
        raise ValueError("Training data drift")
    seen = set()
    counts = Counter()
    items = zip(*(records(p) for p in paths), strict=True)
    for n in (128, 10000):
        for a, b in islice(items, n - len(seen)):
            if (
                a["split"] != "train"
                or a["design_id"] in seen
                or any(
                    a[k] != b[k] for k in ("design_id", "images", "garment_id", "split")
                )
            ):
                raise ValueError("Unpaired training data")
            seen.add(a["design_id"])
            x, y = (json.loads(target_of(r)) for r in (a, b))
            if any(x[k] != y[k] for k in ("panels", "stitches")):
                raise ValueError("Different training geometry")
            counts[shape(x)] += 1
        if len(seen) != n:
            raise ValueError("Missing records")
        print("training", n, len(counts), flush=True)
    if (
        next(items, None) is not None
        or sum(m * f for (_, m), f in counts.items()) != 301662
        or counts[2, 2] != 146
    ):
        raise ValueError("Wrong training support")
    return counts


def fields(text, counts, target, valid):
    match = MATCH["head"].match(text)
    p, s = map(int, match.groups()) if match else (0, 0)
    if valid and (not match or (p, s) != valid):
        raise ValueError("Inconsistent decode")
    return {
        "pc": p,
        "sc": s,
        "header": bool(match),
        "parsed": bool(valid),
        "supported": bool(counts[p, s]),
        "panels": p == target[0],
        "stitches": s == target[1],
        "both": (p, s) == target,
    }


def summarize(r):
    a, b = [r[k] for k in ARMS]
    same = a["header"] and (a["pc"], a["sc"]) == (b["pc"], b["sc"])
    return {
        "same": same,
        "shared_wrong": same and not a["both"],
        **{k: any(v[k] for v in (a, b)) for k in ("panels", "stitches", "both")},
        "parsed_both": any(v["parsed"] and v["both"] for v in (a, b)),
    }


def support(seq, tag):
    def total(k):
        return sum(r[k] for r in seq)

    joint = [summarize(r) for r in seq]
    return {
        "group": tag,
        "n": len(seq),
        "panel_known": total("panel_known"),
        "stitch_known": total("stitch_known"),
        "pair_known": sum(bool(r["frequency"]) for r in seq),
        "rare": sum(0 < r["frequency"] < 10 for r in seq),
        **{
            k: sum(r[k] for r in joint)
            for k in (
                "same",
                "shared_wrong",
                "panels",
                "stitches",
                "both",
                "parsed_both",
            )
        },
    }


def tables(rows):
    dev = [r for r in rows if r["domain"] == "dev"]
    external = [r for r in rows if r["domain"] == "external"]
    if (len(dev), len(external)) != (500, 112):
        raise ValueError("Denominator drift")
    groups = {
        "dev": dev,
        "unseen": [r for r in dev if r["unseen"]],
        "novel": [r for r in dev if r["novel"]],
        "missing": [r for r in dev if r["novel"] and not r["seven_s"]],
        "external": external,
        **{k: [r for r in external if r["family"] == k] for k in FAMILIES},
    }
    if list(map(len, groups.values())) != [500, 111, 42, 26, 112] + [16] * 7:
        raise ValueError("Population drift")
    hist = []
    sets = []
    paths = []
    paired = []
    for tag, seq in groups.items():
        for arm in ARMS:
            for subset in ("all", "known", "absent"):
                x = [
                    r[arm]
                    for r in seq
                    if subset == "all" or bool(r["frequency"]) == (subset == "known")
                ]
                hist.append(
                    {
                        "group": tag,
                        "arm": arm,
                        "subset": subset,
                        "n": len(x),
                        **{
                            k: sum(y[k] for y in x)
                            for k in (
                                "header",
                                "parsed",
                                "supported",
                                "panels",
                                "stitches",
                                "both",
                            )
                        },
                        "parsed_both": sum(y["parsed"] and y["both"] for y in x),
                    }
                )
        if tag not in ("dev", "unseen", "novel", "missing"):
            continue
        sets.append(
            {
                "group": tag,
                "n": len(seq),
                "seven": sum(r["seven_b"] for r in seq),
                "add_raw": sum(not r["seven_b"] and summarize(r)["both"] for r in seq),
                "add_parsed": sum(
                    not r["seven_b"] and summarize(r)["parsed_both"] for r in seq
                ),
                "union": sum(r["seven_b"] or summarize(r)["parsed_both"] for r in seq),
                "graph": sum(r["graph"] for r in seq),
            }
        )
        for m in ("geometry_raw", "geometry_procedure", "program_emitted"):
            arm = m.split("_")[0]
            good = [r for r in seq if r["score"][m]["t2"]]
            if any(not r[arm]["parsed"] for r in good):
                raise ValueError("Rejected pass")
            paths.append(
                {
                    "group": tag,
                    "method": m,
                    "n": len(seq),
                    "t2": len(good),
                    "under": sum(r[arm]["sc"] < r["target_s"] for r in good),
                    "same": sum(r[arm]["stitches"] for r in good),
                    "over": sum(r[arm]["sc"] > r["target_s"] for r in good),
                    "both": sum(r[arm]["both"] for r in good),
                    "strict": sum(r["score"][m]["complete"] for r in good),
                    "strict_both": sum(
                        r["score"][m]["complete"] and r[arm]["both"] for r in good
                    ),
                    "missing_stitches": sum(
                        max(0, r["target_s"] - r[arm]["sc"]) for r in good
                    ),
                }
            )
        for m in ("geometry_raw", "geometry_procedure"):
            for field in ("t2", "no_shortfall", "both", "complete"):

                def success(row, key, metric=field):
                    s = row["score"][key]
                    a = row[key.split("_")[0]]
                    return (
                        s["t2"]
                        and {
                            "t2": True,
                            "no_shortfall": a["sc"] >= row["target_s"],
                            "both": a["both"],
                            "complete": s["complete"],
                        }[metric]
                    )

                x = [
                    int(success(r, "program_emitted")) - int(success(r, m)) for r in seq
                ]
                paired.append(
                    {
                        "group": tag,
                        "control": m,
                        "screen": field,
                        "n": len(seq),
                        "gain": x.count(1),
                        "loss": x.count(-1),
                        "net": sum(x),
                    }
                )
    return {
        "header_support.csv": [support(seq, tag) for tag, seq in groups.items()],
        "header_sources.csv": hist,
        "header_plans.csv": sets,
        "header_passes.csv": paths,
        "header_pairs.csv": paired,
    }


def build(val, adr, ext, paired, refs, root, first):
    data = val.parent / "paired"
    counts = inventory(data)
    known_p = {p for p, _ in counts}
    known_s = {s for _, s in counts}
    hashes, source, raw, cases, texts, targets = load_sources(val, adr, refs)
    second = cohort(paired, refs)
    prev = root / "degree_selection_grade"
    if digest(prev / "all/done.json") != PLANS or read(prev / "protocol.json")[
        "paired"
    ] != digest(paired / "paired.json"):
        raise ValueError("Plan archive changed")
    index = read(prev / "all/done.json")["files"]
    if digest(ext / "headers/all/done.json") != HEADERS:
        raise ValueError("Header audit changed")
    meta, headers = inputs(ext / "headers", "all", "check_external_headers")
    _, grades = inputs(ext / "fidelity", "all", "grade_external_8b")
    if (
        meta["raw"] != digest(ext / "decoded.json")
        or meta["grade"] != digest(ext / "fidelity/all/done.json")
        or digest(ext / "inputs.json") != read(ext / "plan.json")["inputs"]
    ):
        raise ValueError("External inputs changed")
    external = read(ext / "inputs.json")["cases"]
    rows = []
    for domain, base, pop, seal in (
        ("dev", val, cases, "graded"),
        ("external", ext, external, "decoded"),
    ):
        expected = read(base / (seal + ".json"))["batches"]
        for j, group in enumerate(batches(pop[:8] if first else pop, BATCH)):
            blocks = {}
            for a in ARMS:
                f = base / a / f"batch_{group[0]['rank']:04d}.json"
                if digest(f) != expected[a][j]:
                    raise ValueError("Changed prediction")
                blocks[a] = read(f)
                checked_batch(group, a, blocks[a])
            for pos, case in enumerate(group):
                i = case["rank"]
                row = {"domain": domain, "rank": i}
                valid = {}
                if domain == "dev":
                    ref = targets[i - 1]
                    if ref != second[i - 1] or ref["design_id"] != case["design_id"]:
                        raise ValueError("Unpaired studies")
                    target = shape(json.loads(ref["geometry_text"]))
                    hist = checked(prev, index, i)
                    seven = hist["outputs"]["union"]
                    d, grade, sig = source(i)
                    row.update(
                        unseen=hist["unseen"],
                        novel=hist["novel"],
                        seven_s=seven["stitches"],
                        seven_b=seven["both"],
                        graph=seven["incidence"],
                        sig=sig,
                    )
                    scores = {
                        "geometry_raw": raw[i, "geometry"],
                        **{
                            k: grade["results"][k]
                            for k in ("geometry_procedure", "program_emitted")
                        },
                    }
                    row["score"] = {
                        k: {t: int(v[t]) for t in ("t2", "complete")}
                        for k, v in scores.items()
                    }
                    for a in ARMS:
                        valid[a] = (
                            None
                            if "invalid" in d["drawings"][a]
                            else shape(json.loads(texts[a][i - 1]))
                        )
                        if int(raw[i, a]["n_gt"]) != target[1] and valid[a]:
                            raise ValueError("Reference drift")
                else:
                    old = checked(ext / "headers", headers, i)
                    path = ext / "fidelity" / f"case_{i:03d}.json"
                    g = read(path)
                    if digest(path) != grades[path.name] or g["rank"] != i:
                        raise ValueError("External fidelity receipt mismatch")
                    row.update(family=old["family"], sig=old["input"])
                    if (
                        old["family"] != g["family"]
                        or old["input"] != grades[f"case_{i:03d}.json"]
                    ):
                        raise ValueError("External order drift")
                    target = None
                    for a in ARMS:
                        score = g["results"][a + "_raw"]
                        valid[a] = (
                            (score["panels"], score["links"])
                            if score["scored"]
                            else None
                        )
                        pair = score["gt_panels"], score["gt_links"]
                        if target and target != pair:
                            raise ValueError("Inconsistent reference")
                        target = pair
                row.update(
                    frequency=counts[target],
                    panel_known=target[0] in known_p,
                    stitch_known=target[1] in known_s,
                    target_s=target[1],
                )
                for a in ARMS:
                    r = fields(blocks[a]["raw"][pos], counts, target, valid[a])
                    if domain == "external" and (
                        r["both"] != old[a]["correct_both"]
                        or r["panels"] != old[a]["correct_panels"]
                    ):
                        raise ValueError("External header changed")
                    row[a] = r
                rows.append(row)
        print("checked", domain, len(rows), flush=True)
    return hashes, rows


def run(val, adr, ext, paired, refs, root, first, published):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private outputs only")
    out = root / "header_coverage"
    out.mkdir(exist_ok=True)
    inputs8, rows = build(val, adr, ext, paired, refs, root, first)
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "raw": inputs8,
        "training": TRAIN,
        "plans": PLANS,
        "external": HEADERS,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "check_external_headers",
                "paired8_transfer",
                "decode_paired_development",
                "score_coupled_images",
                "stitch_prefix",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        h = read(out / ("all" if published else "first") / "done.json")
        if (
            stamp != read(out / "protocol.json")
            or h["source"] != digest(out / "protocol.json")
            or any(digest(out / k) != v for k, v in h["files"].items())
            or [r for r in rows if r["rank"] <= 8] != read(out / "pilot.json")
        ):
            raise ValueError("Pilot or archive drift")
    part = "first" if first else "all"
    name = "pilot.json" if first else "results.json"
    stats = {} if first else tables(rows)
    if published:
        if read(out / name) != rows:
            raise ValueError("Full replay changed")
    else:
        record_json(out / name, rows)
        finish(out, part, {name: digest(out / name)}, stats)
    for k, v in stats.items():
        if (out / part / k).read_bytes() != render(v) or (
            published and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Table drift")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "ext", "paired", "refs", "root"):
        cli.add_argument(name, type=Path)
    opts = cli.add_mutually_exclusive_group()
    for flag in ("first", "published"):
        opts.add_argument("--" + flag, action="store_true")
    run(**vars(cli.parse_args()))
