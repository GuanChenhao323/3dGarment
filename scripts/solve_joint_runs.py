"""Re-predict and solve bounded rules on selected beams. The reference arm is separate."""

import argparse
import json
from pathlib import Path

import torch
from bounded_gathers import HEADS
from compare_visible_repairs import pair
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_pair_readout import heads, predict
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand


def choose(item, pick, scores=None):
    if item["rank"] != pick["rank"]:
        raise ValueError("Unpaired picks")
    pool = item["beams"].get("joint", [])
    choices = {"joint": pool[0] if pool else 0, "prior": pick["picks"]["prior"]}
    if scores is not None:
        if scores["rank"] != item["rank"]:
            raise ValueError("Unpaired reference")
        choices["oracle"] = (
            0
            if scores["plain"]["exact"]
            else next((i for i in pool if scores["scores"][i]["exact"]), 0)
        )
        if bool(choices["oracle"]) != (
            not scores["plain"]["exact"] and bool(scores["pool"]["joint"]["any"])
        ):
            raise ValueError("Reference intervention mismatch")
    if any(i not in pool and i for i in choices.values()):
        raise ValueError("Invalid selection")
    return choices


def solve(obj, rules):
    p = parse_output(compact(obj), "geometry")[0]
    equality = [["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)]
    methods = {"equal": equality}
    for m in HEADS:
        codes = restrict(rules[m])
        methods[m] = (
            sorted(expand(obj, codes), key=lambda op: pair(*op[1:3]))
            if any(codes)
            else equality
        )
    return project(methods, p)


def run(features, data, serial, plain, pred, fit, beam, select, out, first, reference):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models = heads(fit, plain, cfg)
    b = read(beam / "done.json")
    picks = read(select / "done.json")
    if (
        b["source"] != digest(beam / "protocol.json")
        or read(beam / "protocol.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["fit"] != digest(plain / "done.json")
        or read(select / "protocol.json")["source"] != digest(beam / "done.json")
        or picks["source"] != digest(select / "protocol.json")
        or len(picks["rows"]) != len(x)
        or len(x) != 500
    ):
        raise ValueError("Not the original generator")
    out.mkdir(parents=True, exist_ok=True)
    part = "first" if first else "all"
    folder = out / ("diagnostic" if reference else "free")
    folder.mkdir(exist_ok=True)
    if reference:
        ctrl = read(out / "free" / part / "done.json")
        grade = read(reference / "full/all/done.json")
        if (
            ctrl["source"] != digest(out / "free/protocol.json")
            or grade["source"] != digest(reference / "protocol.json")
            or read(reference / "protocol.json")["source"] != b["source"]
        ):
            raise ValueError("Wrong reference archive")
    record_json(
        folder / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(beam / "done.json"),
            "select": digest(select / "done.json"),
            "fit": digest(fit / "done.json"),
            "reference": (
                digest(reference / "full/all/done.json") if reference else None
            ),
            "helpers": signature(
                (
                    "predict_pair_readout",
                    "train_pair_readout",
                    "bounded_gathers",
                    "metric_policy_factorial",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "shared_lengths",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(folder / "protocol.json")
    files = {}
    count = 0
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        item = read(beam / name)
        if digest(beam / name) != b["files"][name] or item["rank"] != i + 1:
            raise ValueError("Changed candidates")
        old = None
        scores = None
        if reference:
            if ctrl["files"][name] != digest(out / "free" / name) or grade["files"][
                name
            ] != digest(reference / "full" / name):
                raise ValueError("Unverified reference")
            old = read(out / "free" / name)
            scores = read(reference / "full" / name)
        chosen = choose(item, picks["rows"][i], scores)
        if old and any(chosen[k] != v for k, v in old["chosen"].items()):
            raise ValueError("Free selection changed")
        ids = set(chosen.values()) - {0}
        if old:
            ids -= set(old["chosen"].values())
        path = folder / name
        if not path.exists():
            results = {}
            for j in sorted(ids):
                d = item["drawings"][j]
                if d["status"] != "ok":
                    raise ValueError("Unexpected invalid member in sealed beam")
                path_j = {"status": "ok", "actions": item["actions"][j]}
                r = predict(net, models, x[i : i + 1], path_j, d, i + 1)
                results[str(j)] = {"rules": r, "paths": solve(d["geometry"], r)}
            row = {"rank": i + 1, "chosen": chosen, "results": results, "source": stamp}
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if (
            row["source"] != stamp
            or row["rank"] != i + 1
            or row["chosen"] != chosen
            or set(row["results"]) != {str(j) for j in ids}
        ):
            raise ValueError("Changed solve")
        count += len(ids)
        files[name] = digest(path)
        if (i + 1) % 100 == 0:
            print(folder.name, i + 1, count, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    record_json(dest / "done.json", {"source": stamp, "files": files})
    print("complete", folder.name, len(files), count, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "pred",
        "fit",
        "beam",
        "select",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--reference", type=Path)
    run(**vars(ap.parse_args()))
