"""Apply finite designer length messages to the same native garment edits as AIpparel."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import observables, reorigin
from sleeve_length_feedback import decode, encode
from test_external_sleeve_length_handoffs import lengthen
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def learn_interval(path):
    rows = [
        r
        for r in read_rows(path)
        if r["external_split"] == "train"
        and r["method"] == "intact_source"
        and r["edit_policy"] == "uniform"
    ]
    if len(rows) != 54 or len({(r["history"], r["rank"]) for r in rows}) != 54:
        raise ValueError("Expected the registered 54 training designs")
    lengths = [float(r["target_reach_mm"]) for r in rows]
    return min(lengths), max(lengths)


def run(a):
    interval = learn_interval(a.training)
    inputs = read(a.inputs / "input_manifest.json")
    targets = read(a.targets / "registered.json")
    registry_path = a.roster / "registration.json"
    registry = read(registry_path)
    if inputs["registry"] != targets["registry"] or inputs["registry"] != digest(
        registry_path
    ):
        raise ValueError("Registry hashes disagree")
    target_hash = {(r["history"], r["rank"]): r["target"] for r in targets["targets"]}
    priors = {
        (r["history"], int(r["rank"]), r["mode"], r["method"]): r
        for r in read_rows(a.baselines)
    }
    out = []
    for r in inputs["rows"]:
        h, n, mode = r["history"], r["rank"], r["mode"]
        key = h, n, mode
        identity = {"history": h, "rank": n, "mode": mode}
        if r["relative"] is None:
            out.append(dict(**identity, status="input_unavailable"))
            continue
        source_path = a.inputs / r["relative"]
        target_path = a.targets / f"{h}{n}.json"
        if (
            digest(source_path) != r["source_sha256"]
            or digest(target_path) != target_hash[h, n]
        ):
            raise ValueError("Native geometry digest changed")
        source = read(source_path)
        target = read(target_path)
        ref = load_garmentcode(reorigin(target))
        gid = registry["cases" if h == "gather" else "published_plain"][n - 1]["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        _, want = observables(load_garmentcode(target), arm)
        cache = {}

        def grade(x):
            if x not in cache:
                edited = lengthen(source, arm, x, "fraction")
                measured = observables(load_garmentcode(edited), arm)[1]
                metrics = score(reorigin(edited), ref)
                cache[x] = {
                    "actual_reach_mm": measured,
                    "reach_error_mm": abs(measured - want),
                    "sleeve_mm": metrics["sleeve_mm"],
                    "other_mm": metrics["other_mm"],
                    "whole": metrics["full"],
                }
            return cache[x]

        for name in ("generator_size", "training_rule"):
            prior = priors[(*key, name)]
            if abs(float(prior["target_reach_mm"]) - want) > 1e-6:
                raise ValueError("Prediction and target do not match")
            prediction = float(prior["reach_mm"])
            base = grade(prediction)
            if base["whole"] != int(prior["reorigin_full"]):
                raise ValueError("Zero-message replay differs from native benchmark")
            for bits in (3, 4, 5, 6):
                for scheme in ("residue", "correction", "absolute"):
                    if scheme == "absolute" and name == "training_rule":
                        continue
                    symbol = encode(
                        want, bits, scheme, prediction=prediction, interval=interval
                    )
                    received = decode(
                        symbol, bits, scheme, prediction=prediction, interval=interval
                    )
                    out.append(
                        dict(
                            **identity,
                            status="scored",
                            prior="none" if scheme == "absolute" else name,
                            scheme=scheme,
                            bits=bits,
                            symbol=symbol,
                            decoded_mm=received,
                            **grade(received),
                        )
                    )
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "roster", "inputs", "targets", "training", "baselines", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
