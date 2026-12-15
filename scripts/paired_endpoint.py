"""Replay the sealed 8B development comparison or run its full reserved counterpart."""

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

import decode_paired_development as dev
import paired_controls as controls
from audit_harvest_eligibility import sensitivity
from check_paired_8b import summary
from partition_paired_t2 import assemble, partitions
from predict_stitch_program import batches, collect, digest, prepare, read, record_json
from score_stitch_program import run, summarize

from sewable.eval.stats import bootstrap_ci, mcnemar, wilson_ci
from sewable.gen.stitch_program import ARMS, compact

RESERVATION = "10670f8e6c6a658ce31c814dd2d14881eb5bb88993e7962b218d92ba5f1f4c2d"
DEVELOPMENT = "1302ff82b575c0b79bbea9e5fcf79daf635c3fcb54e09a75bb07cba9d356c6bd"
PLAN = "617df5f829cbb26362362854f0d2dac882db6507c78a63392f9ea4b44cfd2190"
N = 2000
CONTROL = "geometry_raw"
TREATMENT = "program_predicted"


def locked(path, expected):
    if digest(path) != expected:
        raise ValueError("Changed record " + path.name)
    return read(path)


def preflight(study, fits, validation):
    # Metadata only from the reserved side. The development stamp pins all model
    # protocols, both adapter digests, the prompt order and every output batch.
    reserve = locked(study / "holdout/reservation.json", RESERVATION)
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    plan = locked(validation / "plan.json", PLAN)
    frozen = locked(validation / "grade/protocol.json", stamp["protocol"])
    if (
        reserve["n"] != N
        or reserve["split_sha256"] != read(study / "paired/paired.json")["splits"]
        or summary(study) != locked(fits / "preflight.json", plan["fit"])
        or digest(Path(dev.__file__)) != plan["script"]
        or dev.signature(plan["helpers"]) != plan["helpers"]
        or dev.signature(plan["code"]) != plan["code"]
        or (plan["batch"], plan["max_new_tokens"], plan["n"])
        != (dev.BATCH, dev.CAP, dev.SIZE)
    ):
        raise ValueError("Changed training or development protocol")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "--quiet",
            "0bdd7f0f57e2a9adc55419dd7b0407a0a62fcc40",
            "--",
            "sewable",
            "scripts/compare_visible_repairs.py",
            "scripts/trace_sparse_repairs.py",
            "scripts/repair_rectangular_panels.py",
        ],
        check=True,
    )
    for arm in ARMS:
        cfg, _, proof = dev.trained(study, fits, arm)
        if frozen[arm] != {**plan, "model": cfg["model"], "arm": arm, **proof}:
            raise ValueError("Unmatched final adapter")
    return reserve, plan, frozen


def cohort(inputs, split, n):
    cases = inputs["cases"]
    if (
        inputs["split"] != split
        or inputs["max_new_tokens"] != dev.CAP
        or [c["rank"] for c in cases] != list(range(1, n + 1))
        or any(len({c[key] for c in cases}) != n for key in ("design_id", "garment_id"))
        or len({dev.model_input(c)["images"][0] for c in cases}) != n
    ):
        raise ValueError("Wrong split, order, size or repeated input")


def predictions(out, inputs, plan, frozen):
    # Never grade a selected prefix. Replay the grammar over the actual raw tokens
    # and recheck truncation, prompts and every stored adapter fingerprint.
    proof = {k: frozen[k] for k in ("score", "solver", "transfer", "reference")}
    proof["texts"] = []
    seals = {}
    for arm in ARMS:
        protocol, texts = collect(out, arm, inputs)
        if protocol != {**frozen[arm], **plan}:
            raise ValueError("Wrong decoder or adapter")
        proof[arm] = protocol
        proof["texts"].append(hashlib.sha256(compact(texts).encode()).hexdigest())
        seals[arm] = []
        for group in batches(inputs["cases"], dev.BATCH):
            path = out / arm / f"batch_{group[0]['rank']:04d}.json"
            dev.checked_batch(group, arm, read(path))
            seals[arm].append(digest(path))
    return proof, seals


def paired(rows, n):
    for r in rows:
        if (
            r["t2"] not in (0, 1)
            or r["strict"] not in (0, 1)
            or r["status"]
            not in {
                "ok",
                "no_match",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            }
            or (
                r["t2"]
                and (
                    r["status"] != "ok"
                    or r["matched"] <= 0
                    or r["solver_failed"]
                    or r["t0_fail"]
                )
            )
        ):
            raise ValueError("Invalid binary outcome or failed design counted as pass")
    totals = summarize(rows, n)
    designs = assemble(rows, n)
    a = [d[TREATMENT]["t2"] for d in designs]
    b = [d[CONTROL]["t2"] for d in designs]
    test = mcnemar(a, b)
    if test != totals["primary"] or test["n"] != n:
        raise ValueError("Wrong primary comparison")
    result = {
        "treatment": TREATMENT,
        "control": CONTROL,
        "n": n,
        "exact": test,
        "pass": {k: sum(x) for k, x in ((TREATMENT, a), (CONTROL, b))},
        "wilson": {
            k: list(wilson_ci(sum(x), n)) for k, x in ((TREATMENT, a), (CONTROL, b))
        },
        "difference": bootstrap_ci(
            [x - y for x, y in zip(a, b, strict=True)], n_boot=2000, seed=0
        ),
        "paths": partitions(designs),
    }
    return totals, result


def reconcile(out, n, proof, seals, development):
    grade = out / "grade"
    stamp = {
        "n": n,
        "scores": digest(grade / "scores.csv"),
        "protocol": digest(grade / "protocol.json"),
        "batches": seals,
    }
    if read(grade / "protocol.json") != proof or (
        development and locked(out / "graded.json", DEVELOPMENT) != stamp
    ):
        raise ValueError("Inconsistent inference or score seal")
    with (grade / "scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("arm", "method", "status"):
                row[k] = (
                    None
                    if not v
                    else float(v)
                    if k in ("iou", "f1", "cd_mm", "max_l1_mm")
                    else int(v)
                )
    totals, result = paired(rows, n)
    if totals != read(grade / "summary.json"):
        raise ValueError("Changed summary")
    if not development:
        record_json(out / "graded.json", stamp)
        record_json(out / "primary.json", result)
    print(compact({k: v for k, v in result.items() if k != "paths"}))


def main(study, fits, validation, mode):
    reserve, base, frozen = preflight(study, fits, validation)
    if mode == "audit":
        inputs = locked(validation / "inputs.json", base["inputs"])
        cohort(inputs, "val", dev.SIZE)
        proof, seals = predictions(validation, inputs, base, frozen)
        reconcile(validation, dev.SIZE, proof, seals, True)
        return
    out = study / "reserved_e1"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or out.is_symlink()
    ):
        raise ValueError("Private experiment directory required")
    d = study / "paired"
    config, lookup = controls.freeze(study)
    prepare(d, study / "holdout", out, "test", None)
    inputs = read(out / "inputs.json")
    cohort(inputs, "test", N)
    plan = {
        **base,
        "n": N,
        "first": 0,
        "inputs": digest(out / "inputs.json"),
        "reservation": RESERVATION,
        "development": DEVELOPMENT,
        "driver": digest(Path(__file__)),
        "controls": config,
    }
    record_json(out / "plan.json", plan)
    if mode in ARMS:
        # Full stream only. dev.predict uses the first-batch gate only for n=500.
        dev.predict(study, fits, out, mode, inputs, N)
        return
    if mode != "grade":
        raise ValueError("Unsupported action")
    proof, seals = predictions(out, inputs, plan, frozen)
    name = "sft/freeze_v2_len/sft.test.jsonl"
    refs = Path.home() / "sim_outputs" / name
    proof["reference"] = reserve["sources"][name]
    record_json(out / "decoded.json", {"batches": seals, "protocol": proof})
    blind = out / "controls_blind"
    texts, stamp = controls.project(out, inputs, proof, config, lookup, blind)
    if digest(refs) != proof["reference"]:
        raise ValueError("Wrong independent reference file")
    grade = out / "grade"
    if not (grade / "summary.json").exists():
        run(out, refs, grade)
    reconcile(out, N, proof, seals, False)
    rows, primary = controls.evaluate(
        out, inputs, refs, blind, out / "controls_grade", texts, stamp
    )
    sensitivity(
        Path.home() / "sim_outputs/shards_full", out, inputs, reserve, rows, primary
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "fits", "validation"):
        parser.add_argument(key, type=Path)
    parser.add_argument("mode", choices=["audit", *ARMS, "grade"])
    main(**vars(parser.parse_args()))
