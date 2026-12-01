"""Reopen both native recipients' files after encoding one common fullness symbol."""

import argparse
import csv
import io
import json
import math
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_profile_code import MIN_CHANGE
from edit_repaired_cuff_fullness import redraft_spec
from receive_paired_cuff import main as command
from test_cuff_wrist_memory import dimensions, roster
from test_hidden_sleeve_length import solver_hash


def replay(
    dirs, sid, output, probe_calibration=False, policy="uniform-response", rounded=False
):
    cfgs = [
        yaml.safe_load((d / (sid + "_design_params.yaml")).read_text())["design"]
        for d in dirs
    ]
    if cfgs[0] != cfgs[1]:
        raise ValueError("Different paired programs")
    cfg = cfgs[0]
    bodies = [BodyParameters(str(d / (sid + "_body_measurements.yaml"))) for d in dirs]
    wrists = [10 * b["wrist"] for b in bodies]
    openings = [dimensions(redraft_spec(sid, b, cfg, 1))[0] for b in bodies]
    lower, upper = cfg["sleeve"]["cuff"]["top_ruffle"]["range"]
    lo, hi = (
        1 / upper,
        min(MIN_CHANGE / lower, *(w / l for w, l in zip(wrists, openings, strict=True)))
        * (1 - 1e-8),
    )
    if hi <= lo:
        return []
    rows = []
    with TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        sources = [tmp / "first.json", tmp / "second.json"]
        packet = tmp / "response.bin"
        out = tmp / "out.json"
        shared = [
            *map(str, sources),
            "--wrists-mm",
            *map(str, wrists),
            "--fullness-range",
            str(lower),
            str(upper),
        ]
        for name, z in (("low", lo), ("middle", (lo + hi) / 2), ("high", hi)):
            cfg = deepcopy(cfgs[0])
            cfg["sleeve"]["cuff"]["top_ruffle"]["v"] = 1 / z
            for b, file in enumerate(sources):
                original = redraft_spec(sid, bodies[b], cfg, 1.0)
                if not file.exists():
                    file.write_text(json.dumps(original, allow_nan=False))
                if solver_hash(original) != solver_hash(json.loads(file.read_bytes())):
                    raise ValueError("Common incoming file differs across histories")
            if rounded:
                options = ["--ruler-mm", "5", "--bits", "3"]
                response = io.StringIO()
                with redirect_stdout(response):
                    command(["probe", *shared, *options])
                request = json.loads(response.getvalue())
                body = bodies[request["body"]]
                calibrated = dimensions(
                    redraft_spec(sid, body, cfg, request["change"])
                )[1]
                mark = 5 * math.floor(calibrated / 5 + 0.5)
                command(
                    [
                        "record",
                        *shared,
                        *options,
                        "--reading-mm",
                        str(mark),
                        "-o",
                        str(packet),
                    ]
                )
            elif probe_calibration:
                response = io.StringIO()
                with redirect_stdout(response):
                    command(["probe", *shared, "--policy", policy])
                request = json.loads(response.getvalue())
                b, change = request["body"], request["change"]
                if b not in (0, 1) or change != MIN_CHANGE:
                    raise ValueError("Invalid native calibration request")
                calibration = tmp / "calibration.json"
                native = redraft_spec(sid, bodies[b], cfg, change)
                calibration.write_text(json.dumps(native, allow_nan=False))
                command(
                    [
                        "record",
                        *shared,
                        "--policy",
                        policy,
                        "--calibration",
                        str(calibration),
                        "-o",
                        str(packet),
                    ]
                )
                calibration.unlink()
                if policy == "first-release":
                    oracle = tmp / "audit-only.bin"
                    command(
                        ["record", *shared, "--fullness", str(1 / z), "-o", str(oracle)]
                    )
                    if packet.read_bytes() != oracle.read_bytes():
                        raise ValueError(
                            "Single native probe disagrees with the authored symbol"
                        )
                    oracle.unlink()
            else:
                command(
                    ["record", *shared, "--fullness", str(1 / z), "-o", str(packet)]
                )
            if packet.stat().st_size != 17:
                raise ValueError("Wrong on-disk packet size")
            for b, body in enumerate(bodies):
                for c in (1.0, 0.95, MIN_CHANGE):
                    command(
                        [
                            "grade",
                            *shared,
                            "--record",
                            str(packet),
                            "--body",
                            str(b),
                            "--change",
                            str(c),
                            "-o",
                            str(out),
                        ]
                    )
                    actual = json.loads(out.read_bytes())
                    out.unlink()
                    target = redraft_spec(sid, body, cfg, c)
                    if c == 1 and solver_hash(actual) != solver_hash(target):
                        raise ValueError("Identity changed")
                    if (
                        rounded
                        and abs(dimensions(actual)[1] - dimensions(target)[1])
                        > request["bound_mm"] + 1e-5
                    ):
                        raise ValueError(
                            "Written native file exceeded the rounded calibration bound"
                        )
                    rows.append(
                        {
                            "variant": name,
                            "body": b,
                            "change": c,
                            "bytes": 17,
                            "error_mm": abs(
                                dimensions(actual)[1] - dimensions(target)[1]
                            ),
                        }
                    )
            packet.unlink()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "assembly", "fresh", "data", "out"):
        p.add_argument(n, type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--probe-calibration", action="store_true")
    source.add_argument("--rounded", action="store_true")
    p.add_argument(
        "--policy",
        choices=("uniform-response", "first-release"),
        default="uniform-response",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    with (a.out / "scores.csv").open("x", newline="") as f:
        writer = None
        for cohort in ("broad", "replication", "fresh"):
            count = 0
            for pos, (batch, shape, sid) in roster(a.root, cohort, a.assembly, a.fresh):
                if shape != "default_body":
                    raise ValueError("Unexpected starting body")
                rows = replay(
                    [a.data / batch / s / sid for s in (shape, "random_body")],
                    sid,
                    a.out,
                    probe_calibration=a.probe_calibration,
                    policy=a.policy,
                    rounded=a.rounded,
                )
                if not rows:
                    continue
                for r in rows:
                    row = {"cohort": cohort, "position": pos, **r}
                    if writer is None:
                        writer = csv.DictWriter(f, list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                count += 1
                if count == 2:
                    break
            if count != 2:
                raise ValueError("Missing registered file-replay garments")
