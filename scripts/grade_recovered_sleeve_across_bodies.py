"""Grade onto a second body from a coded repair of an equalized source, hiding its original coefficient."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import pack, repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from measure_sleeve_redraft_alternatives import dimensions
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def sources(a):
    if scipy.__version__ != "1.15.3":
        raise ValueError(
            "Use the registered current environment to create the one shared receipt"
        )
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    reg = a.study / "registration.json"
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(reg),
            "code": digest(Path(__file__)),
            "scipy": scipy.__version__,
            "fault": "same current-environment equalized source for both grade candidates",
        },
    )
    for n, c in enumerate(read(reg)["cases"], 1):
        gid = c["gid"]
        f = a.dataset.joinpath(*gid.split("__"))
        sid = f.name
        path = f / (sid + "_specification.json")
        if (
            digest(path) != c["spec"]
            or digest(f / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered source changed")
        arm = (
            10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        msg = None
        q = None
        passed = 0
        raw = native_spec(gid, f, 1.0)
        ref = load_garmentcode(read(path))
        with TemporaryDirectory(dir=a.out) as td:
            inc = Path(td) / "in.json"
            inc.write_text(json.dumps(raw))
            dest = Path(td) / "out.json"
            try:
                msg = pack(path)
                repair(inc, msg, arm, dest)
            except ValueError as ex:
                if "cannot be represented" not in str(
                    ex
                ) and "Message length" not in str(ex):
                    raise
            if dest.exists():
                recovered = read(dest)
                q = ratio(canonical(load_garmentcode(recovered)))
                passed = score(recovered, ref)["full"]
        results.append(
            {
                "rank": n,
                "ordinal": c["ordinal"],
                "bits": len(msg) if msg else 0,
                "supported": int(q is not None),
                "q": q,
                "source_pass": passed,
                "equalized_source_pass": score(raw, ref)["full"],
            }
        )
    save(a.out / "recovered.csv", results)


def draft(a):
    a.out.mkdir(parents=True, exist_ok=True)
    reg = a.paired / "registration.json"
    registry = read(reg)
    if registry["parent"] != read(a.recovered / "protocol.json")["source"]:
        raise ValueError("Wrong source group")
    with (a.recovered / "recovered.csv").open(newline="") as f:
        src = list(csv.DictReader(f))
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(a.recovered / "recovered.csv"),
            "paired": digest(reg),
            "script": digest(Path(__file__)),
            "scipy": scipy.__version__,
        },
    )
    rows = []
    tapes = []
    for n, (c, r) in enumerate(zip(registry["cases"], src, strict=True), 1):
        if n != int(r["rank"]) or c["ordinal"] != int(r["ordinal"]):
            raise ValueError("Cohort changed")
        gid = c["gid"]
        f = a.dataset.joinpath(*gid.split("__"))
        sid = f.name
        path = f / (sid + "_specification.json")
        if (
            digest(path) != c["spec"]
            or digest(f / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Target edition changed")
        arm = (
            10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        q = float(r["q"]) if r["supported"] == "1" else None
        candidate = native_spec(gid, f, q) if q is not None else None
        measurements = dimensions(load_garmentcode(candidate), arm) if candidate else {}
        ref = load_garmentcode(read(path))
        g = score(candidate, ref)
        sources = {"candidate": measurements}
        if a.reference:
            sources["reference"] = dimensions(ref, arm)
        for label, items in sources.items():
            tapes.extend(
                {"rank": n, "source": label, "feature": k, "mm": v}
                for k, v in (items or {"unavailable": None}).items()
            )
        rows.append(
            {
                "rank": n,
                "scipy": scipy.__version__,
                "source_pass": r["source_pass"],
                "target_status": g["status"],
                "target_pass": g["full"],
                "target_sleeve_mm": g["sleeve_mm"],
            }
        )
    save(a.out / "scores.csv", rows)
    save(a.out / "readings.csv", tapes)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("source")
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("target")
    for k in ("dataset", "paired", "recovered", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", action="store_true")
    a = cmd.parse_args()
    if a.stage == "source":
        sources(a)
    else:
        draft(a)
