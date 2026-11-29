"""Isolate collapsed-edge reconstruction on the original support-mask geometry arms."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_localized_drape_cohort import link
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import reopen


def prepare(study, failures, out):
    roster = json.loads((study / "roster.json").read_text())
    ids = []
    for gid in roster["selected"]:
        sid = gid.split("__")[-1]
        trace = failures / (sid + ".json")
        if not trace.exists():
            continue
        observed = json.loads(trace.read_text())
        if not observed.get("failures"):
            continue
        dirs = out / sid
        source = study / sid
        name = sid + "_specification.json"
        fixed = {}
        for arm in ("raw", "generator", "named_edges"):
            raw = (source / arm / name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if observed["protocol"]["cad"][arm] != digest:
                raise ValueError("Changed source draft")
            spec, edits = reopen(json.loads(raw), 0.5)
            fixed[arm] = spec, edits, digest
        if not fixed["raw"][1] or any(
            edits != fixed["raw"][1] for _, edits, _ in fixed.values()
        ):
            continue
        ids.append(gid)
        for arm, (spec, edits, digest) in fixed.items():
            directory = dirs / arm
            directory.mkdir(parents=True, exist_ok=True)
            record_json(directory / name, spec)
            record_json(
                directory / "export.json",
                {
                    "parent_sha256": digest,
                    "reopened": [list(edge) for edge in edits],
                    "size_mm": 0.5,
                },
            )
        parent = out / "simulations" / sid
        parent.mkdir(parents=True, exist_ok=True)
        link(study / "simulations" / sid / "native", parent / "native")
        link(source / "groups.json", dirs / "groups.json")
    if not ids:
        raise ValueError(
            "No previously failed support case with a common collapsed edge"
        )
    record_json(
        out / "roster.json",
        {
            "selected": ids,
            "source_population": roster["selected"],
            "config": roster["config"],
        },
    )
    id_file = out / "ids.txt"
    content = "".join(i + "\n" for i in ids)
    if id_file.exists() and id_file.read_text() != content:
        raise ValueError("Changed selection")
    if not id_file.exists():
        id_file.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "failures", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    prepare(a.study, a.failures, a.out)
