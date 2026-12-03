"""Freeze the individually sized counterpart of each previously registered test design."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
import test_unseen_sleeve_covariance as scoring


def key(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_yaml(path):
    with path.open() as f:
        return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


@lru_cache(None)
def solver(folder):
    d = load_yaml(folder / ("dataset_properties_" + folder.name + ".yaml"))["sim"][
        "config"
    ]
    return key(d), key(d["material"]), d["resolution_scale"]


def register(a):
    parent = a.base / "registration.json"
    src = read(parent)
    cases = []
    meta = []
    for item in src["cases"]:
        batch, kind, sid = item["gid"].split("__")
        if kind != "default_body":
            raise ValueError("Expected a default-body reference")
        base = a.dataset / batch / kind / sid
        other = a.dataset / batch / "random_body" / sid
        fn = sid + "_design_params.yaml"
        if digest(base / fn) != item["design"] or load_yaml(base / fn) != load_yaml(
            other / fn
        ):
            raise ValueError("Authored design changed between bodies")
        name = sid + "_body_measurements.yaml"
        b0, b1 = (load_yaml(path / name)["body"] for path in (base, other))
        if b0 == b1:
            raise ValueError("Identical body measurements")
        old, new = solver(base.parent), solver(other.parent)
        meta.append(
            dict(
                ordinal=item["ordinal"],
                body=key(b1),
                same_solver=old[0] == new[0],
                same_material=old[1] == new[1],
                reference_resolution=old[2],
                resolution=new[2],
                arm_delta_mm=10 * (b1["arm_length"] - b0["arm_length"]),
            )
        )
        cases.append(
            dict(
                ordinal=item["ordinal"],
                gid="__".join((batch, "random_body", sid)),
                truth=item["truth"],
                design=digest(other / fn),
                spec=digest(other / (sid + "_specification.json")),
            )
        )
    if len(cases) != a.expected_count or not cases:
        raise ValueError("Missing registered counterpart")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "registration.json",
        dict(
            source=digest(Path(scoring.__file__)),
            registrar=digest(Path(__file__)),
            parent=digest(parent),
            split=src["split"],
            cases=cases,
            pairing=meta,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--expected-count",type=int,default=12)
    register(p.parse_args())
