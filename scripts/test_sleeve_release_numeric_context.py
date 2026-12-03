"""Test seed, native author controls and optimizer-version sensitivity of paired target patterns."""

import argparse
import hashlib
import inspect
import json
import random
from pathlib import Path

import numpy as np
import scipy
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from diagnose_graded_stitch_segmentation import trial
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode
from sewable.harvest.reinstantiate import _plain


def trial_rows(a, n, c):
    gid = c["gid"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    designfile = folder / (sid + "_design_params.yaml")
    bodyfile = folder / (sid + "_body_measurements.yaml")
    if digest(spec) != c["spec"] or digest(designfile) != c["design"]:
        raise ValueError("Registered target changed")
    target = load_garmentcode(read(spec))
    seed = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16)
    cache = {}
    for mode, s in (
        ("override", seed),
        ("unchanged", seed),
        ("alternate_seed", seed ^ 0xFFFF),
    ):
        if mode == "override":
            doc = native_spec(gid, folder, c["truth"])
        else:
            np.random.seed(s)
            random.seed(s)
            doc = _plain(
                MetaGarment(
                    sid, BodyParameters(str(bodyfile)), load_yaml(designfile)["design"]
                )
                .assembly()
                .spec
            )

        # Original garment assembly can permute stitch enumeration.
        canonical = dict(
            doc,
            pattern=dict(
                doc["pattern"],
                stitches=sorted(
                    doc["pattern"]["stitches"],
                    key=lambda x: json.dumps(x, sort_keys=True),
                ),
            ),
        )
        key = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
        if key not in cache:
            cache[key] = trial(load_garmentcode(doc), target)
        yield dict(
            rank=n,
            mode=mode,
            geometry_same_as_override=int(key == next(iter(cache))),
            numpy=np.__version__,
            scipy=scipy.__version__,
            **cache[key],
        )


def run(a):
    reg = a.paired / "registration.json"
    cases = read(reg)["cases"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "paired": digest(reg),
            "code": digest(Path(__file__)),
            "geometry": digest(Path(inspect.getfile(MetaGarment))),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ranks": a.ranks,
        },
    )
    rows = []
    for n in a.ranks:
        if not 1 <= n <= len(cases):
            raise ValueError("Rank outside registry")
        rows.extend(trial_rows(a, n, cases[n - 1]))
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", type=int, nargs="+", required=True)
    run(p.parse_args())
