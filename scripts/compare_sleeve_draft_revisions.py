"""Compare the unedited released cuts and their edit targets at two dated GarmentCode revisions."""

import argparse
import inspect
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pygarment
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save
from trace_archived_sleeve_continuation import grade

from sewable.core.pattern import load_garmentcode

REVISIONS = (
    "ea48f2acef029a403de4bd6dcc32be47a7f433df",
    "d449629979028123a5c4dc9e732a2ec19b7fce31",
)


def run(a):
    root = a.program.resolve()
    sha = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if sha not in REVISIONS or not all(
        Path(inspect.getfile(m)).resolve().is_relative_to(root)
        for m in (MetaGarment, BodyParameters, pygarment)
    ):
        raise ValueError("Unexpected drafting code or import path")
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    if len(cases) != 24:
        raise ValueError("Expected registered designs")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "revision": sha,
            "roster": digest(reg),
            "code": digest(Path(__file__)),
            "metric": digest(
                Path(__file__).with_name("trace_archived_sleeve_continuation.py")
            ),
        },
    )
    signature = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            gid = c["gid"]
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            src = folder / (sid + "_specification.json")
            if (
                digest(src) != c["spec"]
                or digest(folder / (sid + "_design_params.yaml")) != c["design"]
            ):
                raise ValueError("Registered release changed")
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            raw = read(src)
            unedited = load_garmentcode(native_spec(gid, folder, c["truth"]))
            future = load_garmentcode(native_spec(gid, folder, c["truth"] * 1.1))
            with TemporaryDirectory(dir=a.out) as t:
                nxt = Path(t) / "continued.json"
                edit_file(src, nxt, arm, 1.1)
                scores = [
                    dict(rank=n, revision=sha, stage=stage, **grade(cut, ref))
                    for stage, cut, ref in (
                        ("before", raw, unedited),
                        ("after", read(nxt), future),
                    )
                ]
            record_json(dest, {"protocol": signature, "rows": scores})
        rec = read(dest)
        if rec["protocol"] != signature or len(rec["rows"]) != 2:
            raise ValueError("Incompatible cached grade")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "program", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
