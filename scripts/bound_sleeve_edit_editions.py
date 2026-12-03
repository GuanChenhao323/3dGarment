"""Check whether two source-compatible numerical editions imply incompatible selective-edit targets."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from calibrate_sleeve_redraft_on_source import candidate
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_selective_sleeve_edit import score_cut, separate
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def draft_versions(a, root, version):
    if scipy.__version__ != version:
        raise ValueError(f"Expected {version}, received {scipy.__version__}")
    root.mkdir()
    for n, c in enumerate(read(a.study / "registration.json")["cases"], 1):
        original, path = candidate(c, a.dataset)
        source = root / f"source{n}.json"
        record_json(source, original)
        passed, status = score_cut(source, load_garmentcode(read(path)), True)
        target = native_spec(c["gid"], path.parent, min(1.2, c["truth"] + 0.05))
        record_json(root / f"target{n}.json", target)
        record_json(
            root / f"score{n}.json", {"source_pass": passed, "source_status": status}
        )
        source.unlink()


def run(a):
    reg = a.study / "registration.json"
    roster = read(reg)
    if (
        roster["start_after"] != 2699
        or roster["screened"] != 1200
        or len(roster["cases"]) != 41
    ):
        raise ValueError("Expected the registered 41 gathered releases")
    if a.stage == "older":
        draft_versions(a, a.out, "1.14.1")
        return
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(reg),
            "code": digest(Path(__file__)),
            "versions": ["1.15.3", "1.14.1"],
            "reference": "independent published source; future is unobserved, assessed across two executable versions with author coefficient",
            "primary": "both source fits accepted and future targets separated by over 6 mm lower bound; retain unscorable comparisons",
            "numpy": np.__version__,
        },
    )
    with TemporaryDirectory(dir=a.out) as td:
        root = Path(td)
        current, older = root / "current", root / "older"
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(a.older_lib.resolve()), env.get("PYTHONPATH", "")]
        )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "older",
                str(a.dataset),
                str(a.study),
                str(older),
            ],
            check=True,
            env=env,
        )
        draft_versions(a, current, "1.15.3")
        results = []
        for n, c in enumerate(roster["cases"], 1):
            x, y = [read(r / f"score{n}.json") for r in (current, older)]
            p, q = [
                load_garmentcode(read(r / f"target{n}.json")) for r in (current, older)
            ]
            lo, hi = separate(p, q)
            possible = x["source_pass"] + y["source_pass"]
            results.append(
                {
                    "rank": n,
                    "declared_q": c["truth"],
                    "current_source": x["source_pass"],
                    "older_source": y["source_pass"],
                    "current_status": x["source_status"],
                    "older_status": y["source_status"],
                    "compatible_editions": possible,
                    "future_lower_mm": lo,
                    "future_upper_mm": hi,
                    "incompatible_targets": int(lo > 6),
                    "both_fit_and_conflict": int(possible == 2 and lo > 6),
                }
            )
        save(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("compare", "older"))
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--older-lib", type=Path)
    a = p.parse_args()
    if a.stage == "compare" and not a.older_lib:
        p.error("Provide the alternate SciPy directory")
    run(a)
