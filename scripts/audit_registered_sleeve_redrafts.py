"""Replay the natural-cut redraft controls on an explicitly registered test block."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_natural_sleeve_redrafts import case
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save


def audit(dataset, study, output):
    cases = read(study / "registration.json")["cases"]
    baseline = {
        int(r["rank"]): r
        for r in table(study / "test_scores.csv")
        if r["rule"] == "supplied"
    }
    if set(baseline) != set(range(1, len(cases) + 1)):
        raise ValueError("Incomplete registered controls")
    rows = []
    for rank, c in enumerate(cases, 1):
        folder = dataset.joinpath(*c["gid"].split("__"))
        for suffix, key in (
            ("_specification.json", "spec"),
            ("_design_params.yaml", "design"),
        ):
            if digest(folder / (folder.name + suffix)) != c[key]:
                raise ValueError("Registered design changed")
        if abs(float(baseline[rank]["choice"]) - c["truth"]) > 1e-10:
            raise ValueError("Different source coefficient")
        with TemporaryDirectory(dir=output.parent) as td:
            rows.extend(
                case(c["gid"], folder, rank, c["truth"], Path(td), baseline[rank])
            )
    save(output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "output"):
        p.add_argument(name, type=Path)
    audit(**vars(p.parse_args()))
