"""Hold the receipt-precision sizing solver fixed while changing only its proposed seam relations."""

import argparse
from pathlib import Path

from fit_rectangle_seam_constraints import disk_editor
from project_marked_rectangle import project_panels
from test_seams_after_coordinate_repair import run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cohort", choices=["original", "broad", "replication", "fresh", "fresh-broad"]
    )
    for k in ("root", "study", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    sources = {"disk_model": "v2", "disk_equal": "equal", "disk_declared": "declared"}
    run(
        a.root,
        a.study,
        a.out,
        a.cohort,
        editor=project_panels,
        other_editors={k: disk_editor() for k in sources},
        other_relations=sources,
    )
