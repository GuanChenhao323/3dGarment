"""Recover the interrupted CPU grade without modifying the evaluator or prior records."""

import argparse
import hashlib
import json
from pathlib import Path

import grade_masked_seams as grade
from predict_stitch_program import digest, read

from sewable.gen.stitch_program import compact

PROTOCOL = "adcaacb1ab93221a278ffa0dd00c8c31847d161c396f3d91b9300400a57e8a2a"
PREFIX = "e89cc27bd7487ac95950ef2a6e460584880d9e51fcb638543f8944642f968176"


def resume(out, stamp, first, evaluate, tables):
    if (
        first
        or (out / "all").exists()
        or digest(out / "protocol.json") != PROTOCOL
        or read(out / "protocol.json") != stamp
    ):
        raise ValueError("Expected interrupted masked seam grade")
    h = hashlib.sha256()
    for i in range(1, 401):
        f = out / f"case_{i:03d}.json"
        h.update(f"{digest(f)}  {f.name}\n".encode())
    if h.hexdigest() != PREFIX:
        raise ValueError("Completed prefix does not match")

    def checked(i, name):
        if i > 400:
            return evaluate(i, name)
        row = read(out / name)
        if row.pop("rank") != i or row.pop("source") != PROTOCOL:
            raise ValueError("Wrong rank or protocol")
        if (i <= 8 or i % 100 == 0) and row != json.loads(compact(evaluate(i, name))):
            raise ValueError("Regrade mismatch")
        return row

    return grade_archive(out, stamp, False, checked, tables)


grade_archive = grade.archive
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    grade.archive = resume
    grade.run(**vars(p.parse_args()), first=False, published=False)
