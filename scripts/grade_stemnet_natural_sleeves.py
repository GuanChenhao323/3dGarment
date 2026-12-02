"""Evaluate both point samples from the pretrained head with the same natural-target editor."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import table
from test_transverse_sleeve_tape import released_task


def run(a):
    reg = read(a.root / (a.block + "_prior128") / "registration.json")
    controls = {
        int(r["rank"]): r
        for r in table(a.geometry)
        if r["block"] == a.block
        and r["step"] == "5"
        and r["source"] == "geo_surface"
        and r["method"] == "absolute"
    }
    heads = table(a.head)
    keys = {(int(r["rank"]), int(r["sample"])) for r in heads if r["block"] == a.block}
    if (
        keys != {(rank, j) for rank in controls for j in (0, 1)}
        or len(keys) != len(heads)
        or not keys
    ):
        raise ValueError("Wrong or incomplete point-sample roster")
    for rank, c in controls.items():
        gid = reg["cases"][rank - 1]
        sid = gid.split("__")[-1]
        folder = a.dataset.joinpath(*gid.split("__"))
        path = folder / (sid + "_design_params.yaml")
        truth = float(
            yaml.safe_load(path.read_text())["design"]["sleeve"]["connect_ruffle"]["v"]
        )
        if (
            truth != float(c["truth"])
            or digest(path) != reg["native"][gid]["design_hash"]
        ):
            raise ValueError("Changed target")
        with TemporaryDirectory(dir=a.output.parent) as td:
            _, _, grade = released_task(
                gid, folder, truth, Path(td), program_bounds=True
            )
            control = float(c["choice"]) if c["choice"] else None
            if grade(control) != (int(c["repair"]), int(c["edit"])):
                raise ValueError("Profile failed to reproduce")
            for r in heads:
                if int(r["rank"]) != rank:
                    continue
                for mode in ("direct", "bounded"):
                    v = float(r[mode]) if r[mode] else None
                    rep, edit = grade(v)
                    yield dict(
                        block=a.block,
                        rank=rank,
                        sample=r["sample"],
                        split=r["split"],
                        method=mode,
                        truth=truth,
                        choice=v,
                        repair=rep,
                        edit=edit,
                        joint=rep * edit,
                        profile_choice=control,
                        profile_joint=c["joint"],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "head", "geometry", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--block", required=True)
    a = p.parse_args()
    rows = list(run(a))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
