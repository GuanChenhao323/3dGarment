"""Evaluate the same published StEm-Net head on the registered independent sleeve test."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def predict(a):
    import torch
    from predict_stemnet_released_profiles import infer, factor
    from test_stemnet_cap_drapes import (
        digest,
        model_context,
        read,
        weight_digest,
        write_once,
    )

    protocol = a.study / "registration.json"
    old = read(a.root / "stemnet_0" / "protocol.json")
    hashes = dict(
        weights_md5=weight_digest(a),
        body=digest(a.body),
        model_source=digest(a.source / "models.py"),
    )
    if any(old[k] != v for k, v in hashes.items()):
        raise ValueError("Different model, body or weights")
    a.out.mkdir(exist_ok=True)
    write_once(
        a.out / "protocol.json",
        dict(
            **hashes,
            registration=digest(protocol),
            device="cpu",
            threads=1,
            encoder=digest(Path(__file__).with_name("test_stemnet_cap_drapes.py")),
        ),
    )
    torch.set_num_threads(1)
    model, params, normalizer = model_context(a, device="cpu")
    rows = []
    for rank, c in enumerate(read(protocol)["cases"], 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        mesh = folder / (folder.name + "_sim.ply")
        for i in (0, 1):
            name = f"released{i}"
            v = factor(
                infer(
                    a.out / f"labels_{rank}_{i}.json",
                    mesh,
                    gid + "/" + name,
                    model,
                    params,
                    normalizer,
                )
            )
            rows.append(
                dict(
                    rank=rank,
                    ordinal=c["ordinal"],
                    sample=i,
                    direct=v,
                    bounded=None if v is None else min(1.2, max(1.0, v)),
                )
            )
    save(a.out / "heads.csv", rows)


def grade(a):
    from edit_matched_cap_intents import read
    from localize_sleeve_damage import digest
    from resolve_plain_sleeve_reach import table
    from test_transverse_sleeve_tape import released_task

    roster = a.study / "registration.json"
    if read(a.out / "protocol.json")["registration"] != digest(roster):
        raise ValueError("Mismatched roster")
    candidates = table(a.out / "heads.csv")
    controls = {
        int(r["rank"]): r
        for r in table(a.study / "test_scores.csv")
        if r["rule"] == "both"
    }
    rows = []
    for rank, c in enumerate(read(roster)["cases"], 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        limited = [r for r in candidates if int(r["rank"]) == rank]
        if [int(r["sample"]) for r in limited] != [0, 1] or any(
            int(r["ordinal"]) != c["ordinal"] for r in limited
        ):
            raise ValueError("Mismatched sampling")
        ctrl = controls[rank]
        with TemporaryDirectory(dir=a.out) as work:
            _, _, test = released_task(
                gid, folder, c["truth"], Path(work), program_bounds=True
            )
            if test(float(ctrl["choice"]) if ctrl["choice"] else None) != (
                int(ctrl["repair"]),
                int(ctrl["edit"]),
            ):
                raise ValueError("Two-width control did not reproduce")
            for r in limited:
                for mode in ("direct", "bounded"):
                    v = float(r[mode]) if r[mode] else None
                    rep, edit = test(v)
                    rows.append(
                        dict(
                            rank=rank,
                            ordinal=c["ordinal"],
                            sample=r["sample"],
                            method=mode,
                            truth=c["truth"],
                            choice=v,
                            repair=rep,
                            edit=edit,
                            joint=rep * edit,
                        )
                    )
    save(a.out / "graded.csv", rows)


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for mode in ("predict", "grade"):
        cmd = sub.add_parser(mode)
        keys = ("root", "source", "weights", "body") if mode == "predict" else ()
        for k in ("study", "dataset", "out", *keys):
            cmd.add_argument(k, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    (predict if a.phase == "predict" else grade)(a)
