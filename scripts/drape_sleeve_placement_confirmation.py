"""Paired CPU drapes of the first four trackable designs in the registered confirmation order."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import warp
import yaml
from diagnose_native_gather_drape import simulation_settings
from drape_indistinguishable_sleeves import errors, tracks, solve
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from place_graded_cuff import move_sleeves
from prepare_recovered_drapes import record_json
from register_sleeve_repair_placement import geometry
from resolve_plain_sleeve_reach import table


def main(a):
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    cpu = read(a.cpu / "protocol.json")
    lib = Path(warp.__file__).resolve().parent / "bin"
    for p, key in (
        (sim, "native"),
        (lib / "warp.so", "warp_core"),
        (lib / "warp-clang.so", "cpu_compiler"),
    ):
        if digest(p) != cpu[key]:
            raise ValueError("Different native CPU build")
    coverage = table(a.tracking / "coverage.csv")
    ranks = [int(r["rank"]) for r in coverage if r["status"] == "complete"][:4]
    if len(coverage) != 24 or len(ranks) != 4:
        raise ValueError("Expected registered 24-design coverage")
    cases = read(a.study / "registration.json")["cases"]
    choices = {
        int(r["rank"]): float(r["choice"])
        for r in table(a.study / "four/scores.csv")
        if r["receipt"] == "excess" and r["policy"] == "diagonal"
    }
    prior = table(a.tracking / "scores.csv")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        dict(
            ranks=ranks,
            coverage=digest(a.tracking / "coverage.csv"),
            scores=digest(a.tracking / "scores.csv"),
            cases=digest(a.study / "registration.json"),
            code=digest(Path(__file__)),
            cpu=digest(a.cpu / "protocol.json"),
            system=digest(a.system / "system.json"),
            texture=digest(a.texture),
            body=digest(a.body),
            template=digest(a.template),
            primary="mean symmetric distance on four distal material edges after simulation; inherited vs follow, estimated fullness, opposite native release repeats",
            starts=2,
        ),
    )
    final = []
    for rank in ranks:
        c = cases[rank - 1]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        published = folder / (sid + "_specification.json")
        if (
            digest(published) != c["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered release changed")
        body = yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]
        mean = yaml.safe_load(a.body.read_text())["body"]
        if (
            len(mean) < 20
            or a.body.stem != "mean_all"
            or any(body.get(k) != v for k, v in mean.items())
        ):
            raise ValueError("Wrong avatar")
        arm = 10 * body["arm_length"]
        w = a.out / str(rank)
        w.mkdir(exist_ok=True)
        cfg = yaml.safe_load(a.template.read_text())
        cfg["sim"]["config"] = simulation_settings(
            folder.parent / "dataset_properties_default_body.yaml"
        )
        phys = w / "matched.yaml"
        if not phys.exists():
            with phys.open("x") as file:
                yaml.safe_dump(cfg, file)
        if yaml.safe_load(phys.read_text()) != cfg:
            raise ValueError("Changed release physics")
        paths = {}
        for k in ("source", "native", "inherited", "follow"):
            paths[k] = w / k / published.name
            paths[k].parent.mkdir(exist_ok=True)
        registered_spec(
            paths["source"], native_spec(c["gid"], folder, 1.2), create=True
        )
        registered_spec(paths["native"], read(published), create=True)

        with TemporaryDirectory(dir=w) as tmp:
            fresh = Path(tmp) / published.name
            edit_file(
                paths["source"],
                fresh,
                arm,
                choices[rank],
                absolute=True,
                program_bounds=True,
            )
            registered_spec(paths["inherited"], read(fresh), create=True)
        update = move_sleeves(
            read(paths["source"]), read(paths["inherited"]), cap_mode="follow"
        )
        if geometry(update) != geometry(read(paths["inherited"])):
            raise ValueError("Placement changed cut or stitches")
        registered_spec(paths["follow"], update, create=True)
        kinds = ("native", "inherited", "follow")
        knots = {
            k: tracks(paths[k], arm, cfg["sim"]["config"]["resolution_scale"], w)
            for k in kinds
        }
        for k in kinds[1:]:
            old = next(
                r
                for r in prior
                if int(r["rank"]) == rank
                and (r["task"], r["policy"], r["placement"])
                == ("repair_release", "estimated", k)
            )
            delta = errors(knots[k], knots["native"])
            if any(abs(delta[part] - float(old[part])) > 1e-6 for part in delta):
                raise ValueError("Initial material-curve replay failed")
        record_json(
            w / "protocol.json",
            dict(
                config=digest(phys),
                cuts={k: digest(paths[k]) for k in kinds},
                choice=choices[rank],
            ),
        )
        if a.phase == "prepare":
            continue
        curves = {}
        stats = {}
        for i in (0, 1):
            for k in kinds:
                curves[k, i], stats[k, i] = solve(
                    a, k, i, paths[k], sim, phys, knots[k], sid
                )
        rows = [
            dict(
                rank=rank,
                placement=k,
                repeat=i,
                quality=stats[k, i],
                target_quality=stats["native", 1 - i],
                **errors(curves[k, i], curves["native", 1 - i]),
            )
            for i in (0, 1)
            for k in kinds
        ]
        record_json(w / "final.json", rows)
        final.extend(rows)
    if a.phase == "run":
        record_json(a.out / "final.json", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "run"))
    for key in (
        "dataset",
        "study",
        "tracking",
        "template",
        "texture",
        "system",
        "cpu",
        "body",
        "out",
    ):
        p.add_argument(key, type=lambda s: Path(s).resolve())
    main(p.parse_args())
