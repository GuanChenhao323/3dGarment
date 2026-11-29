"""Repeat the clean/damaged native-gather contrast with the released bending parameter."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import yaml
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_damage_on_native_gathers import trial


def run(a):
    groups = {}
    rosters = {}
    for prepared in a.prepared:
        proto = prepared / "protocol.json"
        members = read(proto)["ids"]
        if set(members) & groups.keys():
            raise ValueError("Overlapping body or style roster")
        groups.update(dict.fromkeys(members, prepared))
        rosters[str(prepared)] = digest(proto)
    development = read(a.diagnosis / "protocol.json")["id"]
    if development not in groups or not (a.diagnosis / "matched.json").is_file():
        raise ValueError("Missing original material intervention")
    groups.pop(development)
    a.out.mkdir(parents=True, exist_ok=True)
    material = {}
    configs = {}
    for gid in groups:
        batch, body, sid = gid.split("__")
        props = a.dataset / batch / body / ("dataset_properties_" + body + ".yaml")
        if props not in configs:
            config = yaml.safe_load(a.config.read_text())
            reported = simulation_settings(props)
            bend = reported["material"]["garment_edge_ke"]
            config["sim"]["config"]["material"]["garment_edge_ke"] = bend
            if reported != config["sim"]["config"]:
                raise ValueError("The release differs in more than the bending parameter")
            path = a.out / (batch + "_" + body + "_sim.yaml")
            if not path.exists():
                with path.open("x") as f:
                    yaml.safe_dump(config, f)
            if yaml.safe_load(path.read_text()) != config:
                raise ValueError("Changed release material")
            configs[props] = {"path": str(path), "properties": digest(props), "bend": bend}
        material[gid] = configs[props]
    nominal_bend = simulation_settings(a.config)["material"]["garment_edge_ke"]
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "rosters": rosters,
                "excluded_development": development, "material": material, "nominal": digest(a.config),
                "runner": digest(Path(__file__).with_name("test_damage_on_native_gathers.py")),
                "ids": list(groups), "primary": "all four correct local choices on each released drape"})
    if a.prepare_only:
        return
    totals = {}
    for gid in list(groups)[:a.limit]:
        prepared = groups[gid]
        sid = gid.split("__")[-1]
        info = read(prepared / (sid + "_cuts.json"))
        for arm in ("nominal", "matched"):
            dest = a.out / arm
            dest.mkdir(parents=True, exist_ok=True)
            f = dest / (sid + ".json")
            if not f.exists():
                if arm == "matched" and material[gid]["bend"] == nominal_bend:
                    result = read(a.out / "nominal" / f.name)
                else:
                    opts = SimpleNamespace(out=prepared, dataset=a.dataset, texture=a.texture, system_dir=a.system_dir,
                                           config=a.config if arm == "nominal" else Path(material[gid]["path"]),
                                           simulations=None if arm == "nominal" else dest / "simulations", idle_card=True)
                    result = trial(opts, gid, info)
                record_json(f, result)
            result = read(f)
            if result["id"] != gid:
                raise ValueError("Different stored garment")
            for m, v in result["methods"].items():
                t = totals.setdefault(arm + "/" + m, {"correct": 0, "complete_intent": 0, "joint_cad": 0})
                for k in t:
                    t[k] += v[k]
    if a.limit is None or a.limit >= len(groups):
        record_json(a.out / "summary.json", {"n": len(groups), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, action="append", required=True)
    for n in ("diagnosis", "dataset", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--limit", type=int)
    run(p.parse_args())
