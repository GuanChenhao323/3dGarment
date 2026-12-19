"""Follow each out-of-tolerance reference join to its final sampled 3D gaps."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare
from paired8_transfer import load_sources, residual, survivors
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.xpbd import seam_alignment

SOURCE = "5ebea588016eaf7ed8173b11da39cea18bc7531f7983edbcfbe9b297e68b40dd"
PLAN = Path("docs/discordant-seams.md")
FIELDS = ("residual", "mean_gap", "max_gap")


def gaps(folder, pattern, state):
    path = folder / "pattern.npz"
    if read(folder / "audit.json")["xpbd"]["sha256"] != digest(path):
        raise ValueError("Changed simulation")
    mesh = mesh_pattern(pattern, 25, use_triangle=True)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(mesh.rest_2d, data["rest"])
        np.testing.assert_array_equal(mesh.faces, data["faces"])
        final = data["final"]
        np.testing.assert_array_equal(
            final.astype(data["history"].dtype),
            data["history"][list(data["frames"]).index(239)],
        )
    mean, high = seam_alignment(final, mesh)
    if (
        round(1000 * float(np.mean(mean))) != state["seam_mean_um"]
        or round(1000 * float(np.max(high))) != state["seam_max_um"]
    ):
        raise ValueError("Different final gaps")
    result = {}
    for (a, b, flip), s, v, m in zip(
        mesh.stitch_refs, pattern.stitches, mean, high, strict=True
    ):
        key = pair(a, b)
        if (a, b, flip) != (tuple(s.a), tuple(s.b), bool(s.flip)) or key in result:
            raise ValueError("Changed or duplicate seam")
        result[key] = (v, m)
    return result


def affected(bad, errors, dist):
    if not bad or not set(bad) <= errors.keys() or errors.keys() != dist.keys():
        raise ValueError("Incomplete mapping")
    means = [dist[k][0] for k in bad]
    return {
        "residual": round(1000 * float(np.mean([errors[k] for k in bad]))),
        "mean_gap": round(1000 * float(np.mean(means))),
        "max_gap": round(1000 * max(dist[k][1] for k in bad)),
        "largest": int(max(means) == max(v[0] for v in dist.values())),
    }


def evaluate(root, j, p, prepare_pair, source):
    _, get, raw, cases, texts, truth = source
    i = p["rank"]
    d, g, _ = get(i)
    selected = survivors(i, d, g, raw, cases[i - 1], texts, truth[i - 1])[
        "program_" + p["winner"]
    ]
    requests = {pair(*o[1:3]): o for o in selected[2]}
    if len(requests) != len(selected[2]):
        raise ValueError("Aliased request")
    shapes = prepare_pair(i)
    yes = p["winner"]
    no = ARMS[1 - ARMS.index(yes)]
    check = g["results"]["program_" + no]
    row = {
        "rank": i,
        "previous": p["previous"],
        "cut": int(check["t1_fail"] > 0),
        "remapped": int(bool(check["lost"] or check["reassigned"])),
        "missing": int(any(p[arm] is None for arm in ARMS)),
        "over": int(check["over"] > 0),
        "seams": int(check["over"]),
        "n": len(requests),
    }
    if row["missing"]:
        return row
    errors = {
        arm: {k: residual(shapes[arm], o) for k, o in requests.items()} for arm in ARMS
    }
    bad = [k for k, v in errors[no].items() if v > 3]
    if any(v > 3 for v in errors[yes].values()) or len(bad) != row["seams"]:
        raise ValueError("Changed failures")
    if not bad:
        return row
    row["addresses"] = [[list(a), list(b)] for a, b in bad]
    for tag, arm in (("verified", yes), ("unverified", no)):
        folder = (
            root / "paired8_assembly" / ("parent" if arm == "emitted" else arm)
            if p["previous"]
            else root / "discordant_assembly" / f"{j:02d}_{arm}"
        )
        row[tag] = affected(bad, errors[arm], gaps(folder, shapes[arm], p[arm]))
    return row


def tables(rows):
    out = []
    for label, group in (
        ("all", rows),
        ("additional", [r for r in rows if not r["previous"]]),
    ):
        valid = [r for r in group if "verified" in r]
        for k in FIELDS:
            a = [r["verified"][k] for r in valid]
            b = [r["unverified"][k] for r in valid]
            delta = [i - j for i, j in zip(a, b, strict=True)]
            out.append(
                {
                    "cohort": label,
                    "metric": k,
                    "n": len(group),
                    **{
                        name: sum(r[name] for r in group)
                        for name in ("cut", "remapped", "missing", "over", "seams")
                    },
                    "eligible": len(valid),
                    "largest": sum(r["unverified"]["largest"] for r in valid),
                    "verified_um": median(a) if a else "",
                    "unverified_um": median(b) if b else "",
                    "difference_um": median(delta) if delta else "",
                    "lower": sum(d < 0 for d in delta),
                    "tie": delta.count(0),
                    "higher": sum(d > 0 for d in delta),
                }
            )
    return {"discordant_seams.csv": out}


def run(val, adr, refs, root, first, published):
    meta, _, prepare_pair = prepare(val, adr, refs, root)
    folder = root / "discordant_assembly"
    prior, hashes = inputs(folder, "all", "discordant_assembly")
    if (
        prior != meta
        or digest(folder / "all/done.json") != SOURCE
        or any(digest(folder / k) != v for k, v in hashes.items())
    ):
        raise ValueError("Prior trajectories changed")
    data = read(folder / "outcomes.json")
    if sorted([[p["rank"], p["winner"]] for p in data]) != meta["selected"] or [
        p["rank"] for p in data if p["previous"]
    ] != [meta["example"]]:
        raise ValueError("Changed sample")
    source = load_sources(val, adr, refs)
    out = root / "discordant_seams"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": SOURCE,
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "discordant_assembly",
                "paired8_transfer",
                "compare_visible_repairs",
                "repair_rectangular_panels",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = [
        evaluate(root, j, p, prepare_pair, source)
        for j, p in enumerate(data[:1] if first else data)
    ]
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(out, "first" if first else "all", {path.name: digest(path)}, extra)
    for k, values in extra.items():
        f = out / "all" / k
        if (
            f.read_bytes() != render(values)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Wrong table")
        print(k, digest(f))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
