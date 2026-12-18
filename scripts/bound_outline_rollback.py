"""Count verified gains that cannot improve by shortening a zero displacement."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from integrate_paired_outlines import DRAW, SOURCE, diff
from paired_fidelity import P
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature

PRIOR = "07d8e1d8f4c35a3ae765514ecb4944deb6a3ec6df5454e72bb0c11bd9b81219e"


def motion(versions, k):
    v = versions[k]
    if "owner" in v:
        v = versions[v["owner"]]
    if v["status"] != "ok" or not 0 <= v["motion"] <= 10.00001:
        raise ValueError("Changed movement")
    return v["motion"]


def evaluate(item, versions, scores):
    e = motion(versions, "emitted")
    q = motion(versions, "equal")
    s = item["scores"]
    for k, m in (("emitted", e), ("equal", q)):
        if not m and s[k] != s["raw"]:
            raise ValueError("Change without displacement")
    return {
        "gain": item["event"] == "gain",
        "verified": item["verified"],
        "drop": all(diff(item, k) < 0 for k in ("fixed", "integral", "raster")),
        "emitted_static": int(e == 0),
        "equal_static": int(q == 0),
        "raw_pass": scores["program_raw"]["t2"],
        "raw_verified": scores["program_raw"]["verified"],
        "raw_recovers": int(s["raw"]["fixed"] >= s["equal"]["fixed"]),
        "equal_better_raw": int(s["equal"]["fixed"] > s["raw"]["fixed"]),
        "emitted_below_raw": int(s["emitted"]["fixed"] < s["raw"]["fixed"]),
        "gap": diff(item, "fixed"),
        "vs_raw": diff(item, "fixed", "emitted", "raw"),
        "equal_vs_raw": diff(item, "fixed", "equal", "raw"),
    }


def tables(rows):
    out = []
    for tag, n in (("gain", 22), ("persistent", 14), ("loss", 10)):
        seq = [
            r["result"]
            for r in rows
            if (
                r["result"]["gain"] == (tag != "loss")
                and (tag != "persistent" or r["result"]["drop"])
            )
        ]
        if len(seq) != n:
            raise ValueError("Wrong support")
        for k in ("all", "moving", "static"):
            g = [
                v
                for v in seq
                if k == "all" or (k == "static") == bool(v["emitted_static"])
            ]
            out.append(
                {
                    "support": tag,
                    "mode": k,
                    "n": len(g),
                    **{
                        field: sum(v[field] for v in g)
                        for field in seq[0]
                        if field != "gain"
                    },
                    "raw_keeps_verified": sum(
                        v["raw_recovers"] * v["raw_verified"] for v in g
                    ),
                }
            )
    return {"outline_rollback_counts.csv": out}


def run(root, draw, first, published):
    private(root)
    old = root / "outline_integral"
    audit = root / "paired_fidelity"
    dst = root / "outline_rollback"
    a, idx = inputs(old, "all", "integrate_paired_outlines")
    _, ff = inputs(draw, "all", "project_stitch_addresses")
    _, gg = inputs(audit, "all", "paired_fidelity")
    if (
        digest(old / "all/done.json"),
        digest(draw / "all/done.json"),
        digest(audit / "all/done.json"),
    ) != (PRIOR, DRAW, SOURCE):
        raise ValueError("Changed input")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**a["helpers"], **signature(("integrate_paired_outlines",))},
        "prior": PRIOR,
    }
    if not first:
        meta, files = inputs(dst, "all" if published else "first", Path(__file__).stem)
        if meta != stamp:
            raise ValueError("Stale output")
    _, mini = inputs(old, "first", "integrate_paired_outlines")
    rows = []
    for name in sorted(mini if first else idx):
        if not name.startswith("case_"):
            continue
        i = int(name[5:8])
        prev = checked(old, idx, i)
        rec = checked(draw, ff, i)
        s = checked(audit, gg, i)["scores"]
        if (
            prev["input"] != [gg[name], ff[name]]
            or prev["verified"] != s[P]["verified"]
        ):
            raise ValueError("Wrong drawing")
        r = {
            "rank": i,
            "input": idx[name],
            "result": evaluate(prev, rec["drawings"]["program"]["variants"], s),
        }
        if (
            not first
            and (published or name in mini)
            and checked(dst, files, i) != {**r, "source": digest(dst / "protocol.json")}
        ):
            raise ValueError("Changed result")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (dst / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Stale table")
        print("Verified movement and raw alternatives")
        return
    dst.mkdir(exist_ok=True)
    record_json(dst / "protocol.json", stamp)
    saved = {}
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(dst / name, {**r, "source": digest(dst / "protocol.json")})
        saved[name] = digest(dst / name)
    finish(dst, "first" if first else "all", saved, t)
    for k in t:
        print(k, digest(dst / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "draw"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
