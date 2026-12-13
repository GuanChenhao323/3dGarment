"""Score the same fixed pools against unsigned development references."""

import argparse
from pathlib import Path

from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N
from measure_external_fronts import key
from measure_external_fronts import train as training_keys
from predict_contact_order import SOURCES
from predict_stitch_program import digest, read, record_json
from rank_contact_sets import NAMES, POOLS, candidates, input_record
from score_anonymous_beam import shape
from score_contact_continuations import score
from seam_fragments import signature


def tables(rows):
    result = []
    for arm in SOURCES:
        for group in ("all", "seen", "unseen") if arm == "internal" else ("all",):
            part = [
                r
                for r in rows
                if r["input"] == arm and (group == "all" or group == r["group"])
            ]
            if not part:
                continue
            for pool in POOLS:
                for m in NAMES:
                    pair = [(z[pool]["mean"], z[pool][m]) for z in part]
                    x = [b for a, b in pair]
                    result.append(
                        {
                            "support": group,
                            "input": arm,
                            "pool": pool,
                            "method": m,
                            "n": len(part),
                            "any_exact": sum(z[pool]["any_exact"] for z in part),
                            "valid": sum(v["valid"] for v in x),
                            "changed": sum(a["index"] != b["index"] for a, b in pair),
                            "exact": sum(v["exact"] for v in x),
                            "gain": sum(b["exact"] > a["exact"] for a, b in pair),
                            "loss": sum(b["exact"] < a["exact"] for a, b in pair),
                            "panels": sum(v["panels"] for v in x),
                            "pairs": sum(v["pairs"] for v in x),
                            "shared": sum(v["shared"] for v in x),
                            "f1_ppm": round(sum(v["f1_ppm"] for v in x) / len(part)),
                        }
                    )
    return result


def run(data, audit, full, rank, out, first):
    part = "first" if first else "all"
    a, b = [read(d / "protocol.json") for d in (audit, rank)]
    pa, pb = [read(d / "all/done.json") for d in (audit, full)]
    pc = read(rank / part / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["source"][1:3] != b["external"]
        or b["full"] != digest(full / "all/done.json")
        or b["data"] != digest(data / "protocol.json")
        or a["paired"] != b["paired"]
        or pa["source"] != digest(audit / "protocol.json")
        or pc["source"] != digest(rank / "protocol.json")
        or b["code"] != digest(Path(__file__).with_name("rank_contact_sets.py"))
        or a["helpers"] != signature(a["helpers"])
        or b["helpers"] != signature(b["helpers"])
    ):
        raise ValueError("Changed ranking")
    known = training_keys(data, b["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(audit / "all/done.json"),
            "rank": pc["source"],
            "helpers": signature(
                (
                    "contact_vocabulary",
                    "score_contact_continuations",
                    "rank_contact_sets",
                    "measure_external_fronts",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot missing")
    rows = []
    files = {}
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for i in range(1, (width if first else N * SAMPLE) + 1):
            name = f"{arm}_{i:03d}.json"
            t, p, q = [
                input_record(d, s, name, i, arm)
                for d, s in ((audit, pa), (full, pb), (rank, pc))
            ]
            if q["pool"] != pb["files"][name]:
                raise ValueError("Wrong predictions")
            g = shape([x[0] for x in t["steps"]])
            target = {k for k, w in contacts(g)}
            r = {
                "input": arm,
                "source": stamp,
                "rank": i,
                "target": pa["files"][name],
                "selection": pc["files"][name],
                "group": "seen" if key(g) in known else "unseen",
            }
            for k, seq in candidates(p).items():
                values = [score(g, target, z["actions"]) for z in seq]
                r[k] = {"any_exact": max((v["exact"] for v in values), default=0)}
                for m in NAMES:
                    j = q[k][m]
                    if (j is None) != (len(seq) == 0):
                        raise ValueError("Missing choice")
                    z = score(g, target, None) if j is None else values[j]
                    r[k][m] = {"index": j, **z}
            dest = out / name
            if not first and i <= width:
                if digest(dest) != pilot["files"][name] or read(dest) != r:
                    raise ValueError("Pilot changed")
            else:
                record_json(dest, r)
            rows.append(r)
            files[name] = digest(dest)
        print(arm, len(rows), flush=True)
    if len(files) != len(pc["files"]):
        raise ValueError("Dropped designs")
    finish(out, part, files, {"scores.csv": tables(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "audit", "full", "rank", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
