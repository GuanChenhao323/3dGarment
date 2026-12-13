"""Score fixed-pool contact-order replays on internal development designs."""

import argparse
from pathlib import Path

from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from measure_external_fronts import key
from predict_stitch_program import digest, read, record_json
from rank_contact_sets import POOLS, candidates, input_record
from rank_order_replays import METHODS, choose
from score_anonymous_beam import shape
from score_contact_continuations import score
from seam_fragments import signature


def tables(rows):
    out = []
    for tag in ("all", "seen", "unseen"):
        group = [r for r in rows if tag == "all" or r["group"] == tag]
        if not group:
            continue
        for pool in POOLS:
            seq = [r[pool] for r in group]
            for m in METHODS:
                pairs = [(s["mean"], s[m]) for s in seq]
                out.append(
                    {
                        "support": tag,
                        "input": "internal",
                        "pool": pool,
                        "method": m,
                        "n": len(seq),
                        "any_exact": sum(v["any_exact"] for v in seq),
                        "valid": sum(b["valid"] for a, b in pairs),
                        "changed": sum(a["index"] != b["index"] for a, b in pairs),
                        "exact": sum(b["exact"] for a, b in pairs),
                        "gain": sum(b["exact"] > a["exact"] for a, b in pairs),
                        "loss": sum(b["exact"] < a["exact"] for a, b in pairs),
                        "panels": sum(b["panels"] for a, b in pairs),
                        "pairs": sum(b["pairs"] for a, b in pairs),
                        "shared": sum(b["shared"] for a, b in pairs),
                        "f1_ppm": round(sum(b["f1_ppm"] for a, b in pairs) / len(seq)),
                    }
                )
    return out


def grade(t, p, rank, old):
    g = shape([x[0] for x in t["steps"]])
    target = {k for k, _ in contacts(g)}
    result = {}
    for name, seq in candidates(p).items():
        a = rank["pools"][name]
        if choose(a["scores"]) != a["pick"] or len(seq) != len(a["scores"]):
            raise ValueError("Selection changed")
        result[name] = {
            "any_exact": int(any(key(g) == key(shape(v["actions"])) for v in seq))
        }
        for m, j in a["pick"].items():
            if (j is None) != (len(seq) == 0):
                raise ValueError("Dropped candidate")
            v = score(g, target, None if j is None else seq[j]["actions"])
            result[name][m] = {"index": j, **v}
        for k in ("mean", "any_exact"):
            if result[name][k] != old[name][k]:
                raise ValueError("Different original comparison")
    return result


def run(audit, full, prior, rank, out, first):
    roots = (audit, full, prior, rank)
    src = [read(d / "all/done.json") for d in roots]
    for d, s in zip(roots, src, strict=True):
        meta = read(d / "protocol.json")
        if s["source"] != digest(d / "protocol.json") or meta["helpers"] != signature(
            meta["helpers"]
        ):
            raise ValueError("Source changed")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["full"] != digest(full / "all/done.json")
        or meta["code"] != digest(Path(__file__).with_name("rank_order_replays.py"))
    ):
        raise ValueError("Wrong experiment")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [digest(d / "all/done.json") for d in roots],
            "helpers": signature(
                (
                    "rank_order_replays",
                    "contact_vocabulary",
                    "measure_external_fronts",
                    "score_contact_continuations",
                    "rank_contact_sets",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    files = {}
    rows = []
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        f = f"internal_{i:03d}.json"
        t, p, old = [
            input_record(d, s, f, i, "internal")
            for d, s in zip(roots[:3], src[:3], strict=True)
        ]
        r = checked(rank, src[-1]["files"], i)
        if r["input"] != src[1]["files"][f] or old["target"] != src[0]["files"][f]:
            raise ValueError("Unpaired inputs")
        item = {
            "source": stamp,
            "rank": i,
            "group": old["group"],
            "input": src[-1]["files"][name],
            "target": old["target"],
            **grade(t, p, r, old),
        }
        if not first and i <= 8:
            if item != checked(out, pilot["files"], i):
                raise ValueError("Pilot changed")
        else:
            record_json(out / name, item)
        files[name] = digest(out / name)
        rows.append(item)
    finish(out, "first" if first else "all", files, {"scores.csv": tables(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "full", "prior", "rank", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
