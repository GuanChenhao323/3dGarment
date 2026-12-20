"""Count uninterrupted sewing contacts on frozen drawings with no new matches supplied."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS, SOURCES

PLAN = Path("docs/continuous-contacts.md")
LEVELS = ("raw", "structural", "directed", "numerical")
FILES = (SOURCES[1], SOURCES[2])


def role(mark):
    return (mark[0], False if mark[0] == "seam_equal" else mark[1], mark[2])


def collapse(data, level):
    if level == "raw":
        return data
    sizes, links = data
    width = {"structural": 0, "directed": 2, "numerical": 3}[level]

    def follows(u):
        if u not in links:
            return False
        v, f, t = links[u]
        p, i = u
        q, j = v
        if p == q:
            return False
        nxt = (p, (i + 1) % sizes[p])
        if nxt not in links:
            return False
        b, g, w = links[nxt]
        return (
            g == f
            and b == (q, (j + (-1 if f else 1)) % sizes[q])
            and role(t)[:width] == role(w)[:width]
        )

    index = {}
    lengths = {}
    for p, n in sizes.items():
        starts = [i for i in range(n) if not follows((p, (i - 1) % n))] or [0]
        lengths[p] = len(starts)
        start = starts[0]
        j = -1
        for k in range(n):
            i = (start + k) % n
            if i in starts:
                j += 1
            index[p, i] = (p, j)
    reduced = {}
    sides = Counter()
    for u, (v, f, t) in links.items():
        a, b = index[u], index[v]
        sides[a] += 1
        # No numeric scoring after coalescence. Replace all amounts by neutral
        # constants so the existing cycle matcher reports only role and donor.
        mark = (
            ("seam_equal", False, None, None)
            if not width
            else (t[0], role(t)[1], 1.0, 1.0)
        )
        rec = (b, f, mark)
        if a == b or reduced.setdefault(a, rec) != rec:
            raise ValueError("Nonuniform chain")
    for a, (b, f, _) in reduced.items():
        if reduced[b][:2] != (a, f) or sides[b] != sides[a]:
            raise ValueError("Unpaired subdivision")
    return lengths, reduced


def dimensions(x):
    sizes, links = x
    joins = sum(u[0] == v[0] for u, (v, _, _) in links.items())
    pairs = {
        tuple(sorted((u[0], v[0]))) for u, (v, _, _) in links.items() if u[0] != v[0]
    }
    return len(sizes), len(links) // 2, joins // 2, len(pairs)


def variant(x):
    v = {}
    for level in LEVELS:
        z = collapse(x, level)
        v[level] = (dimensions(z), rings(z, True), rings(z, False))
    n = [v[k][0][1] for k in LEVELS]
    if not n[1] <= n[2] <= n[3] <= n[0]:
        raise ValueError("Unexpected subdivision")
    return v


def compare(src, dst):
    z = {}
    for level in LEVELS:
        (p, a, s, e), r, t = src[level]
        (q, b, h, w), u, v = dst[level]
        sewn = match(r, u) if p == q and a == b else 0
        strict = match(t, v) if sewn else 0
        if strict > sewn:
            raise ValueError("Inconsistent order")
        z[level] = {
            "pred": a,
            "target": b,
            "same_count": int(a == b),
            "same_panels": int(p == q),
            "same_self": int(s == h),
            "same_pairs": int(e == w),
            "same_summary": int((p, s, e) == (q, h, w)),
            "ordered": int(sewn > 0),
            "strict": int(strict > 0),
        }
        if level != "structural":
            z[level].update(
                kind=int(sewn >= 2), donor=int(sewn >= 3), strict_donor=int(strict >= 3)
            )
    return z


def summary(rows, first):
    if first:
        return {}
    counts = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Population")
        for seed in ALL:
            cases = [r["runs"][seed] for r in group]
            for tag, z in (
                ("all", cases),
                ("miss", [r for r in cases if not r["raw"]["same_count"]]),
                (
                    "order_gain",
                    [
                        r
                        for r in cases
                        if not r["raw"]["same_count"] and r["structural"]["ordered"]
                    ],
                ),
            ):
                for k in LEVELS:
                    c = Counter()
                    for r in z:
                        c.update(r[k])
                    counts.append(
                        {
                            "subset": sub,
                            "seed": seed,
                            "selection": tag,
                            "level": k,
                            "n": len(z),
                            **{
                                m: (
                                    ""
                                    if k == "structural"
                                    and m in ("kind", "donor", "strict_donor")
                                    else c[m]
                                )
                                for m in (
                                    "pred",
                                    "target",
                                    "same_count",
                                    "same_panels",
                                    "same_self",
                                    "same_pairs",
                                    "same_summary",
                                    "ordered",
                                    "strict",
                                    "kind",
                                    "donor",
                                    "strict_donor",
                                )
                            },
                        }
                    )
    return {"contactruns_counts.csv": counts}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "continuous_contacts"
    files = []
    for k, script, h in FILES:
        m, idx = inputs(root / k, "all", script)
        if (
            digest(root / k / "all/done.json") != h
            or "refs" in m
            and m["refs"] != digest(refs)
            or "paired" in m
            and m["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Source")
        files.append(idx)
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_typed_links",
                "draw_port_stream",
                "compare_vertex_transfer",
                "marginal_draw",
                "trace_command_transfer",
                "audit_ordered_instructions",
                "stitch_topology",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "repeat_typed_grade",
            )
        ),
        "input": [h for _, _, h in FILES],
        "plan": digest(PLAN),
        "refs": digest(refs),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        old, d = [
            checked(root / k, idx, i)
            for (k, _, _), idx in zip(FILES, files, strict=True)
        ]
        ref = truth[i - 1]
        target = variant(
            annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            )
        )
        runs = {}
        for s in ALL:
            e = d["entries"][d["runs"][s]["original"]]
            obj = d["drawings"][e["draft"]]["geometry"]
            src = variant(annotated(structure(obj), ops=e["rules"]))
            z = compare(src, target)
            prior = old["runs"][s]["typed_base"]
            for a, b in (
                ("ordered", "oriented"),
                ("strict", "exact"),
                ("kind", "kind"),
                ("donor", "donor"),
                ("strict_donor", "exact_donor"),
            ):
                if z["raw"][a] != prior[b]:
                    raise ValueError("Changed baseline")
            runs[s] = z
        rows.append(
            {
                "rank": i,
                "input": [idx[f"case_{i:03d}.json"] for idx in files],
                **{k: old[k] for k in LABELS},
                "runs": runs,
            }
        )
    tables = summary(rows, first)
    if not published:
        seal(out, stamp, rows, first, tables)
    part = "first" if first else "all"
    m, idx = inputs(out, part, Path(__file__).stem)
    if m != stamp:
        raise ValueError("Changed audit")
    for r in rows:
        if checked(out, idx, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Replay")
    for name, data in tables.items():
        f = out / part / name
        if (
            f.read_bytes() != render(data)
            or published
            and (Path("reports") / name).read_bytes() != render(data)
        ):
            raise ValueError("Count drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
