"""Verify fixed-map reference reassignments, retaining every original 8B development input."""

import argparse
from pathlib import Path

from audit_edge_capacity import STAGES, endpoints
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_generated_instructions import join
from paired_endpoint import DEVELOPMENT
from paired_endpoint import locked as sealed
from paired_fallback_capacity import AUDIT
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from replay_gather_bands import check, restore
from score_coupled_images import cohort
from score_stitch_program import checked as assess
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from seam_reach import bound, locked
from shared_endpoint_bound import model

from sewable.core.pattern import Stitch
from sewable.eval.metrics import match_edges, match_panels
from sewable.eval.sewability import intent_transfer, t2_from_report

SPEC = Path("docs/paired-stitch-reach.md")
DOM = "c1dd62f12673732d04679297918855c2cc10e92692cd64e3a6b2b20d9d79da79"
SOL = "72e24939abefaa93bf4d868bfe483c25ea258fd832711a2843a9f1c2f71456fc"
ARMS = ("geometry", "program")
FIELDS = (
    "old_block",
    "new_block",
    "both",
    "old_seams",
    "new_seams",
    "deleted",
    "added",
    "remove_only",
    "add_only",
    "mixed",
    "interval",
    "excluded",
    "unknown",
    "witness",
    "cut",
    "directed",
    "t2",
    "stable",
    "verified",
    "verified_remove",
    "verified_add",
    "verified_mixed",
)
DIAG = (
    "eligible",
    "joint_excluded",
    "unknown",
    "witness",
    "cut",
    "rematched",
    "directed",
    "clean",
    "same_requests",
)


def edits(old, new, blocked):
    if not blocked <= new or old == new:
        raise ValueError("Incorrect join comparison")
    a = len(old & blocked)
    b = len(blocked - old)
    return {
        "old_block": int(a > 0),
        "new_block": int(b > 0),
        "both": int(a > 0 and b > 0),
        "old_seams": a,
        "new_seams": b,
        "deleted": len(old - new),
        "added": len(new - old),
        "remove_only": int(new < old),
        "add_only": int(old < new),
        "mixed": int(bool(old - new) and bool(new - old)),
    }


def identity(ops):
    return sorted(
        (x[0], pair(*x[1:3]), tuple(x[1]) if x[0] != "seam_equal" else (), *x[3:])
        for x in ops
    )


def fixed(text, arm, truth, counts, stage, case):
    gt, graph = truth
    p = parse_output(text, arm)[0]
    old = {pair(s.a, s.b) for s in p.stitches}
    matching = match_panels(p, gt)
    inverse = {
        (b, j): (a, i)
        for a, b, _ in matching["pairs"]
        for i, j in match_edges(p.panels[a], gt.panels[b]).items()
    }
    p.stitches = [Stitch(inverse[s.a], inverse[s.b], s.flip) for s in gt.stitches]
    new = {pair(s.a, s.b) for s in p.stitches}
    actual = (
        "change_count"
        if len(old) != len(new)
        else "change_occupancy"
        if endpoints(old) != endpoints(new)
        else "change_partner"
    )
    initial, info = intent_transfer(p, gt, graph, matching=matching)
    ops = matched_ops(initial)
    if (
        len(new) != len(gt.stitches)
        or len(ops) != len(new)
        or info["n_declared"]
        or actual != stage
        or counts["matched"] != len(new & old)
        or counts["links"] != len(old)
        or counts["target"] != len(new)
    ):
        raise ValueError("Lifted stitch transfer changed")
    pins = locked(p)
    blocked = {pair(*x[1:3]) for x in ops if bound(p, x, pins) > 3.00001}
    result = dict.fromkeys(FIELDS, 0)
    result.update(edits(old, new, blocked), interval=int(not blocked))
    m = case["metrics"]
    if not (
        len(blocked) == counts["available_blocked"]
        and len(blocked & old) == counts["matched_blocked"]
        and m["eligible"] == counts["address_pass"] == int(not blocked)
    ):
        raise ValueError("Reach interval drift")
    if blocked:
        return result
    if identity(ops) != identity(case["operations"]) or m["same_links"]:
        raise ValueError("New assignments drifted")
    excluded = check(model(p, case["operations"]), case["proof"])
    if excluded != m["joint_excluded"] or m["witness"] + m["unknown"] + excluded != 1:
        raise ValueError("Wrong certificate")
    result.update(excluded=excluded, unknown=m["unknown"], witness=m["witness"])
    if not m["witness"]:
        return result
    q = restore(p, ops, case["solution"])
    report, _, seen = assess(q, initial)
    post, _ = audit(q, gt, graph, info["per_stitch"])
    t2 = int(seen == new and t2_from_report(report))
    stable = int(post["same_match"] == len(new))
    cut = int(report["summary"]["T1"]["status"] != "fail")
    directed = post["post_directed"]
    if (
        m["directed"] != directed
        or m["rematched"] != post["post_complete"]
        or m["clean"] != m["cut"] * directed
    ):
        raise ValueError("Different rematch")
    verified = cut * directed * t2 * stable
    result.update(
        t2=t2,
        stable=stable,
        cut=cut,
        directed=directed,
        verified=verified,
        verified_remove=verified * result["remove_only"],
        verified_add=verified * result["add_only"],
        verified_mixed=verified * result["mixed"],
    )
    return result


def summarize(rows):
    scores = []
    changes = []
    searches = []
    for tag, n in (("all", 500), ("unseen", 111)):
        part = [r for r in rows if tag == "all" or r["unseen"]]
        if len(part) != n:
            raise ValueError("Support drift")
        for arm in ARMS:
            seq = [v["arms"][arm] for v in part]
            totals = {s: sum(r["stage"] == s for r in seq) for s in STAGES}
            free = [r for r in seq if r["stage"] not in ("complete", "rejected")]
            reached = [r for r in free if r["fixed"] is not None]
            scores.append(
                dict(
                    support=tag,
                    arm=arm,
                    n=n,
                    **totals,
                    incomplete=len(free),
                    addressable=len(reached),
                )
            )
            for stage in ("all", *STAGES[5:8]):
                group = [r["fixed"] for r in reached if stage in ("all", r["stage"])]
                stats = {k: sum(v[k] for v in group) for k in FIELDS}
                if (
                    stats["old_block"]
                    + stats["new_block"]
                    - stats["both"]
                    + stats["interval"]
                    != len(group)
                    or stats["unknown"] + stats["excluded"] + stats["witness"]
                    != stats["interval"]
                    or stats["verified_remove"]
                    + stats["verified_add"]
                    + stats["verified_mixed"]
                    != stats["verified"]
                ):
                    raise ValueError("Incorrect partition")
                changes.append(
                    dict(support=tag, arm=arm, stage=stage, n=len(group), **stats)
                )
            for option in ("fixed", "cycle"):
                seq2 = [r["panels" if option == "fixed" else option] for r in free]
                counts = {
                    s: sum(x["status"] == s for x in seq2)
                    for s in ("capacity_fail", "excluded", "unknown", "assigned")
                }
                values = {k: sum(x[k] for x in seq2) for k in DIAG}
                if (
                    sum(counts.values()) != len(free)
                    or values["eligible"] != counts["assigned"]
                    or values["eligible"]
                    != values["joint_excluded"] + values["unknown"] + values["witness"]
                ):
                    raise ValueError("Search partition")
                counts["search_unknown"] = counts.pop("unknown")
                searches.append(
                    dict(
                        support=tag,
                        arm=arm,
                        search=option,
                        n=len(free),
                        **counts,
                        **values,
                    )
                )
    return {
        "reach8_inventory.csv": scores,
        "reach8_changes.csv": changes,
        "reach8_searches.csv": searches,
    }


def run(
    root,
    data,
    validation,
    refs,
    domains,
    witness,
    prefix_grade,
    continuation,
    first,
    published,
):
    private(root)
    out = root / "reach8"
    dm, df = inputs(domains, "all", "audit_contour_domains")
    wm, wf = inputs(witness, "all", "replay_contour_domains")
    pm, pf = inputs(prefix_grade, "all", "grade_exhausted_prefix")
    cm, cf = join(continuation)
    valid = sealed(validation / "graded.json", DEVELOPMENT)
    seals = [digest(x / "all/done.json") for x in (domains, witness)]
    if not (
        seals == [DOM, SOL]
        and digest(continuation / "all.json") == AUDIT
        and cm["scores"] == valid["scores"]
        and dm["large"]
        and dm["limit"] == 96
        and dm["paired"] == digest(data / "paired.json")
        and dm["grade"] == digest(prefix_grade / "protocol.json")
        and dm["draw"] == pm["draw"]
        and pm["refs"]
        == digest(refs)
        == read(validation / "grade/protocol.json")["reference"]
        and wm["source"] == digest(domains / "protocol.json")
        and dm["metrics"] == digest(Path("sewable/eval/metrics.py"))
        and wm["transfer"] == digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Different study")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "seals": [*seals, AUDIT, DEVELOPMENT, digest(prefix_grade / "all/done.json")],
        "helpers": {
            **dm["helpers"],
            **wm["helpers"],
            **cm["helpers"],
            **pm["helpers"],
            **signature(
                (
                    "replay_contour_domains",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                    "exchange_generated_instructions",
                    "rematch_coupled_images",
                    "check_plan_evidence",
                    "plan_conditional_links",
                )
            ),
        },
    }
    if not first:
        old, prev = inputs(out, "all" if published else "first", Path(__file__).stem)
        if old != meta:
            raise ValueError("Different analysis")
    records = cohort(data, refs)
    cases = read(validation / "inputs.json")["cases"]
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = checked(domains, df, i)
        w = checked(witness, wf, i)
        prior = checked(prefix_grade, pf, i)
        base = sealed(continuation / name, cf[name])
        ref = records[i - 1]
        if not (
            v["input"] == pf[name]
            and w["input"] == df[name]
            and base["rank"] == i
            and base["protocol"] == digest(continuation / "protocol.json")
            and cases[i - 1]["garment_id"] == ref["garment_id"]
            and cases[i - 1]["rank"] == i
        ):
            raise ValueError("Input mismatch")
        arms = {}
        for a in ARMS:
            stage = base["arms"][a]["stage"]
            counts = v["arms"][a]["counts"]
            src = prior[a]["scores"]["original"]
            if (
                stage not in STAGES
                or any(counts[k] != src[k] for k in ("valid", "matched", "complete"))
                or counts["valid"] != (stage != "rejected")
                or counts["complete"] != (stage == "complete")
                or counts["addressable"] != (stage in STAGES[5:])
                or counts["capacity"] != (stage in STAGES[3:])
            ):
                raise ValueError("Changed capacity")
            entry = {"stage": stage, "fixed": None}
            for opt in ("fixed", "cycle"):
                status = (
                    v["arms"][a]["tests"][opt]["status"]
                    if counts["capacity"]
                    else "capacity_fail"
                )
                m = w["arms"][a][opt]["metrics"]
                entry["panels" if opt == "fixed" else opt] = {
                    "status": status,
                    **{k: m[k] for k in DIAG},
                }
            if stage in STAGES[5:8]:
                j, k = divmod(i - 1, 8)
                batch = sealed(
                    validation / a / f"batch_{j * 8 + 1:04d}.json",
                    valid["batches"][a][j],
                )
                entry["fixed"] = fixed(
                    batch["texts"][k],
                    a,
                    reference(ref),
                    counts,
                    stage,
                    w["arms"][a]["geometry_map"],
                )
            arms[a] = entry
        r = {
            "rank": i,
            "input": [df[name], wf[name], cf[name], pf[name]],
            "arms": arms,
            "unseen": base["unseen"],
        }
        if (
            not first
            and (published or i <= 8)
            and checked(out, prev, i) != {**r, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Grade drift")
        rows.append(r)
        if i % 100 == 0:
            print("verified", i, flush=True)
    tables = {} if first else summarize(rows)
    if published:
        for name, t in tables.items():
            if (
                not render(t)
                == (out / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Different public table")
        print("Verified paired contour reach")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    files = {}
    stamp = digest(out / "protocol.json")
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {"source": stamp, **r})
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables)
    for name in tables:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "data",
        "validation",
        "refs",
        "domains",
        "witness",
        "prefix_grade",
        "continuation",
    ):
        parser.add_argument(k, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
