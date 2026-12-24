"""Independent seam and sign checks with a declared per-design motion radius."""

import math

import grade_neutral_joint as neutral
from run_free_boundary import KEYS

from experiments.structure import grade_chord_frame as grader

match = grader.model.match


def check_motion(p, q, radius):
    if not math.isfinite(radius) or radius < 10:
        raise ValueError("Invalid evaluation radius")
    shift = neutral.displacement(p, q)
    if not math.isfinite(shift) or shift > radius + 1e-5:
        raise ValueError("Exceeded frozen radius")
    return shift


def geometry(p, q, trace, base, ctx, exact, radius):
    """Apply the original verification to an enlarged late step."""
    shift = check_motion(p, q, radius)
    issues = neutral.failures(q)
    if issues - neutral.failures(p):
        raise ValueError("Introduced cutting failure")
    before = set(trace["before"])
    over = neutral.compare(q, trace["oracle"])
    directed = int(base["complete"] and not over)
    z = dict.fromkeys(KEYS, 0)
    z.update(
        valid=1,
        complete=base["complete"],
        matched=len(trace["oracle"]),
        over=len(over),
        fixed=len(before - over),
        harmed=len(over - before),
        directed=directed,
        t1_fail=int(bool(issues)),
        cut_directed=int(directed and not issues),
    )
    post, proof = neutral.grade(q, ctx, trace, z)
    z.update(post, exact_verified=exact * post["verified"], peak_um=round(1000 * shift))
    neutral.check(z, base, exact)
    return z, {"rematch": proof, "over": sorted(over)}


def attach(p, q, obj, decl, gt, trace, z, initial):
    """Score the attached program at the independent initial correspondence."""
    truth = grader.expected(*gt)
    links = trace["correspondence"]
    extra = grader.joint(truth, obj, links, z, q, decl)
    signed = 0
    if z["verified"]:
        a = initial()
        b = match.assignments(q, gt[0])["original"]
        if not a["complete"] or not b["complete"]:
            raise ValueError("Missing verified assignment")
        g = match.grade(p, q, obj, decl, *gt, a, b)
        if g["verified"] != z["verified"] or g["joint"] != extra["joint"]:
            raise ValueError("Inconsistent independent grade")
        signed = g["signed_verified"]
    merged = {
        **z,
        **extra,
        "signed_verified": signed,
        "signed_joint": signed * extra["joint"],
        "nonmodal_hits": grader.prior.nonmodal(obj, decl, truth, links),
    }
    return {f: merged[f] for f in grader.FIELDS}


def failed(sol):
    reason = sol["status"]
    if reason not in ("solver_failed", "relation_rejected"):
        raise ValueError("Unexpected projection failure")
    return {**dict.fromkeys(grader.FIELDS, 0), reason: 1}
