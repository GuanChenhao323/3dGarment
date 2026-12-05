"""Transfer an executable sleeve edit through a verified change of cubic subdivision."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_published_sleeve_substitutions import NAMES, sleeve_geometry
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def split(c, t):
    a = (1 - t) * c[:-1] + t * c[1:]
    b = (1 - t) * a[:-1] + t * a[1:]
    mid = (1 - t) * b[0] + t * b[1]
    return (np.stack((c[0], a[0], b[0], mid)), np.stack((mid, b[1], a[2], c[3])))


def parent(curves):
    if len(curves) == 1:
        return curves[0].copy(), None, 0.0
    if len(curves) != 2:
        raise ValueError("unsupported cap chain")
    a, b = curves
    u, v = np.linalg.norm(a[-1] - a[-2]), np.linalg.norm(b[1] - b[0])
    if min(u, v) < 1e-9:
        raise ValueError("degenerate junction tangent")
    t = u / (u + v)
    c = np.stack(
        (a[0], a[0] + (a[1] - a[0]) / t, b[-1] + (b[-2] - b[-1]) / (1 - t), b[-1])
    )
    error = max(
        np.linalg.norm(x - y, axis=1).max()
        for x, y in zip(split(c, t), curves, strict=True)
    )
    return c, t, float(error)


def chains(p, name):
    panel = p.panels[name]
    arms = {
        u[1]
        for stitch in p.stitches
        for u, v in ((stitch.a, stitch.b), (stitch.b, stitch.a))
        if u[0] == name and v[0].endswith(("ftorso", "btorso"))
    }
    n = len(panel.edges)
    starts = [i for i in arms if (i - 1) % n not in arms]
    if len(starts) != 1 or len(arms) not in (1, 2):
        raise ValueError("unsupported cap chain")
    seq = [(starts[0] + i) % n for i in range(n)]
    cap, rest = seq[: len(arms)], seq[len(arms) :]
    if set(cap) != arms or any(panel.edges[i].kind != "cubic" for i in cap):
        raise ValueError("unsupported cap chain")
    c, t, err = parent([np.asarray(panel.edges[i].pts) for i in cap])
    return panel, cap, rest, c, t, err


def cubic_values(c, t):
    u = 1 - t
    return np.column_stack((u**3, 3 * u**2 * t, 3 * u * t**2, t**3)) @ c


def sample_chain(row, t):
    panel, cap = row[:2]
    values = [cubic_values(np.asarray(panel.edges[i].pts), t) for i in cap]
    return np.concatenate([values[0], *(p[1:] for p in values[1:])])


def arc_transfer(a, b, c, coordinate="arc"):
    if len(b[1]) != len(c[1]):
        raise ValueError("donor segmentation changed")
    t = np.linspace(0.0, 1.0, 257)
    source, before, after = (sample_chain(row, t) for row in (a, b, c))

    def stations(points):
        distances = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        ]
        if np.any(np.diff(distances) <= 0):
            raise ValueError("degenerate arc sample")
        return distances / distances[-1]

    if coordinate == "ordinal":
        s, d = (np.linspace(0, 1, len(points)) for points in (source, before))
    elif coordinate == "arc":
        s, d = stations(source), stations(before)
    else:
        raise ValueError("unknown transfer coordinate")
    displacement = after - before
    desired = source + np.column_stack(
        [np.interp(s, d, displacement[:, i]) for i in range(2)]
    )
    segments = []
    worst = 0.0
    basis = np.column_stack((3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t)))
    for i in range(len(a[1])):
        points = desired[256 * i : 256 * (i + 1) + 1]
        ends = (1 - t[:, None]) ** 3 * points[0] + t[:, None] ** 3 * points[-1]
        controls = np.linalg.lstsq(basis, points - ends, rcond=None)[0]
        curve = np.vstack((points[0], controls, points[-1]))
        worst = max(
            worst, float(np.linalg.norm(cubic_values(curve, t) - points, axis=1).max())
        )
        segments.append(curve)
    return segments, worst


def morph(src, before, after, mode="parent", *, side=None):
    parsed = [load_garmentcode(z) for z in (src, before, after)]
    maxerr = 0.0
    if side not in (None, "left", "right"):
        raise ValueError("Unknown sleeve side")
    names = [n for n in sorted(NAMES) if side is None or n.startswith(side + "_")]
    for name in names:
        try:
            a, b, c = [chains(p, name) for p in parsed]
        except ValueError as ex:
            return None, str(ex), None
        if mode == "parent":
            maxerr = max(maxerr, a[5], b[5], c[5])
        if mode == "parent" and maxerr > 0.01:
            return None, "subdivision residual", maxerr
        panel, cap, rest, original, knot, _ = a
        shapes = [[row[0].edges[i].kind for i in row[2]] for row in (a, b, c)]
        if shapes[0] != shapes[1] or shapes[1] != shapes[2] or "arc" in shapes[0]:
            return None, "other edge mismatch", maxerr
        if mode == "parent":
            updated = original + (c[3] - b[3])
            segments = list(split(updated, knot)) if knot is not None else [updated]
        else:
            try:
                segments, residual = arc_transfer(a, b, c, mode)
            except ValueError as ex:
                return None, str(ex), None
            maxerr = max(maxerr, residual)
        for i, j, k in zip(rest, b[2], c[2], strict=True):
            segments.append(
                np.asarray(panel.edges[i].pts)
                + (np.asarray(c[0].edges[k].pts) - np.asarray(b[0].edges[j].pts))
            )
        vertices = {}
        for i, points in zip(cap + rest, segments, strict=True):
            e = panel.edges[i]
            for v, pt in zip(panel.endpoints[i], (points[0], points[-1]), strict=True):
                if v in vertices and np.linalg.norm(vertices[v] - pt) > 1e-6:
                    return None, "discontinuous boundary", maxerr
                vertices[v] = pt
            for j in range(1, len(points) - 1):
                e.pts[j] = points[j].copy()
        for v, pt in vertices.items():
            panel.vertices[v] = pt
        panel.sync_edges()
    return sleeve_geometry(src, native_edges(src, parsed[0])[0], names), "ok", maxerr


def assess(a, rank, item, root):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    first = render(gid, folder)
    dst = root / "alternate.json"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("test_versioned_native_programs.py")),
            "render",
            gid,
            str(folder),
            str(dst),
        ],
        env=dict(
            os.environ,
            PYTHONPATH=str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        ),
        check=True,
    )
    second = read(dst)
    if (first["scipy"], second["scipy"]) != ("1.15.3", "1.14.1"):
        raise ValueError("Changed environment")
    release = read(folder / (folder.name + "_specification.json"))
    rows = []
    historical = []
    for donor, other in ((first, second), (second, first)):
        before, after = donor["exact_repair"], donor["exact_edit"]
        for name, source, target in (
            ("own", before, after),
            ("other", other["exact_repair"], other["exact_edit"]),
            ("release", release, None),
        ):
            moved, status, err = morph(source, before, after)
            warped, arc_status, arc_error = morph(source, before, after, "arc")
            if name == "release":
                historical.append(warped)
            for method, doc in (
                ("keep", source),
                ("index", relative(source, before, after)),
                ("parent", moved),
                ("arc", warped),
            ):
                grade = metric(doc, target)
                rows.append(
                    {
                        "rank": rank,
                        "donor": donor["scipy"],
                        "source": name,
                        "method": method,
                        "output": int(doc is not None),
                        "status": status
                        if method == "parent"
                        else arc_status
                        if method == "arc"
                        else grade["status"],
                        "reference": int(target is not None),
                        "pass": grade["full"],
                        "sleeve_mm": grade["sleeve_mm"],
                        "other_mm": grade["other_mm"],
                        "cap_mm": grade["cap_mm"],
                        "parent_residual_mm": err if method == "parent" else None,
                        "arc_fit_sample_mm": arc_error if method == "arc" else None,
                    }
                )
    ref = relative(release, second["exact_repair"], second["exact_edit"])
    agree = metric(historical[0], historical[1])
    proxy = metric(historical[0], ref)
    audit = {
        "rank": rank,
        "current_output": int(historical[0] is not None),
        "older_output": int(historical[1] is not None),
        "both_keep_other_panels": int(
            all(
                doc is not None
                and all(
                    doc["pattern"]["panels"][n] == v
                    for n, v in release["pattern"]["panels"].items()
                    if n not in NAMES
                )
                for doc in historical
            )
        ),
        "both_keep_stitches": int(
            all(
                doc is not None
                and doc["pattern"]["stitches"] == release["pattern"]["stitches"]
                for doc in historical
            )
        ),
        "current_change_mm": metric(historical[0], release)["sleeve_mm"],
        "donor_agreement_mm": agree["sleeve_mm"],
        "donor_agreement_pass": agree["full"],
        "older_index_proxy": int(ref is not None),
        "proxy_mm": proxy["sleeve_mm"],
        "proxy_pass": proxy["full"],
    }
    return rows, audit


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "method": "reconstruct single cubic from split using tangent ratio; verify controls within 0.01 mm; transfer donor displacement, retain source split parameter, source stitch list and other panels",
            "arc_field": "normalized source and donor pre-edit arclength; donor displacement at corresponding before/after parameter; 257 evaluations per original cubic and endpoint-constrained least squares; retain original stitches",
            "compare": "frozen six; exact source/edited targets in two executable editions; historical release output-only",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"r{rank:03}.csv"
        report = a.out / f"a{rank:03}.csv"
        if not dest.exists() or not report.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                trials, audit = assess(a, rank, item, Path(tmp))
                atomic_table(report, [audit])
                atomic_table(dest, trials)
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)
    atomic_table(
        a.out / "release.csv",
        [
            x
            for i in range(1, len(read(plan)["roster"]) + 1)
            for x in table(a.out / f"a{i:03}.csv")
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "overlay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
