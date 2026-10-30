"""Command line: sewable check | repair | export | spike | selftest"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..core.pattern import Pattern, load_garmentcode, FormatError, UnitError
from .sewcheck import check_pattern, CheckConfig, seam_table
from .repair import project, RepairConfig
from .allowance import CompileProfile
from .dxf import write_dxf, roundtrip_check
from .intent import annotate_intent_from_design


def load_any(path: str, annotate_gt_intent: bool = False, design_path: Optional[str] = None) -> Pattern:
    d = json.loads(Path(path).read_text())
    if d.get("format") == "gslm-lite":
        return Pattern.from_json(d)
    p = load_garmentcode(d, name=Path(path).stem.replace("_specification", ""))
    if annotate_gt_intent:
        design = None
        if design_path:
            dp = Path(design_path)
            if dp.suffix in (".yaml", ".yml"):
                try:
                    import yaml  # type: ignore
                    design = yaml.safe_load(dp.read_text())
                except Exception:
                    design = None
            else:
                design = json.loads(dp.read_text())
        else:
            # GarmentCodeData layout: <sample>/design_params.yaml next to <sample>_specification.json
            cand = Path(path).parent / "design_params.yaml"
            if cand.exists():
                try:
                    import yaml  # type: ignore
                    design = yaml.safe_load(cand.read_text())
                except Exception:
                    design = None
        annotate_intent_from_design(p, design)
    return p


def cmd_check(args) -> int:
    cfg = CheckConfig()
    rc = 0
    for f in args.files:
        try:
            p = load_any(f, args.gt_intent)
        except (FormatError, UnitError, KeyError, json.JSONDecodeError) as ex:
            print(f"[{f}] LOAD ERROR: {ex}")
            rc = 2
            continue
        rep = check_pattern(p, cfg)
        if args.json:
            print(json.dumps(rep.to_json(), indent=1, default=str))
        else:
            print(rep)
        rc = rc or (0 if rep.spr() else 1)
    return rc


def cmd_repair(args) -> int:
    p = load_any(args.file, args.gt_intent)
    before = check_pattern(p)
    t0 = time.perf_counter()
    res = project(p, RepairConfig(max_point_disp_mm=args.cap))
    dt = time.perf_counter() - t0
    after = check_pattern(res.pattern)
    print(f"before: SPR={before.spr()} fails={len(before.failures())}  after: SPR={after.spr()} fails={len(after.failures())}")
    print(json.dumps(res.summary(), indent=1), f"\nprojection time: {dt*1000:.1f} ms")
    if args.out:
        res.pattern.save(args.out)
        print("saved", args.out)
    return 0


def cmd_export(args) -> int:
    p = load_any(args.file, args.gt_intent)
    prof = CompileProfile()
    out = args.out or (Path(args.file).stem + ".dxf")
    rt = roundtrip_check(p, out, prof)
    print(json.dumps(rt, indent=1, default=str))
    return 0 if rt["ok"] else 1


def _find_specs(root: Path) -> List[Path]:
    files = sorted(root.rglob("*_specification.json"))
    if not files:
        files = sorted(root.rglob("*.json"))
    return files


def cmd_spike(args) -> int:
    """Seam-length mismatch census over a directory of GarmentCode specs (GT or generated)."""
    root = Path(args.dir)
    files = _find_specs(root)
    if args.limit:
        files = files[: args.limit]
    rows, summaries, errors = [], [], 0
    cfg = CheckConfig()
    for f in files:
        try:
            p = load_any(str(f), annotate_gt_intent=args.gt_intent)
        except Exception as ex:  # noqa: BLE001 - census must not stop
            errors += 1
            continue
        rows += seam_table(p)
        rep = check_pattern(p, cfg)
        s = rep.summary()
        s["file"] = str(f)
        summaries.append(s)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "seams.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["pattern"])
        wr.writeheader()
        wr.writerows(rows)
    with (out / "patterns.jsonl").open("w") as fh:
        for s in summaries:
            fh.write(json.dumps(s, default=str) + "\n")
    # ---- headline numbers
    n_pat = len(summaries)
    seams = [r for r in rows if not r["dart"]]
    plain = [r for r in seams if r["type"] in ("plain", "unknown")]
    def frac(xs, pred):
        return (sum(1 for x in xs if pred(x)) / len(xs)) if xs else float("nan")
    headline = {
        "n_files": len(files), "n_loaded": n_pat, "n_load_errors": errors,
        "n_seams": len(seams), "n_plain_or_unknown": len(plain),
        "plain_gt_1mm": frac(plain, lambda r: r["dL_mm"] > 1.0),
        "plain_gt_3mm": frac(plain, lambda r: r["dL_mm"] > 3.0),
        "plain_gt_5mm": frac(plain, lambda r: r["dL_mm"] > 5.0),
        "patterns_with_any_plain_gt_3mm": frac(summaries, lambda s: "seam_length" in s["T2"]["fail_checks"]),
        "spr": frac(summaries, lambda s: s["spr"]),
        "T1_pass": frac(summaries, lambda s: s["T1"]["pass"]),
        "T2_pass": frac(summaries, lambda s: s["T2"]["pass"]),
        "median_dL_mm": float(np.median([r["dL_mm"] for r in plain])) if plain else float("nan"),
        "p90_dL_mm": float(np.percentile([r["dL_mm"] for r in plain], 90)) if plain else float("nan"),
    }
    (out / "headline.json").write_text(json.dumps(headline, indent=1))
    print(json.dumps(headline, indent=1))
    if args.plot and plain:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            d = np.clip([r["dL_mm"] for r in plain], 0, 30)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.hist(d, bins=60, color="#4a6fa5")
            for x, c in ((1, "#2a9d8f"), (3, "#e76f51")):
                ax.axvline(x, color=c, ls="--", lw=1)
            ax.set_xlabel("|L_a - L_b| of plain/unknown seams (mm, clipped at 30)")
            ax.set_ylabel("seams")
            ax.set_title(f"{root.name}: {len(plain)} seams, {headline['plain_gt_3mm']*100:.1f}% > 3 mm")
            fig.tight_layout()
            fig.savefig(out / "seam_mismatch_hist.png", dpi=150)
            print("plot:", out / "seam_mismatch_hist.png")
        except Exception as ex:  # pragma: no cover
            print("plot skipped:", ex)
    return 0


def cmd_selftest(args) -> int:
    from tests.test_all import run_all  # type: ignore
    return run_all()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="sewable")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check", help="run SewCheck T0-T2 on pattern files")
    a.add_argument("files", nargs="+")
    a.add_argument("--json", action="store_true")
    a.add_argument("--gt-intent", action="store_true", help="annotate GT intent from GarmentCode design params")
    a.set_defaults(fn=cmd_check)
    r = sub.add_parser("repair", help="project a pattern onto the sewable set (Π)")
    r.add_argument("file")
    r.add_argument("-o", "--out")
    r.add_argument("--cap", type=float, default=5.0)
    r.add_argument("--gt-intent", action="store_true")
    r.set_defaults(fn=cmd_repair)
    e = sub.add_parser("export", help="compile + write ASTM D6673 DXF + round-trip check")
    e.add_argument("file")
    e.add_argument("-o", "--out")
    e.add_argument("--gt-intent", action="store_true")
    e.set_defaults(fn=cmd_export)
    s = sub.add_parser("spike", help="seam-length census over a directory of GarmentCode specs")
    s.add_argument("dir")
    s.add_argument("-o", "--out", default="spike_out")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--gt-intent", action="store_true")
    s.add_argument("--plot", action="store_true")
    s.set_defaults(fn=cmd_spike)
    t = sub.add_parser("selftest")
    t.set_defaults(fn=cmd_selftest)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
