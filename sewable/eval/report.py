"""Reporting helpers: Pareto front and plot (fidelity × sewability × coverage), stratified tables, CSV/markdown.

matplotlib is imported lazily with the Agg backend; pandas is optional (plain python fallback)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["pareto_front", "pareto_plot", "panel_count_bin", "stratified_table", "markdown_table", "write_markdown",
           "write_csv", "write_json"]

PANEL_BINS = ((2, 4, "2-4"), (5, 8, "5-8"), (9, 14, "9-14"), (15, 10 ** 9, ">=15"))


def pareto_front(points: Sequence[Sequence[float]], maximize: Sequence[bool] = (True, True, True)) -> List[int]:
    """Indices of non-dominated points (NaN coordinates make a point dominated by any finite one)."""
    P = np.asarray(points, float)
    if P.size == 0:
        return []
    sign = np.where(np.asarray(maximize[:P.shape[1]]), 1.0, -1.0)
    Q = np.where(np.isfinite(P), P * sign, -np.inf)
    keep = []
    for i in range(len(Q)):
        dom = np.all(Q >= Q[i], axis=1) & np.any(Q > Q[i], axis=1)
        if not dom.any():
            keep.append(i)
    return keep


def pareto_plot(rows: Sequence[Mapping[str, Any]], path: Union[str, Path], x: str = "fidelity", y: str = "sewability",
                z: str = "coverage", label: str = "arm", maximize: Sequence[bool] = (True, True, True),
                title: str = "Fidelity × sewability × coverage") -> Path:
    """Scatter of arms (x, y), marker area ∝ z (coverage), Pareto-optimal arms (in all three axes) highlighted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [[float(r.get(x, np.nan)), float(r.get(y, np.nan)), float(r.get(z, np.nan))] for r in rows]
    front = set(pareto_front(pts, maximize))
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=150)
    for i, (r, p) in enumerate(zip(rows, pts)):
        cov = p[2] if np.isfinite(p[2]) else 0.0
        ax.scatter(p[0], p[1], s=40 + 400 * cov, alpha=0.75, edgecolor="k" if i in front else "none",
                   linewidth=1.5 if i in front else 0, zorder=3)
        ax.annotate(f"{r.get(label, i)}" + (f"\n{z}={p[2]:.2f}" if np.isfinite(p[2]) else ""), (p[0], p[1]),
                    textcoords="offset points", xytext=(6, 6), fontsize=7)
    fr = sorted([pts[i] for i in front if np.isfinite(pts[i][0]) and np.isfinite(pts[i][1])], key=lambda q: q[0])
    if len(fr) > 1:
        ax.plot([q[0] for q in fr], [q[1] for q in fr], "k--", lw=0.8, zorder=2)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title + "\n(outlined: Pareto-optimal; marker area ∝ " + z + ")", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def panel_count_bin(n: int) -> str:
    for lo, hi, name in PANEL_BINS:
        if lo <= n <= hi:
            return name
    return "<2"


def stratified_table(rows: Sequence[Mapping[str, Any]], by: Union[str, Sequence[str]], metrics: Sequence[str],
                     agg: Callable[[Sequence[float]], float] = None) -> List[Dict[str, Any]]:
    """Mean (or ``agg``) of each metric per stratum (``by`` one or several keys); booleans become rates; adds n."""
    by = [by] if isinstance(by, str) else list(by)
    agg = agg or (lambda v: float(np.mean(v)) if len(v) else float("nan"))
    groups: Dict[Tuple, List[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        g = groups[key]
        row: Dict[str, Any] = dict(zip(by, key))
        row["n"] = len(g)
        for m in metrics:
            vals = [float(r[m]) for r in g if m in r and r[m] is not None and not (isinstance(r[m], float) and math.isnan(r[m]))]
            row[m] = agg(vals)
        out.append(row)
    return out


def _fmt(v: Any, floatfmt: str) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return "–" if math.isnan(v) else format(float(v), floatfmt)
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (float, np.floating)) for x in v):
        return "[" + ", ".join(format(float(x), floatfmt) for x in v) + "]"
    return str(v).replace("|", "\\|")


def markdown_table(rows: Sequence[Mapping[str, Any]], columns: Optional[Sequence[str]] = None, floatfmt: str = ".3f") -> str:
    if not rows:
        return "_(no rows)_\n"
    cols = list(columns) if columns else list(dict.fromkeys(k for r in rows for k in r))
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c, ""), floatfmt) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_markdown(path: Union[str, Path], title: str, sections: Sequence[Tuple[str, Any]]) -> Path:
    """sections: (heading, body) where body is a string, a list of row dicts (table) or a dict (key: value list)."""
    parts = [f"# {title}\n"]
    for head, body in sections:
        parts.append(f"\n## {head}\n")
        if isinstance(body, str):
            parts.append(body.rstrip() + "\n")
        elif isinstance(body, Mapping):
            parts.extend(f"- **{k}**: {_fmt(v, '.4g')}\n" for k, v in body.items())
        else:
            parts.append(markdown_table(list(body)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts))
    return path


def write_csv(path: Union[str, Path], rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    return path


def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def write_json(path: Union[str, Path], obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=1, default=str))
    return path
