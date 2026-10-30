"""Synthetic garments WITH harvested-style constraint graphs, for offline tests and the `--dry-run` pipeline.

`sewable.core.synth` builds sewable-by-construction geometry but no constraint graph; this module wraps it into
four families covering all ten constraint types:

    bodice_half   front/back on fold + one sleeve: seam_equal|ease, fold, tangent, notch_pair, grain, dimension
    bodice_full   right halves mirrored to left halves (mirror x3), CF/CB seams, ease sleeves
    gathered      gathered skirt on a band: gather, fold
    dart_skirt    front/back skirt with waist darts on fold: dart, seam_equal, fold

Each sample is a dict {id, design_id, body_id, family, pattern, graph, caption, params} where every
constraint carries provenance "harvested" and id "h:<n>" (CONVENTIONS §9). Nothing here is ground truth for
real garments; it only exercises the data path.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..core.constraints import Constraint, ConstraintGraph, Quantity
from ..core.geometry import Line, QuadBezier
from ..core.pattern import Panel, Pattern, Stitch
from ..core.synth import bodice_with_sleeves, gathered_skirt
from .schema import mirror_panel

FAMILIES = ("bodice_half", "bodice_full", "gathered", "dart_skirt")


def _graph() -> ConstraintGraph:
    return ConstraintGraph(meta={"source": "synthetic", "harvest_version": "synth-0"})


def _add(g: ConstraintGraph, typ: str, args: Dict[str, Any], soft: bool = False) -> None:
    c = Constraint(typ, args, "harvested", soft=soft, id=f"h:{len(g.constraints)}")
    g.add(c)


def _seam_relations(p: Pattern, g: ConstraintGraph, ease: float) -> None:
    for k, s in enumerate(p.stitches):
        a, b = tuple(s.a), tuple(s.b)
        if s.type == "ease":
            la, lb = p.edge(a).length(), p.edge(b).length()
            long_, short = (a, b) if la >= lb else (b, a)
            _add(g, "ease", {"a": long_, "b": short, "r_max": round(max(ease * 1.5, 0.01), 3)})
        elif s.type == "gather":
            la, lb = p.edge(a).length(), p.edge(b).length()
            long_, short = (a, b) if la >= lb else (b, a)
            r = max(la, lb) / max(min(la, lb), 1e-9)
            s.meta["ratio"] = r
            _add(g, "gather", {"a": long_, "b": short, "r": round(r, 3)})
        else:
            _add(g, "seam_equal", {"a": a, "b": b})
        g.constraints[-1].meta["stitch"] = k


def _bodice_params(rng: np.random.Generator) -> Dict[str, Any]:
    return {"ease": float(rng.choice([0.0, 0.02, 0.04])), "body_w": float(rng.uniform(220, 290)),
            "side_h": float(rng.uniform(190, 250)), "sleeve_len": float(rng.uniform(150, 560)),
            "wrist_w": float(rng.uniform(180, 260))}


def _sleeve_word(L: float) -> str:
    return "short" if L < 260 else ("elbow-length" if L < 420 else "long")


def _cap_half(S, E, target_len: float, cx_lo: float, cx_hi: float) -> QuadBezier:
    """Quadratic cap half from S to E whose tangent at the cap top is horizontal (control point at the top's
    height) and whose arc length equals target_len (bisection on the control point's x)."""
    S, E = np.asarray(S, float), np.asarray(E, float)
    top_y = max(S[1], E[1])
    lo, hi = cx_lo, cx_hi
    f = lambda cx: QuadBezier(S, np.array([cx, top_y]), E).length() - target_len  # noqa: E731
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:  # target outside the reachable range: take the closer end
        return QuadBezier(S, np.array([lo if abs(flo) < abs(fhi) else hi, top_y]), E)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) * flo > 0:
            lo, flo = mid, f(mid)
        else:
            hi = mid
    return QuadBezier(S, np.array([0.5 * (lo + hi), top_y]), E)


def _consistent_sleeve(p: Pattern, ease: float, sleeve_len: float, wrist_w: float) -> None:
    """Replace core.synth's sleeve (whose cap is longer than the armhole for most parameters, see
    docs/CORE_CHANGE_REQUESTS.md) by one whose cap halves are exactly armhole * (1 + ease) long and meet
    with a horizontal common tangent at the cap top (so `tangent(sleeve, 3)` holds). Same indexing as core."""
    L_ab, L_af = p.edge(("back", 2)).length(), p.edge(("front", 2)).length()
    chord = 0.85 * min(L_ab, L_af)
    cap_h = 0.45 * chord
    half_w = float(np.sqrt(chord ** 2 - cap_h ** 2))
    W = 2.0 * half_w
    wrist_w = min(wrist_w, 0.95 * W)
    xl0, xr0 = (W - wrist_w) / 2.0, (W + wrist_w) / 2.0
    V = np.asarray([(xl0, 0), (xr0, 0), (W, sleeve_len), (W / 2.0, sleeve_len + cap_h), (0, sleeve_len)], float)
    back = _cap_half(V[2], V[3], L_ab * (1.0 + ease), W / 2.0, W + half_w)
    front = _cap_half(V[3], V[4], L_af * (1.0 + ease), -half_w, W / 2.0)
    edges = [Line(V[0], V[1]), Line(V[1], V[2]), back, front, Line(V[4], V[0])]
    old = p.panels["sleeve"]
    p.panels["sleeve"] = Panel("sleeve", V, [(i, (i + 1) % 5) for i in range(5)], edges, dict(old.placement),
                               list(old.roles))


def bodice_half(rng: np.random.Generator) -> Dict[str, Any]:
    prm = _bodice_params(rng)
    p = bodice_with_sleeves(ease=prm["ease"], body_w=prm["body_w"], side_h=prm["side_h"],
                            sleeve_len=prm["sleeve_len"], wrist_w=prm["wrist_w"], ease_type="ease")
    _consistent_sleeve(p, prm["ease"], prm["sleeve_len"], prm["wrist_w"])
    g = _graph()
    _seam_relations(p, g, prm["ease"])
    _add(g, "fold", {"panel": "front", "edge": 5})
    _add(g, "fold", {"panel": "back", "edge": 5})
    _add(g, "tangent", {"panel": "sleeve", "vertex": 3})
    _add(g, "notch_pair", {"a": ("front", 2), "s": 0.5, "b": ("sleeve", 3), "t": 0.5})
    _add(g, "notch_pair", {"a": ("back", 2), "s": 0.4, "b": ("sleeve", 2), "t": 0.6})
    for n in p.panels:
        _add(g, "grain", {"panel": n, "dir": [0.0, 1.0]})
    g.quantities["hem_half"] = Quantity("hem_half", "edge_length", [("front", 0)])
    _add(g, "dimension", {"quantity": "hem_half", "value": round(p.edge(("front", 0)).length(), 1),
                          "expr": "0.25*hip+ease_hip"}, soft=True)
    g.quantities["underarm_length"] = Quantity("underarm_length", "edge_length", [("sleeve", 1)])
    _add(g, "dimension", {"quantity": "underarm_length", "value": round(p.edge(("sleeve", 1)).length(), 1)})
    cap = "eased sleeve caps" if prm["ease"] > 0 else "set-in sleeves"
    caption = f"a {_sleeve_word(prm['sleeve_len'])}-sleeved fitted top cut on the fold with {cap}"
    return {"pattern": p, "graph": g, "caption": caption, "params": prm}


def bodice_full(rng: np.random.Generator) -> Dict[str, Any]:
    prm = _bodice_params(rng)
    half = bodice_with_sleeves(ease=prm["ease"], body_w=prm["body_w"], side_h=prm["side_h"],
                               sleeve_len=prm["sleeve_len"], wrist_w=prm["wrist_w"], ease_type="ease")
    _consistent_sleeve(half, prm["ease"], prm["sleeve_len"], prm["wrist_w"])
    panels: Dict[str, Panel] = {}
    emaps = {}
    axes = {"front": {"point": [0.0, 0.0], "dir": [0.0, 1.0]}, "back": {"point": [0.0, 0.0], "dir": [0.0, 1.0]},
            "sleeve": {"point": [-40.0, 0.0], "dir": [0.0, 1.0]}}
    for n, pan in half.panels.items():
        r = pan.copy()
        r.name = f"{n}_r"
        if n in ("front", "back"):
            r.roles[5] = "seam"      # CF / CB become seams
        panels[r.name] = r
        left, em, _ = mirror_panel(r, f"{n}_l", axes[n])
        panels[left.name] = left
        emaps[n] = em
    st: List[Stitch] = []
    for s in half.stitches:
        a, b = (f"{s.a[0]}_r", s.a[1]), (f"{s.b[0]}_r", s.b[1])
        st.append(Stitch(a, b, s.flip, s.type, s.intent_source))
        al = (f"{s.a[0]}_l", emaps[s.a[0]][s.a[1]])
        bl = (f"{s.b[0]}_l", emaps[s.b[0]][s.b[1]])
        st.append(Stitch(al, bl, s.flip, s.type, s.intent_source))
    st.append(Stitch(("front_r", 5), ("front_l", emaps["front"][5]), True, "plain", "program"))
    st.append(Stitch(("back_r", 5), ("back_l", emaps["back"][5]), True, "plain", "program"))
    p = Pattern("bodice_full", panels, st, meta={"synthetic": True, "ease": prm["ease"]})
    g = _graph()
    _seam_relations(p, g, prm["ease"])
    for n in ("front", "back", "sleeve"):
        _add(g, "mirror", {"panel_a": f"{n}_r", "panel_b": f"{n}_l", "axis": axes[n]})
    _add(g, "tangent", {"panel": "sleeve_r", "vertex": 3})
    for n in p.panels:
        _add(g, "grain", {"panel": n, "dir": [0.0, 1.0]})
    cap = "eased sleeve caps" if prm["ease"] > 0 else "set-in sleeves"
    return {"pattern": p, "graph": g, "params": prm,
            "caption": f"a symmetric {_sleeve_word(prm['sleeve_len'])}-sleeved top with centre front and centre back seams and {cap}"}


def gathered(rng: np.random.Generator) -> Dict[str, Any]:
    prm = {"waist": float(rng.uniform(300, 400)), "gather_ratio": float(rng.choice([1.25, 1.5, 2.0])),
           "length": float(rng.uniform(400, 800)), "flare": float(rng.uniform(60, 180))}
    p = gathered_skirt(waist=prm["waist"], gather_ratio=prm["gather_ratio"], length=prm["length"], flare=prm["flare"])
    g = _graph()
    _seam_relations(p, g, 0.0)
    _add(g, "fold", {"panel": "skirt_f", "edge": 3})
    _add(g, "fold", {"panel": "band_f", "edge": 3})
    g.quantities["waist_half"] = Quantity("waist_half", "edge_length", [("band_f", 0)])
    _add(g, "dimension", {"quantity": "waist_half", "value": round(prm["waist"], 1), "expr": "0.25*waist+10"})
    word = "midi" if prm["length"] > 600 else "knee-length"
    full = {1.25: "lightly", 1.5: "softly", 2.0: "fully"}[prm["gather_ratio"]]
    return {"pattern": p, "graph": g, "params": prm,
            "caption": f"a {full} gathered {word} skirt with a flared hem on a straight waistband"}


def _dart_panel(name: str, W: float, L: float, dw: float, dl: float, x0: float) -> Panel:
    V = np.asarray([(0, 0), (W, 0), (W, L), (x0 + dw / 2, L), (x0, L - dl), (x0 - dw / 2, L), (0, L)], float)
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    eps = [(i, (i + 1) % n) for i in range(n)]
    roles = ["hem", "seam", "opening", "dart_leg", "dart_leg", "opening", "fold"]
    return Panel(name, V, eps, edges, {}, roles)


def dart_skirt(rng: np.random.Generator) -> Dict[str, Any]:
    prm = {"hip_half": float(rng.uniform(220, 280)), "length": float(rng.uniform(450, 700)),
           "dart_w": float(rng.uniform(20, 35)), "dart_l": float(rng.uniform(90, 140))}
    W, L = prm["hip_half"], prm["length"]
    front = _dart_panel("skirt_front", W, L, prm["dart_w"], prm["dart_l"], 0.55 * W)
    back = _dart_panel("skirt_back", W, L, prm["dart_w"] * 1.2, prm["dart_l"] * 1.1, 0.5 * W)
    st = [Stitch(("skirt_front", 1), ("skirt_back", 1), False, "plain", "program")]
    p = Pattern("dart_skirt", {"skirt_front": front, "skirt_back": back}, st, meta={"synthetic": True})
    g = _graph()
    _seam_relations(p, g, 0.0)
    for n in p.panels:
        _add(g, "dart", {"leg1": (n, 3), "leg2": (n, 4), "apex": (n, 4)})
        _add(g, "fold", {"panel": n, "edge": 6})
        _add(g, "grain", {"panel": n, "dir": [0.0, 1.0]})
    g.quantities["skirt_length"] = Quantity("skirt_length", "edge_length", [("skirt_front", 6)])
    _add(g, "dimension", {"quantity": "skirt_length", "value": round(L, 1)})
    return {"pattern": p, "graph": g, "params": prm,
            "caption": f"a straight {'knee-length' if L > 560 else 'short'} pencil skirt with one waist dart per panel"}


_BUILDERS = {"bodice_half": bodice_half, "bodice_full": bodice_full, "gathered": gathered, "dart_skirt": dart_skirt}


def make_sample(family: str, seed: int, design_idx: int = 0, body_idx: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = _BUILDERS[family](rng)
    d.update({"family": family, "design_id": f"syn-{family}-{design_idx:05d}", "body_id": f"body-{body_idx:04d}",
              "id": f"syn-{family}-{design_idx:05d}-b{body_idx:04d}"})
    return d


def synth_dataset(n: int = 40, seed: int = 0, n_bodies: Optional[int] = None) -> List[Dict[str, Any]]:
    """n samples cycling over the families; body ids drawn from a pool so that bodies repeat across designs."""
    rng = np.random.default_rng(seed)
    n_bodies = n_bodies or max(4, n // 4)
    out = []
    for i in range(n):
        fam = FAMILIES[i % len(FAMILIES)]
        out.append(make_sample(fam, int(rng.integers(1 << 30)), design_idx=i, body_idx=int(rng.integers(n_bodies))))
    return out


def edit_variant(sample: Dict[str, Any], seed: int = 0) -> Optional[Dict[str, Any]]:
    """An editing pair target: same design (same design_id, hence same split), one parameter changed."""
    rng = np.random.default_rng(seed)
    fam = sample["family"]
    prm = dict(sample["params"])
    if fam in ("bodice_half", "bodice_full"):
        delta = float(rng.choice([-80, -50, 50, 80]))
        prm["sleeve_len"] = max(120.0, prm["sleeve_len"] + delta)
        instr = f"make the sleeves {abs(delta):.0f} mm {'longer' if delta > 0 else 'shorter'}"
        rng2 = _FixedRng(prm)
        d = _BUILDERS[fam](rng2)
    elif fam == "gathered":
        delta = float(rng.choice([-100, 100]))
        prm["length"] = max(300.0, prm["length"] + delta)
        instr = f"make the skirt {abs(delta):.0f} mm {'longer' if delta > 0 else 'shorter'}"
        d = _BUILDERS[fam](_FixedRng(prm))
    else:
        return None
    d.update({k: sample[k] for k in ("family", "design_id", "body_id")})
    d["id"] = sample["id"] + "-edit"
    d["instruction"] = instr
    return d


class _FixedRng:
    """Feeds fixed parameter values back into a family builder (replays uniform/choice calls in order)."""

    def __init__(self, prm: Dict[str, Any]):
        self.vals = list(prm.values())
        self.k = 0

    def _next(self):
        v = self.vals[self.k]
        self.k += 1
        return v

    def uniform(self, *a, **k):
        return self._next()

    def choice(self, *a, **k):
        return self._next()


def render_pattern_png(pattern: Pattern, path: str, size_px: int = 384, dpi: int = 96) -> str:
    """Flat 2D render of the panels (matplotlib, Agg) laid out left to right: a stand-in for GCD-MM renders."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_aspect("equal")
    x_off = 0.0
    for name, pan in pattern.panels.items():
        o = pan.outline(1.0)
        o = o - o.min(axis=0) + np.array([x_off, 0.0])
        ax.fill(o[:, 0], o[:, 1], facecolor="#cfd8e3", edgecolor="#203040", linewidth=1.0)
        c = o.mean(axis=0)
        ax.text(c[0], c[1], name, fontsize=6, ha="center", va="center")
        x_off = float(o[:, 0].max()) + 40.0
    ax.autoscale_view()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path
