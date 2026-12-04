"""Apply a native length-parameter increment to the sleeve and its straight or flared cuff."""

import numpy as np
from export_repair_spec import native_edges
from test_external_sleeve_length_handoffs import measurements, set_panel_reaches

from sewable.core.pattern import load_garmentcode


def cuff_geometry(pat):
    pieces = {
        k: p
        for k, p in pat.panels.items()
        if k.startswith(("sl_right_cuff", "sl_left_cuff"))
    }
    if not pieces:
        return {}, 0.0
    names = {
        k
        for side in ("right", "left")
        for part in ("f", "b")
        for k in (f"sl_{side}_cuff_{part}", f"sl_{side}_cuff_skirt_{part}")
    }
    if pieces.keys() - names:
        raise ValueError("Unrecognized cuff components")
    totals = []
    for side in ("right", "left"):
        for part in ("f", "b"):
            panels = [
                pieces[k]
                for k in (f"sl_{side}_cuff_{part}", f"sl_{side}_cuff_skirt_{part}")
                if k in pieces
            ]
            if not panels or any(e.kind != "line" for p in panels for e in p.edges):
                raise ValueError("Expected matched straight-sided sleeve cuffs")
            totals.append(sum(float(np.ptp(p.vertices[:, 1])) for p in panels))
    if min(totals) <= 0 or np.ptp(totals) > 0.2:
        raise ValueError("Cuff height differs across halves")
    return pieces, float(np.mean(totals))


def infer_length(m, band, limit, arm):
    if limit is not None and band > 0 and band < limit - 0.1:
        return band / (0.7 * arm)
    visible = [(r + band) / den for r, den, _, _ in m.values() if r > 50.1]
    if visible:
        return float(np.median(visible))
    lower = max(0.1, band / (0.7 * arm))
    upper = min(1.15, min((50 + band) / den for _, den, _, _ in m.values()))
    return (lower + max(lower, upper)) / 2


def edit(doc, arm, delta, *, stored_length=None, stored_limit=None, resize=True):
    pat = load_garmentcode(doc)
    m = measurements(pat, arm)
    if not m:
        return None, {}
    pieces, band = cuff_geometry(pat)
    k = (
        stored_length
        if stored_length is not None
        else infer_length(m, band, stored_limit, arm)
    )
    cap = band if stored_limit is None else stored_limit
    new_band = min(cap, 0.7 * arm * (k + delta)) if pieces else 0.0
    goals = {
        name: max(50.0, (k + delta) * den - new_band)
        for name, (_, den, _, _) in m.items()
    }
    cut = set_panel_reaches(doc, pat, m, goals, fixed_wrist=True)
    if resize and pieces and abs(new_band - band) > 1e-8:
        result = load_garmentcode(cut)
        for key in pieces:
            panel = result.panels[key]
            panel.vertices[:, 1] *= new_band / band
            panel.sync_edges()
        cut = native_edges(cut, result)[0]
    return cut, {
        "k_used": k,
        "band_mm": band,
        "next_band_mm": new_band,
        "right_reach_mm": m["right_sleeve_f"][0],
        "next_right_reach_mm": goals["right_sleeve_f"],
    }
