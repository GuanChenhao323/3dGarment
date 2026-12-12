"""An unnamed cyclic panel stream. Only live seams can be closed."""

import json
import math

import numpy as np
from edge_program import encode, meta, open_links

from sewable.core.constraints import GATHER_MIN

PAD, START, END, NEXT, FREE = range(5)
OPEN = 5
CLOSE = 9
MAX_LIVE = 128
LIMIT = 320
VOCAB = CLOSE + MAX_LIVE
KINDS = ("line", "quad", "cubic", "arc")
SCALE = np.array(
    [120, 120, 60, 60, 60, 60, 200, 200, 250, 1000, 250, 90, 90, 90], float
)


def name(i):
    return f"p{i:03d}"


def advance(state, token):
    panel, edge, live, closed = state
    if not FREE <= token < VOCAB:
        if token == NEXT and edge >= 3:
            return panel + 1, 0, live, closed
        if token == END and edge >= 3 and not live and closed:
            return None
        raise ValueError("Invalid boundary termination")
    if OPEN <= token < CLOSE:
        if live >= MAX_LIVE:
            raise ValueError("Too many open seams")
        live += 1
    elif token >= CLOSE:
        if token - CLOSE >= live:
            raise ValueError("Unavailable pointer")
        live -= 1
        closed += 1
    return panel, edge + 1, live, closed


def context(tokens):
    state = (0, 0, 0, 0)
    if len(tokens) > LIMIT:
        raise ValueError("Too many actions")
    states = []
    for token in tokens:
        if state is None:
            raise ValueError("Trailing actions")
        states.append(state)
        state = advance(state, int(token))
    if state is not None:
        raise ValueError("Unterminated plan")
    return states


def plan(tokens):
    states = context(tokens)
    rows = []
    row = []
    positions = []
    for i, t in enumerate(tokens):
        t = int(t)
        if t in (NEXT, END):
            rows.append(row)
            row = []
        elif t == FREE:
            row.append(0)
        elif t < CLOSE:
            positions.append(i)
            row.append(OPEN - t - 1)
        else:
            row.append(t - CLOSE + 1)
    names = [name(i) for i in range(len(rows))]
    stitches, _ = open_links(names, rows, "geometry")
    lookup = {(name(states[i][0]), states[i][1]): i for i in positions}
    order = []
    for a, b, _ in stitches:
        (idx,) = [lookup[tuple(k)] for k in (a, b) if tuple(k) in lookup]
        order.append(idx)
    if sorted(order) != positions:
        raise ValueError("Program addresses lost")
    return names, stitches, order


def curve_params(edge):
    kind = KINDS.index(edge[0])
    values = [float(x) for x in np.asarray(edge[1:], float).ravel()]
    if len(values) != (0, 2, 4, 1)[kind]:
        raise ValueError("Invalid control points")
    return kind, values + [0.0] * (4 - len(values))


def shape(edge, values):
    c = values[2:6].tolist()
    return [["line"], ["quad", c[:2]], ["cubic", c[:2], c[2:]], ["arc", c[0]]][
        int(edge)
    ]


def draw(tokens, kinds, values):
    names, stitches, order = plan(tokens)
    if (
        values.shape != (len(tokens), len(SCALE))
        or len(tokens) != len(kinds)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Unexpected drawing")
    panels = []
    start = 0
    for stop, token in enumerate(tokens):
        if token not in (NEXT, END):
            continue
        chunk = values[start:stop]
        center = chunk[:, 6:8].mean(axis=0)
        verts = chunk[:, :2] + center
        panels.append(
            {
                "name": name(len(panels)),
                "verts": verts.tolist(),
                "edges": [
                    shape(k, v) for k, v in zip(kinds[start:stop], chunk, strict=True)
                ],
                "place": chunk[:, 8:].mean(axis=0).tolist(),
            }
        )
        start = stop + 1
    return {
        "meta": meta(names, stitches),
        "panels": panels,
        "stitches": stitches,
    }, order


def supervision(obj):
    """Training only. Check correspondence after panel renaming and stitch sorting."""
    encoded = json.loads(encode(obj, "program", "links_first"))
    names = encoded["names"]
    lut = {k: name(i) for i, k in enumerate(names)}
    tokens = []
    codes = {}
    kinds = []
    coords = []
    for i, (p, links) in enumerate(zip(obj["panels"], encoded["links"], strict=True)):
        verts = np.asarray(p["verts"], float)
        center = verts.mean(0)
        if len(verts) != len(links) or names[i] != p["name"]:
            raise ValueError("Invalid cyclic panel")
        for point, edge, slot in zip(verts, p["edges"], links, strict=True):
            if isinstance(slot, list):
                code, rule = slot
                codes[len(tokens)] = rule
                token = OPEN - code - 1
            else:
                token = CLOSE + slot - 1 if slot else FREE
            tokens.append(token)
            kind, params = curve_params(edge)
            kinds.append(kind)
            coords.append([*(point - center), *params, *center, *p["place"]])
        tokens.append(NEXT if i + 1 < len(names) else END)
        coords.append([0.0] * len(SCALE))
        kinds.append(-1)
    coords = np.asarray(coords, float)
    states = context(tokens)
    g, order = draw(tokens, kinds, coords)
    target = sorted(
        ([[lut[a[0]], a[1]], [lut[b[0]], b[1]], f], rule)
        for (a, b, f), rule in zip(obj["stitches"], obj["relations"], strict=True)
    )
    if list(zip(g["stitches"], [codes[j] for j in order], strict=True)) != target:
        raise ValueError("Changed directed seam")
    for x, y in zip(obj["panels"], g["panels"], strict=True):
        if (
            lut[x["name"]] != y["name"]
            or x["edges"] != y["edges"]
            or x["place"] != y["place"]
            or not np.allclose(x["verts"], y["verts"], rtol=0, atol=1e-8)
        ):
            raise ValueError("Changed geometry")
    return g, tokens, states, kinds, coords, order, codes


def decode_rule(scores):
    if len(scores) != 10 or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid relation prediction")
    c = int(np.argmax(scores[:5]))
    if c == 0:
        return 0
    v = math.exp(float(scores[c + 5]))
    side = (c - 1) % 2
    if c < 3:
        return ["ease", side, min(0.5, max(0.0, v - 1))]
    return ["gather", side, max(1.0 + GATHER_MIN, v)]
