"""Inference from a generated program and a training-only instruction table."""

import json

from fit_stitch_address_table import predict
from solve_local_seam_graph import solve_local

from experiments.structure import protect_raw as protect
from sewable.gen.stitch_program import expand


def execute(text, auxiliary, *, lookup_primary=False):
    """Return a corrected Pattern and a decision trace. Input errors propagate.

    Both code lists must follow generated stitch order. No scoring, target
    geometry, file access, or reference assignment is used for selection.
    """
    p, emitted, reason = protect.base.parse_output(text, "program")
    if emitted is None:
        raise ValueError(reason or "Missing generated instructions")
    g = json.loads(text)
    g.pop("relations")
    other = sorted(expand(g, auxiliary), key=lambda op: protect.src.pair(*op[1:3]))
    primary, aux = (other, emitted) if lookup_primary else (emitted, other)
    q = solve_local(p, primary)
    connected = protect.parent.select(p, q, primary, aux)
    z = protect.proj.restore(p, q, set(connected["keep"]))
    choice = protect.choose(p, z, primary, aux)
    y = (
        protect.proj.restore(p, z, set(choice["least"]["keep"]))
        if choice["trigger"]
        else z
    )
    return y, {
        "primary": primary,
        "auxiliary": aux,
        "connected": connected,
        "protection": choice,
        "motion": protect.base.displacement(p, y),
        "unmet": int(sum(protect.proj.errors(y, primary) > 3)),
    }


def from_program(text, tables, *, lookup_primary=False):
    """Use the Procedure tables from fit_stitch_address_table.load(..., 'all')."""
    g = json.loads(text)
    g.pop("relations", None)
    decisions, coverage = predict(g, tables)
    y, trace = execute(text, decisions["procedure"], lookup_primary=lookup_primary)
    return y, {**trace, "coverage": coverage}
