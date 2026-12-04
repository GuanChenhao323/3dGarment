"""Resolve a finished-length residue using the source program's legal extension range."""

from sleeve_length_feedback import STEP_MM, decode, encode, nearest


def reachable_range(reach, band, denominator, arm, cap, maximum_parameter):
    lower = reach + band
    upper = max(
        denominator * maximum_parameter, 50 + min(0.7 * arm * maximum_parameter, cap)
    )
    return lower, upper


def bounded_message(total, lower, upper):
    """Simulated sender supplies only the requested successive bits to the receiver."""
    first, last = nearest(lower / STEP_MM), nearest(upper / STEP_MM)
    for bits in range(5, 17):
        symbol = encode(total, bits, "residue")
        start = first + (symbol - first) % (1 << bits)
        if start > last:
            return bits, None
        if start + (1 << bits) > last:
            return bits, min(upper, max(lower, STEP_MM * start))
    raise ValueError("Expected a unique or impossible code after sixteen bits")


def messages(total, lower, upper):
    if upper <= lower:
        raise ValueError("Empty legal extension range")
    bits, value = bounded_message(total, lower, upper)
    yield "progressive", bits, value
    for label, b in (("absolute_five", 5), ("absolute_matched", bits)):
        interval = (lower, upper)
        yield (
            label,
            b,
            decode(
                encode(total, b, "absolute", interval=interval),
                b,
                "absolute",
                interval=interval,
            ),
        )
    yield "fixed_eight_grid", 8, STEP_MM * min(255, max(0, nearest(total / STEP_MM)))
