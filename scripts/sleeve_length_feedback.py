"""Encode a requested right-front sleeve reach and decode it at a receiving editor."""

import argparse
import math

STEP_MM = 4.0


def nearest(x):
    return math.floor(x + 0.5)


def encode(request, bits, scheme, *, prediction=None, interval=None):
    if not math.isfinite(request) or request <= 0 or not 1 <= bits <= 16:
        raise ValueError("Expected a positive finite reach and 1 to 16 bits")
    count = 1 << bits
    if scheme == "residue":
        return nearest(request / STEP_MM) % count
    if scheme == "correction":
        if prediction is None or not math.isfinite(prediction):
            raise ValueError("Correction requires a shared finite predicted reach")
        raw = nearest((request - prediction) / STEP_MM) + count // 2
    elif scheme == "absolute":
        if (
            interval is None
            or not all(map(math.isfinite, interval))
            or interval[1] <= interval[0]
        ):
            raise ValueError("Absolute coding requires an increasing reach interval")
        lo, hi = interval
        raw = nearest((request - lo) * (count - 1) / (hi - lo))
    else:
        raise ValueError("Unknown scheme")
    return max(0, min(count - 1, raw))


def decode(symbol, bits, scheme, *, prediction=None, interval=None):
    if not 1 <= bits <= 16 or not 0 <= symbol < 1 << bits:
        raise ValueError("Symbol is outside its declared bit width")
    count = 1 << bits
    if scheme == "absolute":
        if (
            interval is None
            or not all(map(math.isfinite, interval))
            or interval[1] <= interval[0]
        ):
            raise ValueError("Absolute coding requires an increasing reach interval")
        lo, hi = interval
        return lo + symbol * (hi - lo) / (count - 1)
    if prediction is None or not math.isfinite(prediction):
        raise ValueError("A finite receiver prediction is required")
    if scheme == "residue":
        cycles = nearest((prediction / STEP_MM - symbol) / count)
        return STEP_MM * (symbol + count * cycles)
    if scheme == "correction":
        return prediction + STEP_MM * (symbol - count // 2)
    raise ValueError("Unknown scheme")


def decode_feasible_residue(symbol, bits, prediction, minimum):
    """Unwrap to a bin attainable by a request at or above the native minimum."""
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("A positive finite minimum reach is required")
    raw = decode(symbol, bits, "residue", prediction=prediction)
    first = nearest(minimum / STEP_MM)
    first += (symbol - first) % (1 << bits)
    return max(raw, STEP_MM * first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("encode", "decode"))
    parser.add_argument("scheme", choices=("absolute", "residue", "correction"))
    parser.add_argument("bits", type=int)
    parser.add_argument(
        "value", help="Requested reach in millimetres, or received integer symbol"
    )
    parser.add_argument("--prediction", type=float)
    parser.add_argument("--interval", nargs=2, type=float)
    args = parser.parse_args()
    fn, value = (
        (encode, float(args.value))
        if args.operation == "encode"
        else (decode, int(args.value))
    )
    print(
        fn(
            value,
            args.bits,
            args.scheme,
            prediction=args.prediction,
            interval=args.interval,
        )
    )
