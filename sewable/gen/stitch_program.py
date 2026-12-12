"""An image-only target with an optional seam program indexed by generated stitch order."""

import json
import math

from sewable.core.constraints import GATHER_MIN
from sewable.gen.data import build_messages
from sewable.gen.schema import text_to_pattern

SYSTEM = (
    "Draw the sewing pattern in the image as compact SGSL JSON. Write meta, panels "
    "in millimetres and stitches [edge A,edge B,flip]. Each edge is [panel,index]. "
    "When including relations, give one entry per stitch in order. Use 0 for equal, "
    "or [kind,side,value] where kind is gather or ease, side 0 denotes A and 1 "
    "denotes B as the first argument, and value is the gather ratio or ease bound."
)
ARMS = ("geometry", "program")
KEYS = {"meta", "panels", "stitches"}


def prompt(image, target=None):
    return build_messages("img2pat", image=image, system=SYSTEM, target=target)


def _key(a, b):
    for x in (a, b):
        if not (
            isinstance(x, list)
            and len(x) == 2
            and isinstance(x[0], str)
            and type(x[1]) is int
            and x[1] >= 0
        ):
            raise ValueError("Invalid edge address")
    if a == b:
        raise ValueError("Self-paired edge")
    return tuple(sorted((tuple(a), tuple(b))))


def _stitches(g):
    if (
        set(g) != KEYS
        or not isinstance(g["meta"], dict)
        or not isinstance(g["panels"], list)
        or not isinstance(g["stitches"], list)
    ):
        raise ValueError("Invalid geometry fields")
    meta = g["meta"]
    if (
        meta.get("compact_mirror")
        or meta.get("n_panels") != len(g["panels"])
        or meta.get("n_stitches") != len(g["stitches"])
        or not g["stitches"]
    ):
        raise ValueError("Partial geometry")
    seen = set()
    for s in g["stitches"]:
        if not isinstance(s, list) or len(s) != 3 or s[2] not in (0, 1):
            raise ValueError("Expected two edge addresses and flip only")
        k = _key(*s[:2])
        if seen.intersection(k):
            raise ValueError("Reused edge")
        seen.update(k)
        yield k


def expand(g, codes):
    """Expand each local pointer to the actual ordered edge references, never measuring a curve."""
    keys = list(_stitches(g))
    if not isinstance(codes, list) or len(keys) != len(codes):
        raise ValueError("One relation required per stitch")
    ops = []
    for (a, b, _), code in zip(g["stitches"], codes, strict=True):
        if type(code) is int and code == 0:
            ops.append(["seam_equal", a, b])
            continue
        if not isinstance(code, list) or len(code) != 3:
            raise ValueError("Invalid relation")
        kind, side, value = code
        if (
            kind not in ("ease", "gather")
            or type(side) is not int
            or side not in (0, 1)
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or (kind == "ease" and not 0 <= value <= 0.5)
            or (kind == "gather" and value < 1 + GATHER_MIN)
        ):
            raise ValueError("Invalid directed relation")
        ops.append([kind, b if side else a, a if side else b, value])
    return ops


def pack(g, constraints, *, excluded=None):
    """Program supervision is keyed by unordered edge identity, independent of list order."""
    mapping = {}
    for op in constraints:
        if op[0] not in ("seam_equal", "ease", "gather"):
            continue
        if len(op) != (3 if op[0] == "seam_equal" else 4):
            raise ValueError("Malformed reference relation")
        key = _key(*op[1:3])
        if key in mapping:
            raise ValueError("Ambiguous reference relation")
        mapping[key] = op
    keys = list(_stitches(g))
    if not set(keys).issubset(mapping):
        raise ValueError("A stitch has no reference relation")
    unused = mapping.keys() - set(keys)
    if unused and excluded is None:
        raise ValueError("Unexpected relations outside the stitch list")
    edges = {e for k in keys for e in k}
    for k in unused:
        if edges.intersection(k):
            raise ValueError("Unpaired constraint reuses a stitched edge")
        excluded[mapping[k][0]] += 1
    if len(keys) != len(mapping) - len(unused):
        raise ValueError("Reference and geometry have different pairings")
    codes = []
    for k, (a, _, _) in zip(keys, g["stitches"], strict=True):
        op = mapping[k]
        codes.append(0 if op[0] == "seam_equal" else [op[0], int(op[1] != a), op[3]])
    for k, op in zip(keys, expand(g, codes), strict=True):
        if op[0] != "seam_equal" and op != mapping[k]:
            raise ValueError("Changed orientation or parameter")
    return codes


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def targets(record, *, excluded=None):
    if (
        record["split"] not in ("train", "val")
        or record["task"] != "geo2con"
        or record["target_format"] != "constraints"
        or record["meta"]["vocab"] != "sgsl-2"
        or record["meta"]["perturb_geometry"]
        or record["compact_mirror"]
    ):
        raise ValueError("Expected clean training or validation supervision")
    g = json.loads(record["geometry_text"])
    if not all(len(s) == 5 for s in g["stitches"]):
        raise ValueError("Expected length-augmented source")
    g["stitches"] = [s[:3] for s in g["stitches"]]
    constraints = json.loads(record["messages"][-1]["content"][0]["text"])[
        "constraints"
    ]
    codes = pack(g, constraints, excluded=excluded)
    return {"geometry": compact(g), "program": compact({**g, "relations": codes})}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def decode(text, arm):
    """Strict paired decoding. A malformed program cannot silently become equal seams."""
    if arm not in ARMS:
        raise ValueError(arm)
    g = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(g, dict):
        raise TypeError("Expected a JSON object")
    if arm == "program":
        codes = g.pop("relations", None)
        ops = expand(g, codes)
    else:
        list(_stitches(g))
        ops = []
    geom = compact(g)
    relations = compact({"constraints": ops, "quantities": []})
    p, graph, issues = text_to_pattern(relations, geometry_text=geom)
    if (
        p.meta["rejected"]
        or len(p.panels) != len(g["panels"])
        or len(p.stitches) != len(g["stitches"])
    ):
        raise ValueError("Incomplete generated geometry")
    if arm == "program":
        from sewable.eval.sewability import schema_rejection
        from sewable.gen.schema import schema_violations

        if schema_violations(issues) or schema_rejection(p, graph):
            raise ValueError("Program failed schema validation")
    return geom, relations
