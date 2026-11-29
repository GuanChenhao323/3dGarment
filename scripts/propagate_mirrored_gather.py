"""Follow hard mirror correspondences when updating a directed gather coefficient."""

from collections import defaultdict
from copy import deepcopy

from sewable.solver.variables import VarIndex


def mirrored_edges(pattern, graph):
    index = VarIndex(pattern, graph)
    matched = defaultdict(set)
    by_id = {c.id: c for c in graph.by_type("mirror")}
    for info in index.mirrors.values():
        if (
            not info.eliminated
            or info.error
            or info.panel_a == info.panel_b
            or by_id[info.cid].soft
        ):
            continue
        a, b = info.panel_a, info.panel_b
        mapping = dict(info.pairs)
        slots = defaultdict(list)
        for i, e in enumerate(pattern.panels[a].edges):
            if e.kind in ("line", "quadratic", "cubic"):
                ordered = tuple(index.edge_slots(a, i))
                slots[e.kind, min(ordered, ordered[::-1])].append((a, i))
        for i, e in enumerate(pattern.panels[b].edges):
            ordered = index.edge_slots(b, i)
            if not all(v in mapping for v in ordered):
                continue
            mapped = tuple(mapping[v] for v in ordered)
            candidates = slots.get((e.kind, min(mapped, mapped[::-1])), [])
            if len(candidates) == 1:
                peer = candidates[0]
                matched[b, i].add(peer)
                matched[peer].add((b, i))
    return {
        k: next(iter(v))
        for k, v in matched.items()
        if len(v) == 1 and matched[next(iter(v))] == {k}
    }


def propagate(pattern, support, edit_graph, directed_edge, ratio):
    """Change only the matching directed gather in the edit graph, retaining all constraints."""
    mirrors = mirrored_edges(pattern, support)
    target = tuple(map(tuple, directed_edge))
    if any(e not in mirrors for e in target):
        return edit_graph, None
    peer = tuple(mirrors[e] for e in target)
    if peer == target:
        return edit_graph, None
    revised = deepcopy(edit_graph)
    matches = [
        c
        for c in revised.by_type("gather")
        if (tuple(c.args["a"]), tuple(c.args["b"])) == peer
    ]
    if len(matches) != 1:
        return edit_graph, None
    c = matches[0]
    old = c.args["r"]
    c.args["r"] = ratio
    return revised, {"peer": list(map(list, peer)), "old": old, "new": ratio}


def propagate_sleeve_cap(
    pattern, support, graph, directed_edge, ratio, include_mirrors
):
    """Use one ratio on the declared front and back gather interfaces of a sleeve cap."""
    target = tuple(map(tuple, directed_edge))
    half_names = {
        (f"{side}_sleeve_{half}", f"{side}_{half}torso"): (side, half)
        for side in ("left", "right")
        for half in ("f", "b")
    }
    role = half_names.get((target[0][0], target[1][0]))
    if role is None:
        return graph, None
    side, _ = role
    observed = defaultdict(list)
    group = set()
    halves = set()
    for c in graph.by_type("gather", "ease", "seam_equal"):
        a, b = tuple(c.args["a"]), tuple(c.args["b"])
        observed[a, b].append(c)
        for oriented in ((a, b), (b, a)):
            matched = half_names.get((oriented[0][0], oriented[1][0]))
            if matched and matched[0] == side:
                if c.type != "gather" or oriented != (a, b):
                    return graph, None
                group.add(oriented)
                halves.add(matched[1])
    if target not in group or halves != {"f", "b"}:
        return graph, None
    if include_mirrors:
        mirrors = mirrored_edges(pattern, support)
        for edge in tuple(group):
            if all(e in mirrors for e in edge):
                peer = tuple(mirrors[e] for e in edge)
                if len(observed[peer]) == 1 and observed[peer][0].type == "gather":
                    group.add(peer)
    if any(len(observed[e]) != 1 or observed[e[::-1]] for e in group):
        return graph, None
    revised = deepcopy(graph)
    edits = []
    for c in revised.by_type("gather"):
        edge = tuple(c.args["a"]), tuple(c.args["b"])
        if edge in group:
            edits.append(
                {"edge": list(map(list, edge)), "old": c.args["r"], "new": ratio}
            )
            c.args["r"] = ratio
    return revised, edits
