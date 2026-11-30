"""Distinguish authored waist gathers from extra panel width using a released drape's open boundary."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from bound_outline_correspondence import panel_bounds
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from register_cap_placement_prior import next_roster
from resolve_sleeve_from_drape import save
from sewable.core.pattern import load_garmentcode, panel_point_3d


def interfaces(pattern):
    result = {}
    for skirt, band in (("skirt_front", "wb_front"), ("skirt_back", "wb_back")):
        rows = [(s,t) for st in pattern.stitches for s,t in ((st.a, st.b), (st.b, st.a))
                if s[0] == skirt and t[0] == band]
        if len(rows) != 1:
            return None
        edge = pattern.edge(rows[0][0])
        if any(e.kind != "line" for e in pattern.panels[skirt].edges) or abs(edge.end[1]-edge.start[1]) > 1e-6:
            return None
        result[skirt] = rows[0]
    return result


def change_width(pattern, links, factor, mode="sides"):
    updated = pattern.copy()
    for name, (waist, _) in links.items():
        edge = pattern.edge(waist)
        center = (edge.start[0] + edge.end[0]) / 2
        panel = updated.panels[name]
        x = panel.vertices[:,0]
        if mode == "uniform":
            x[:] = center + factor * (x-center)
        else:
            indices = list(panel.endpoints[waist[1]]) if mode == "waist_only" else list(range(len(x)))
            x[indices] += np.sign(x[indices]-center) * edge.length() * (factor-1) / 2
        panel.sync_edges()
    return updated


def open_length(pattern, skirts_only=False):
    sewn = {s for st in pattern.stitches for s in (st.a, st.b)}
    return sum(e.length() for n,p in pattern.panels.items() if not skirts_only or n in ("skirt_front","skirt_back")
               for i,e in enumerate(p.edges) if (n,i) not in sewn)


def mesh_edges(mesh, weld_exact):
    vertices, faces = mesh
    if weld_exact:
        vertices, index = np.unique(vertices, axis=0, return_inverse=True)
        faces = index[faces]
    edges = np.sort(np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts==1]
    return vertices, boundary


def mesh_boundary(mesh, weld_exact=False):
    vertices,boundary = mesh_edges(mesh,weld_exact)
    return float(np.linalg.norm(vertices[boundary[:,0]] - vertices[boundary[:,1]], axis=1).sum()) if len(boundary) else None


def boundary_loops(mesh, *, with_geometry=False):
    vertices,boundary = mesh_edges(mesh,True)
    if not len(boundary):
        return []
    used,index = np.unique(boundary,return_inverse=True)
    edge = index.reshape(-1,2)
    graph = coo_matrix((np.ones(len(edge)),edge.T),shape=(len(used),len(used))).tocsr()
    _,labels = connected_components(graph,directed=False)
    lengths = np.linalg.norm(vertices[boundary[:,0]]-vertices[boundary[:,1]],axis=1)
    heights = vertices[boundary,1].mean(axis=1)
    degrees = np.bincount(edge.ravel(),minlength=len(used))
    loops = []
    for k in np.unique(labels):
        mask = labels[edge[:,0]]==k
        length = lengths[mask].sum()
        if length > 0:
            loop = {"length_mm": float(length), "height_mm": float(np.average(heights[mask],weights=lengths[mask])),
                    "simple": bool(np.all(degrees[labels==k]==2))}
            if with_geometry:
                loop["segments"] = vertices[boundary[mask]]
            loops.append(loop)
    return sorted(loops,key=lambda r:r["height_mm"])


def grade(spec, target, links, canonical=False):
    cut = load_garmentcode(spec)
    upper = max(v["upper_mm"] for v in panel_bounds(cut, target).values())
    local_upper = upper
    assembly = 0.
    if canonical:
        measured = cut.copy()
        for n,(s,_) in links.items():
            # Register only the translation of the local CAD origin, using the waist midpoint.
            a,b = cut.edge(s),target.edge(s)
            delta = (b.start+b.end-a.start-a.end)/2
            measured.panels[n].vertices += delta
            measured.panels[n].sync_edges()
            x,y = cut.panels[n],target.panels[n]
            assembly = max(assembly,max(np.linalg.norm(panel_point_3d(x,p)-panel_point_3d(y,q))
                                        for p,q in zip(x.vertices,y.vertices,strict=True)))
        upper = max(v["upper_mm"] for v in panel_bounds(measured,target).values())
    caps = {frozenset(pair) for pair in links.values()}
    guards = [s for s in target.stitches if frozenset((s.a,s.b)) not in caps and
              abs(target.edge(s.a).length()-target.edge(s.b).length()) <= 3.]
    lost = sum(abs(cut.edge(s.a).length()-cut.edge(s.b).length()) > 3. for s in guards)
    waist = max(abs(cut.edge(s).length()-target.edge(s).length()) for s,_ in links.values())
    result = {"outline_upper_mm": upper, "waist_error_mm": waist, "lost_joins": lost,
              "pass": bool(upper <= 3. and waist <= 3. and not lost)}
    if canonical:
        result.update(unregistered_mm=local_upper,skirt_rest_assembly_mm=assembly)
    return result


def case(gid, folder, canonical=False, local=False):
    sid = folder.name
    path = folder / (sid + "_specification.json")
    source = read(path)
    raw = load_garmentcode(source)
    links = interfaces(raw)
    release = folder / (sid + "_sim.ply")
    mesh = read_surface(release, 10)
    observed = mesh_boundary(mesh, canonical)
    loops = boundary_loops(mesh) if local else []
    target_edit = load_garmentcode(native_spec(gid, folder, None, skirt_multiplier=1.1))
    same = load_garmentcode(native_spec(gid, folder, None))
    rows = {}
    for condition, incoming in (("intact", source), ("damaged", native_edges(source, change_width(raw, links, 1.2))[0])):
        actual = load_garmentcode(incoming)
        cuts = {"keep": incoming, "undo": native_edges(incoming, change_width(actual, links, 1/1.2))[0]}
        lengths, hems, mismatch, actions = {}, {}, {}, {}
        for arm, spec in cuts.items():
            q = load_garmentcode(spec)
            lengths[arm] = open_length(q)
            hems[arm] = open_length(q,skirts_only=True)
            mismatch[arm] = sum(abs(q.edge(s).length()-q.edge(t).length()) for s,t in links.values())
            results = actions[arm] = {"repair": grade(spec, raw, links, canonical)}
            for mode in ("sides", "uniform", "waist_only"):
                edited = native_edges(spec, change_width(q, links, 1.1, mode))[0]
                results[mode] = grade(edited, target_edit, links, canonical)
        choices = {"keep": "keep", "nearest_equal": min(mismatch, key=mismatch.get),
                   "boundary": min(lengths, key=lambda arm: abs(lengths[arm]-observed)) if observed is not None else None,
                   "supplied": "keep" if condition == "intact" else "undo"}
        if local:
            choices.update(hem=None,calibrated_hem=None)
            if loops and loops[0]["simple"]:
                observed_hem = loops[0]["length_mm"]
                choices["hem"] = min(hems,key=lambda arm:abs(hems[arm]-observed_hem))
                paper_other = lengths["keep"] - hems["keep"]
                observed_other = observed - observed_hem
                if min(paper_other,observed_other) > 1e-6:
                    scale = observed_other / paper_other
                    choices["calibrated_hem"] = min(hems,key=lambda arm:abs(scale*hems[arm]-observed_hem))
        rows[condition] = {"actions": actions, "flat_boundary_mm": lengths, "choices": choices,
                           "skirt_boundary_mm": hems, "truth": choices["supplied"]}
    return {"id": gid, "source": digest(path), "release": digest(release), "observed_boundary_mm": observed,
            "raw_boundary_mm": mesh_boundary(mesh), "boundary_components": loops,
            "unchanged_redraft_mm": max(v["lower_mm"] for v in panel_bounds(raw, same).values()), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "source", "frozen", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--next-blocks",type=int,nargs="*",default=[],help="Append further frozen blocks in increasing order")
    parser.add_argument("--register-only",action="store_true",help="Record the eligibility roster without scoring surfaces")
    parser.add_argument("--canonical",action="store_true",help="Weld coincident release vertices and register the skirt waist midpoint for flat shape comparisons")
    parser.add_argument("--hem",action="store_true",help="Rank on the lowest observed boundary loop, optionally calibrating scale on all remaining openings")
    args = parser.parse_args()
    if args.hem and not args.canonical:
        parser.error("--hem requires --canonical")
    blocks = [args.block,*args.next_blocks]
    if sorted(set(blocks))!=blocks:
        parser.error("Rank blocks must be distinct and increasing")
    source = read(args.source)
    ids = [s.split(":")[0] for block in blocks for s in next_roster(source,args.frozen,block)]
    if len(ids) != 128*len(blocks) or len(set(ids)) != len(ids):
        raise ValueError("Expected disjoint ranked blocks of 128 designs")
    chosen = []
    unsupported_edit = []
    for gid in ids:
        folder = args.dataset.joinpath(*gid.split("__"))
        path = folder / (folder.name+"_design_params.yaml")
        design = yaml.safe_load(path.read_text())["design"]
        if (design["meta"]["bottom"]["v"] != "Skirt2" or not design["meta"]["wb"]["v"]
                or design["skirt"]["ruffle"]["v"] <= 1.):
            continue
        leaf = design["skirt"]["ruffle"]
        if not leaf["range"][0] <= leaf["v"] * 1.1 <= leaf["range"][1]:
            unsupported_edit.append(gid)
            continue
        raw = load_garmentcode(folder / (folder.name+"_specification.json"))
        if interfaces(raw):
            chosen.append(gid)
    save(args.out / "protocol.json", {"source": digest(Path(__file__)), "order": digest(args.frozen), "block": args.block, "blocks":blocks,
         "screened": len(ids), "ids": chosen, "out_of_range_edit": unsupported_edit, "canonical": args.canonical, "hem": args.hem,
         "eligibility": "declared gathered Skirt2 attached to waistband with two straight waist interfaces and line-only skirt sides; legal 10% increase",
         "conditions": "released original; extra bilateral 20% waist width shifted down both sides while holding flare constant",
         "observation": "sum of all topological boundary edge lengths on the same released mesh, unlabelled, matched body",
         "primary": "correct actions and both CAD tasks within 3mm with no guarded seam loss on both histories",
         "secondary": "uniform lateral scaling, waist vertices alone, or preserving flare during a further 10% edit; archive-to-redraft drift"})
    if args.register_only:
        raise SystemExit(0)
    donors = []
    for gid in chosen:
        dest = args.out / (gid.split("__")[-1] + ".json")
        if not dest.exists():
            save(dest, case(gid, args.dataset.joinpath(*gid.split("__")), args.canonical, args.hem))
        donors.append(read(dest))
    summary = {}
    for rule in ("keep", "nearest_equal", "boundary", "supplied", *(("hem","calibrated_hem") if args.hem else ())):
        scores = summary[rule] = {}
        for mode in ("sides", "uniform", "waist_only"):
            counts = []
            for donor in donors:
                good = []
                for row in donor["rows"].values():
                    choice = row["choices"][rule]
                    good.append(choice == row["truth"] and row["actions"][choice]["repair"]["pass"] and row["actions"][choice][mode]["pass"])
                counts.append(sum(good))
            scores[mode] = {"joint_queries": sum(counts), "all_conditions": counts.count(2)}
        scores["both_actions"] = sum(all(r["choices"][rule] == r["truth"] for r in d["rows"].values()) for d in donors)
    save(args.out / "summary.json", {"designs": len(donors), "methods": summary})
