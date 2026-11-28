"""Retarget a source triangulation to an edited pattern and restart from its drape."""

import hashlib
from pathlib import Path

import numpy as np
from pygarment.meshgen.boxmeshgen import BoxMesh
from trace_draped_seams import read_obj
from warp_panel_coordinates import remap


class EditedBoxMesh(BoxMesh):
    def __init__(self, target, resolution, source):
        super().__init__(str(target), resolution)
        self.source_mesh = BoxMesh(str(source), resolution)
        self.source_mesh.load()
        self.panel_quality = {}

    def gen_panel_meshes(self):
        old = self.source_mesh
        if (
            self.panelNames != old.panelNames
            or self.pattern["stitches"] != old.pattern["stitches"]
        ):
            raise ValueError(
                "Changing the stitch topology requires a different continuation"
            )
        for s, t in zip(old.stitches, self.stitches, strict=True):
            if (s.panel_1, s.edge_1, s.panel_2, s.edge_2, s.swap) != (
                t.panel_1,
                t.edge_1,
                t.panel_2,
                t.edge_2,
                t.swap,
            ):
                raise ValueError("Changed seam orientation")
            t.n_verts = s.n_verts
        for name in self.panelNames:
            p = old.panels[name]
            q = self.panels[name]
            xy = np.asarray(p.panel_vertices, float)
            dest = np.full_like(xy, np.nan)
            if self.pattern["panels"][name].get("translation") != old.pattern["panels"][
                name
            ].get("translation") or self.pattern["panels"][name].get(
                "rotation"
            ) != old.pattern["panels"][name].get("rotation"):
                raise ValueError("Panel placement changed")
            for e, f in zip(p.edges, q.edges, strict=True):
                if type(e.curve) != type(f.curve) or (e.stitch_ref is None) != (
                    f.stitch_ref is None
                ):
                    raise ValueError("Source and edited CAD edge types differ")
                f.n_edge_verts = e.n_edge_verts
                f.vertex_range = list(e.vertex_range)
                ids = np.asarray(f.vertex_range)
                a, b = f.endpoints
                points = np.asarray([a, *self._get_edge_in_verts(f), b])
                known = np.isfinite(dest[ids, 0])
                if not np.allclose(dest[ids][known], points[known], rtol=0, atol=1e-8):
                    raise ValueError("Two edges disagree on updated corner")
                dest[ids] = points
            boundary = np.flatnonzero(np.isfinite(dest[:, 0]))
            q.n_stitches = p.n_stitches
            q.panel_faces = np.asarray(p.panel_faces).copy()
            if np.allclose(xy[boundary], dest[boundary], atol=1e-10, rtol=0):
                moved = xy.copy()
            else:
                moved, quality = remap(xy, q.panel_faces, boundary, dest[boundary])
                self.panel_quality[name] = quality
            q.panel_vertices = list(moved)
            q.set_panel_norm()
            if not q.is_manifold():
                raise ValueError("Retargeted panel failed manifold check")

    def verify(self, source_box, source_final):
        rest, faces = read_obj(source_box)
        draped, draped_faces = read_obj(source_final)
        old = self.source_mesh
        if (
            not np.array_equal(old.faces, faces)
            or not np.array_equal(self.faces, faces)
            or not np.array_equal(draped_faces, faces)
            or len(draped) != len(rest)
            or not np.allclose(np.asarray(old.vertices) * 10, rest, rtol=0, atol=1e-6)
        ):
            raise ValueError(
                "Warm-start mesh differs from archived source connectivity or coordinates"
            )
        for name, p in old.panels.items():
            q = self.panels[name]
            if (
                not np.array_equal(p.panel_faces, q.panel_faces)
                or p.glob_offset != q.glob_offset
                or p.n_stitches != q.n_stitches
            ):
                raise ValueError("Material vertex or face identities changed")
        if old.verts_loc_glob != self.verts_loc_glob:
            raise ValueError("Welded material pairs changed")
        return draped / 10


def initialize(garment, warm):
    # Native save_frame writes state coordinates, including the native vertical body shift.
    xyz = np.asarray(warm, dtype=np.float32)
    for state in (garment.state_0, garment.state_1):
        if state.particle_q.shape[0] != len(xyz):
            raise ValueError("Archived particle count differs")
        state.particle_q.assign(xyz)
        state.particle_qd.zero_()
        state.clear_forces()
    garment.current_verts = garment.state_0.particle_q.numpy().copy()
    if not np.array_equal(garment.current_verts, xyz):
        raise ValueError("Native state failed to initialize")
    garment.last_verts = garment.current_verts.copy()


def signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
