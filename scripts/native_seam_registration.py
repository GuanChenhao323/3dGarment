"""Apply known pairs of material marks during GarmentCode meshing, keeping seam IDs and CAD edges."""

import numpy as np
from pygarment.meshgen.boxmeshgen import BoxMesh


class RegisteredBoxMesh(BoxMesh):
    """Marks are normalized arclengths along both edges in native sewing order."""

    def __init__(self, spec, resolution, registrations):
        super().__init__(spec, resolution)
        self.registrations = registrations
        self.edge_fractions = {}

    def read_stitches(self):
        super().read_stitches()
        for index, marks in self.registrations.items():
            if type(index) is not int or not 0 <= index < len(self.stitches):
                raise ValueError("Mark must identify an existing native seam index")
            seam = self.stitches[index]
            left = self.panels[seam.panel_1].edges[seam.edge_1]
            right = self.panels[seam.panel_2].edges[seam.edge_2]
            counts = None
            if isinstance(marks, dict):
                counts = np.asarray(marks["intervals"])
                marks = marks["marks"]
            inside = np.asarray(marks, dtype=float)
            if inside.ndim != 2 or inside.shape[1] != 2 or not len(inside):
                raise ValueError("Expected paired interior arclength fractions")
            anchors = np.vstack(([0, 0], inside, [1, 1]))
            spans = np.diff(anchors, axis=0)
            if not np.isfinite(anchors).all() or np.any(spans <= 0):
                raise ValueError("Marks must increase strictly along both sewing edges")
            lengths = [left.curve.length(), right.curve.length()]
            if min(lengths) <= 0:
                raise ValueError("Cannot register a zero-length edge")
            # At least one interval per pair of marks, with spacing bounded on both sides.
            intervals = np.maximum(
                1,
                np.ceil(
                    (spans * lengths).max(axis=1) / self.mesh_resolution - 1e-10
                ).astype(int),
            )
            if counts is not None:
                if (
                    counts.shape != intervals.shape
                    or not np.issubdtype(counts.dtype, np.integer)
                    or np.any(counts < intervals)
                ):
                    raise ValueError(
                        "Prescribed interval counts must cover each span at native resolution"
                    )
                intervals = counts
            grid = np.vstack(
                [
                    np.linspace(a, b, int(n), endpoint=False)
                    for a, b, n in zip(
                        anchors[:-1], anchors[1:], intervals, strict=True
                    )
                ]
                + [anchors[-1:]]
            )
            self.edge_fractions[left] = 1.0 - grid[::-1, 0] if seam.swap else grid[:, 0]
            self.edge_fractions[right] = grid[:, 1]
            left.n_edge_verts = right.n_edge_verts = seam.n_verts = len(grid)

    def _get_edge_in_verts(self, edge, plot=False):
        if edge not in self.edge_fractions:
            return super()._get_edge_in_verts(edge, plot=plot)
        curve = edge.curve
        length = curve.length()
        interior = self.edge_fractions[edge][1:-1]
        points = [curve.point(curve.ilength(float(u) * length)) for u in interior]
        return [np.asarray([p.real, p.imag]) for p in points]
