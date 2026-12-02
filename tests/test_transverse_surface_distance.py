import numpy as np
import pytest

pytest.importorskip("igl")
from scripts.sleeve_surface_distance import distance


def test_fold_preserves_tape_length_between_inserted_boundary_stations():
    flat = np.array([[0.0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]])
    folded = np.column_stack((flat, np.zeros(6)))
    folded[[2, 5], 0] = 1
    folded[[2, 5], 2] = 1
    faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    edges = [np.array([0, 3]), np.array([2, 5])]
    np.testing.assert_allclose(distance(flat, faces, edges, 0.25), [2, 2])
    np.testing.assert_allclose(distance(folded, faces, edges, 0.25), [2, np.sqrt(2)])


def test_shortest_path_cannot_cut_through_a_concave_sleeve_boundary():
    points = np.array([[0.0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    faces = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    edges = [np.array([1, 2]), np.array([4, 5])]
    length, chord = distance(points, faces, edges, 0.5)
    np.testing.assert_allclose([length, chord], [np.sqrt(5), np.sqrt(4.5)])
