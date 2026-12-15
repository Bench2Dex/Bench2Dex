"""Geometric regression for the two-key contact test, independent of Isaac Sim."""
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import torch
import trimesh
import warp as wp

with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "tacmap_sensor"), *sys.path]):
    from mesh_contact import raycast_pad_contact


def test_reverse_query_uses_first_target_instance():
    box = trimesh.creation.box(extents=(.01, .01, .01))
    mesh = wp.Mesh(wp.array(box.vertices, dtype=wp.vec3, device="cpu"),
                   wp.array(box.faces.flatten(), dtype=int, device="cpu"))
    # Duplicate shape IDs at different poses, as with the piano keys.
    meshes = wp.array(np.full((2, 2), mesh.id, dtype=np.uint64), dtype=wp.uint64, device="cpu")
    positions = torch.tensor([[[0., 0., 0.], [0., 0., .006]], [[0., 0., 0.], [0., 0., .02]]])
    orientations = torch.zeros((2, 2, 4))
    orientations[:, :, 0] = 1
    # First sample lies between disjoint keys. Second lies inside key 0;
    # key 1 would intercept the reverse ray before it reached key 0's far face.
    starts = torch.tensor([[[0., 0., .007]], [[0., 0., -.003]]])
    directions = torch.zeros_like(starts)
    directions[:, :, 2] = -1
    _, depth, target = raycast_pad_contact(meshes, torch.tensor([1, 0]), positions, orientations,
                                           starts, directions, .015, .5)
    assert target.tolist() == [[0], [0]]
    torch.testing.assert_close(depth, torch.tensor([[float("inf")], [.002]]))
