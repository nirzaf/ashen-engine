"""Swarm packing shared by Linux OpenGL and Warp."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class SwarmPacking(unittest.TestCase):
    def test_indexed_copies_across_batches(self):
        from studio import flatten
        from studio.swarm import Swarm, turns
        points = np.array([[0,0,0], [1,0,0], [1,0,1], [0,0,1]], "f4")
        order = np.array([0,1,2,0,2,3])
        mesh = SimpleNamespace(positions=points, normals=np.ones_like(points), corners=order,
                               surface=np.arange(24, dtype="f4").reshape(4, 6))
        places = np.arange(15).reshape(5, 3)
        spin = turns([0,1,0], np.arange(5)*.2)
        crowd = Swarm(mesh, places, spin, scale=[1,2,3], emission=np.arange(5))
        scene = SimpleNamespace(objects=[crowd])
        for optics in (False, True):
            expected, shadow = flatten.flatten(scene, local=True, optics=optics)
            np.testing.assert_array_equal(shadow, expected[:, :3])
            self.assertTrue(shadow.flags.c_contiguous)
            for size in (3, 13):
                # One mesh larger than the batch, then two copies and a tail.
                with self.subTest(optics=optics, size=size), patch.object(flatten, "BATCH", size):
                    rows, casters = flatten.flatten(scene, local=True, optics=optics)
                    np.testing.assert_array_equal(rows, expected)
                    np.testing.assert_array_equal(casters, shadow)
                    for copy in rows.reshape(5, 6, -1):
                        np.testing.assert_array_equal(copy[:, -3:], points[order])
                        np.testing.assert_array_equal(copy[:, 6:12], mesh.surface[order])

    def test_shared_matrices_keep_individual_translations_and_materials(self):
        from studio import flatten
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(71)
        mesh = SimpleNamespace(positions=rng.normal(size=(4, 3)), normals=rng.normal(size=(4, 3)),
                               corners=np.array([0, 1, 2, 0, 2, 3]))
        crowd = Swarm(mesh, rng.normal(size=(9, 3)), turns([1, 2, 3], .4), scale=[.4, 2, 3],
                      color=rng.random((9, 3)), emission=np.arange(9), tag=np.arange(9)+1)
        rows = crowd.records
        rows[:, 27] = np.arange(9)
        rows[:, 28:31] = rng.random((9, 3))
        # Three copies per batch. The next two batches differ only in one
        # normal matrix or one position matrix, respectively.
        rows[5, 12] *= -1
        rows[8, 0] *= -1
        scene = SimpleNamespace(objects=[crowd])
        for optics in (False, True):
            with patch.object(flatten, "BATCH", 6):
                single, shadow = flatten.flatten(scene, local=True, optics=optics)
            with patch.object(flatten, "BATCH", 18):
                packed, casters = flatten.flatten(scene, local=True, optics=optics)
            np.testing.assert_array_equal(packed, single)
            np.testing.assert_array_equal(casters, shadow)
            copies = packed.reshape(9, 6, -1)
            np.testing.assert_array_equal(copies[:, 0, 6:9], rows[:, 24:27])
            np.testing.assert_array_equal(copies[:, 0, 9:12], rows[:, 28:31])
            np.testing.assert_array_equal(copies[:, 0, 12:15], rows[:, 15:24:4])
            if optics:
                np.testing.assert_array_equal(copies[:, 0, 15], rows[:, 27])

    def test_shadow_selection_and_empty_swarms(self):
        from studio.flatten import flatten
        from studio.swarm import Swarm
        mesh = SimpleNamespace(positions=np.eye(3), normals=np.eye(3))
        empty = Swarm(mesh, [])
        visible = Swarm(mesh, [[1,2,3], [4,5,6]])
        skipped = Swarm(mesh, [[7,8,9]], shadow=False)
        for parts in ([empty], [skipped], [empty, skipped]):
            self.assertIsNone(flatten(SimpleNamespace(objects=parts))[1])
        scene = SimpleNamespace(objects=[skipped, empty, visible, skipped])
        rows, casters = flatten(scene)
        np.testing.assert_array_equal(casters, rows[3:9, :3])
        self.assertIsNone(flatten(scene, shadows=False)[1])

    def test_mixed_shadow_runs_and_normal_lengths(self):
        from studio.flatten import flatten
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(37)
        mesh = SimpleNamespace(positions=rng.normal(size=(9, 3)), normals=rng.normal(size=(9, 3)))
        crowd = Swarm(mesh, rng.normal(size=(7, 3)), turns([0,1,0], rng.random(7)),
                      scale=rng.uniform(.1, 3, (7, 3)))
        gap = Swarm(mesh, [[0,0,0]], shadow=False)
        tail = Swarm(mesh, [[1,2,3]])
        scene = SimpleNamespace(objects=[crowd, tail, gap, Swarm(mesh, []), tail])
        rows, casters = flatten(scene)
        self.assertTrue(casters.flags.c_contiguous)
        np.testing.assert_array_equal(casters, np.concatenate([rows[:72, :3], rows[81:, :3]]))
        matrices = crowd.records[:, 12:24].reshape(-1, 3, 4)[:, :, :3]
        expected = (mesh.normals @ matrices.transpose(0, 2, 1)).reshape(-1, 3).astype("f4")
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_array_equal(rows[:len(expected), 3:6], expected)

    def test_single_objects_on_both_sides_of_swarm(self):
        from studio.direct import Stage
        from studio.flatten import flatten
        stage = Stage(0, 1)
        stage.add("box", scale=(2,3,4))
        stage.add("box", scale=(.1,.3,.4))
        stage.swarm("box", [[0,0,0], [2,3,4]], scale=(1,1,2))
        stage.add("box", scale=(.2,.25,.3))
        rows, _ = flatten(stage.scene, optics=True)
        np.testing.assert_allclose(np.linalg.norm(rows[:, 3:6], axis=1), 1, atol=1e-6)

    def test_repeated_painted_parts_keep_transform_precision_and_order(self):
        from ashen_core.scene import Instance
        from studio import flatten
        from studio.scene import Surface
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(42)
        material = Surface("#54a6af", emission=.2, tag=17)
        mesh = SimpleNamespace(positions=rng.normal(size=(4,3)).astype("f4"),
                               normals=rng.normal(size=(4,3)).astype("f4"),
                               corners=np.array([0,1,2,2,3,0]), paint=object())
        items = []
        for i in range(15):
            turn = turns([1,2,3], i*.31) @ np.diag([.2, -1.2, 3])
            pos = rng.normal(size=3) + [128.000001,0,0]
            if i == 6:
                items.append(Swarm(mesh, [[0,1,2],[3,4,5]]))
            if i == 11:
                turn = turn.astype("f4")
            items.append(Instance(mesh, material if i != 9 else Surface("#ff4400"), pos, turn, i not in (3,4)))
        scene = SimpleNamespace(objects=items)
        with patch.object(flatten, "BATCH", 13):
            with patch.object(mesh, "paint", None):
                expected = flatten.flatten(scene, local=True, optics=True)
            with patch.object(flatten, "_copies", wraps=flatten._copies) as copies:
                actual = flatten.flatten(scene, local=True, optics=True)
                self.assertGreater(copies.call_count, 1)
            for left, right in zip(actual, expected):
                np.testing.assert_array_equal(left, right)
