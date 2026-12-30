"""What never changes about a part of a sculpture is read once from arrays nobody can write to, and the rows are the same."""
import ctypes as ct
import gc
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def fixed(array):
    array.setflags(write=False)
    return array


def figure(lips=False, frozen=True):
    """A few triangles of a sculpture. With lips, four points of it name two others that hold their mouth."""
    from studio.sculpt import Figure
    rng = np.random.default_rng(3)
    positions = rng.random((12, 3)).astype("f4")
    normals = np.array(np.tile(np.float32([0, 0, 1]), (12, 1)))       # its own array, not a view of another
    surface = np.array(np.tile(np.float32([.5, .4, .3, .5, 0, 0]), (12, 1)))
    if lips:
        surface[4:8] = [.8, .3, .3, -1, -2, -9.43]
    mesh = Figure(positions, normals, surface, np.arange(12, dtype="u4"))
    if frozen:
        for array in (mesh.positions, mesh.normals, mesh.surface, mesh.corners):
            fixed(array)
    return mesh


def rows(mesh):
    from studio.direct import Stage
    from studio.flatten import flatten
    stage = Stage(1.3, 2)
    stage.add(mesh, name="part")
    return flatten(stage.scene, False, optics=True)[0]


class OnceFor(unittest.TestCase):
    def test_what_a_surface_is_made_of_is_asked_once_for_a_part_at_rest(self):
        """Every pose asks of every part whether a material made it, and reading millions of points for that costs."""
        from studio.direct import Stage
        from ashen_core import renderer as linux
        r = linux.Renderer(64, 48, 256)
        self.addCleanup(r.close)
        mesh, calls = figure(), []
        baked = linux._baked
        with mock.patch.object(linux, "_baked", lambda surface: calls.append(1) or baked(surface)):
            for _ in range(3):
                stage = Stage(1.3, 2)
                stage.add(mesh, name="part")
                stage.scene._static_token = object()
                r._make_current()
                geometry = r._geometry(stage.scene, True, stage.view)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(geometry.matter)

    def counted(self, array):
        from studio.flatten import once_for
        calls = []

        def work(values):
            calls.append(1)
            return int(values.sum())

        return lambda: once_for(array, work), calls

    def test_worked_out_once_for_an_array_nobody_writes_to(self):
        ask, calls = self.counted(fixed(np.arange(5)))
        self.assertEqual([ask(), ask(), ask()], [10, 10, 10])
        self.assertEqual(len(calls), 1)

    def test_arrays_that_can_change_are_read_each_time(self):
        written = np.arange(5)
        view = written.view()
        fixed(view)                                 # read only here, but not underneath
        for array in (written, view):
            ask, calls = self.counted(array)
            written[:] = np.arange(5)
            self.assertEqual(ask(), 10)
            written[0] = 100
            self.assertEqual(ask(), 110)
            self.assertEqual(len(calls), 2)

    def test_an_array_kept_in_a_file_is_read_once(self):
        from studio.clay import read
        with tempfile.TemporaryDirectory() as folder:
            np.save(Path(folder)/"a.npy", np.arange(6).reshape(2, 3))
            ask, calls = self.counted(read(Path(folder)/"a.npy"))          # mapped to be read only
            self.assertEqual([ask(), ask()], [15, 15])
        self.assertEqual(len(calls), 1)

    def test_bytes_that_can_change_are_read_each_time(self):
        under = bytearray(np.arange(5, dtype="i8").tobytes())
        array = fixed(np.frombuffer(under, "i8"))
        ask, calls = self.counted(array)
        self.assertEqual(ask(), 10)
        under[0] = 100
        self.assertEqual(ask(), 110)

    def test_forgotten_with_its_array(self):
        from studio import flatten
        array = fixed(np.arange(5))
        flatten.once_for(array, np.sum)
        key = np.sum, id(array)
        self.assertIn(key, flatten._once)
        del array
        gc.collect()
        self.assertNotIn(key, flatten._once)


class Lips(unittest.TestCase):
    def test_a_part_without_lips_is_searched_once(self):
        from studio import head
        mesh = figure()
        with mock.patch.object(head, "moving_mouth", wraps=head.moving_mouth) as search:
            first, again = rows(mesh), rows(mesh)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(first.tobytes(), again.tobytes())
        self.assertEqual(first.tobytes(), rows(figure(frozen=False)).tobytes())

    def test_lips_open_the_same_each_time(self):
        from studio import head
        mesh = figure(lips=True)
        surface = mesh.surface.copy()
        with mock.patch.object(head, "moving_mouth", wraps=head.moving_mouth) as search:
            first, again = rows(mesh), rows(mesh)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(first.tobytes(), again.tobytes())
        self.assertEqual(first.tobytes(), rows(figure(lips=True, frozen=False)).tobytes())
        np.testing.assert_array_equal(mesh.surface, surface)
        mesh.positions.setflags(write=True)          # the pose moves the mouth, the lips stay the same points
        mesh.positions[0] += .5
        self.assertNotEqual(rows(mesh).tobytes(), first.tobytes())

    def test_a_part_that_gets_lips_opens_them(self):
        mesh = figure(frozen=False)
        rows(mesh)
        mesh.surface[:] = figure(lips=True).surface      # repainted in place
        self.assertEqual(rows(mesh).tobytes(), rows(figure(lips=True, frozen=False)).tobytes())


class Prints(unittest.TestCase):
    def reads(self, mesh):
        from ashen_core.deform import Spread
        from studio.clay import _native
        library, calls = _native(), []
        print_, sideless = library.ashen_print, library.ashen_sideless
        print_.restype = sideless.restype = ct.c_uint64

        def counted(function):
            def call(*args):
                calls.append(1)
                return function(*args)
            return call

        mesh.alive = 9
        item = SimpleNamespace(mesh=mesh, material=None)
        fill = Spread(SimpleNamespace(objects=[item]), {"index": np.zeros(12, "u4"), "sent": False}, share=True)
        with mock.patch.object(library, "ashen_print", counted(print_)), mock.patch.object(library, "ashen_sideless", counted(sideless)):
            key, first, order, count = fill._meet(mesh, len(mesh.corners))
        return (key, first.tobytes(), order.tobytes(), count), len(calls)

    def test_a_mesh_at_rest_is_read_once(self):
        mesh = figure()
        first, once = self.reads(mesh)
        again, more = self.reads(mesh)
        self.assertEqual((once, more), (2, 0))
        self.assertEqual(first, again)

    def test_a_mesh_that_is_written_over_is_read_each_time(self):
        mesh = figure(frozen=False)
        first, _ = self.reads(mesh)
        mesh.corners[:] = np.roll(mesh.corners, 3)
        again, more = self.reads(mesh)
        self.assertEqual(more, 2)
        self.assertNotEqual(first[0], again[0])


if __name__ == "__main__":
    unittest.main()
