"""Laying out a sculpture faster must give the same to the last bit."""
from copy import copy
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def sheet(z, half, cells, alive, rng, rough=.0006):
    """A rumpled square of triangles around the origin."""
    line = np.linspace(-half, half, cells+1, dtype="f4")
    x, y = np.meshgrid(line, line, indexing="ij")
    positions = np.stack([x, y, np.float32(z)+rng.normal(0, rough, x.shape).astype("f4")], -1).reshape(-1, 3).astype("f4")
    at = np.arange((cells+1)**2).reshape(cells+1, cells+1)
    a, b, c, d = at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]
    corners = np.stack([a, b, c, a, c, d], -1).reshape(-1).astype("u4")
    return SimpleNamespace(positions=positions, corners=corners, alive=alive)


def by_tree(eye, skins):
    """How far each point of an eye is from the skin around it, found the plain way with a tree."""
    from scipy.spatial import cKDTree
    from ashen_core.openness import FINE
    low, high = eye.min(0)-.004, eye.max(0)+.004
    near = []
    for skin in skins:
        close = ((skin.positions > low) & (skin.positions < high)).all(1)
        sides = skin.corners.reshape(-1, 3)
        near.append(FINE @ skin.positions[sides[close[sides].any(1)]])
    near = np.concatenate(near).reshape(-1, 3)
    if not len(near):
        return None
    away = cKDTree(near).query(eye, distance_upper_bound=.004)[0]
    return np.minimum(away, .004).astype("f4")


class Lids(unittest.TestCase):
    def scene(self, seed, shift=(0, 0, 0)):
        rng = np.random.default_rng(seed)
        eye = rng.normal(0, .006, (4000, 3)).astype("f4")+np.float32(shift)
        lid, cheek = sheet(.001, .02, 90, 9, rng), sheet(-.009, .03, 40, 9, rng, .003)
        for skin in (lid, cheek):
            skin.positions = skin.positions+np.float32(shift)
        meshes = SimpleNamespace(positions=eye, corners=np.arange(3, dtype="u4"), alive=10), lid, cheek
        item = lambda mesh: SimpleNamespace(mesh=mesh, transform=np.eye(3), position=np.zeros(3))
        return SimpleNamespace(objects=[item(m) for m in meshes]), eye, (lid, cheek)

    def test_the_same_as_a_tree_finds_without_one(self):
        from ashen_core.openness import lidded
        for seed, shift in ((1, (0, 0, 0)), (2, (.4, -1.3, 1.62)), (3, (-7.5, 12.25, 1.5))):
            scene, eye, skins = self.scene(seed, shift)
            expected = by_tree(eye, skins)
            self.assertTrue((expected < .0039).any() and (expected == np.float32(.004)).any())
            with mock.patch("scipy.spatial.cKDTree", side_effect=AssertionError("a tree for every pose is too slow")):
                got = lidded(scene).objects[0].mesh.open[1]
            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(got.tobytes(), expected.tobytes())

    def test_the_same_as_a_tree_to_the_last_bit_at_every_distance(self):
        """Eyes all through the reach of a skin with many fine faces, some of it just at the reach and some far past it."""
        from ashen_core.openness import lidded
        rng = np.random.default_rng(7)
        for shift in ((0, 0, 0), (3.25, -1.5, .875)):
            skin = sheet(0, .03, 300, 9, rng, .0005)
            eye = np.c_[rng.uniform(-.015, .015, (20000, 2)), rng.uniform(-.006, .006, 20000)].astype("f4")
            eye[:50, 2] = .004      # at the reach itself
            skin.positions, eye = skin.positions+np.float32(shift), eye+np.float32(shift)
            item = lambda mesh: SimpleNamespace(mesh=mesh, transform=np.eye(3), position=np.zeros(3))
            eyes = SimpleNamespace(positions=eye, corners=np.arange(3, dtype="u4"), alive=10)
            got = lidded(SimpleNamespace(objects=[item(eyes), item(skin)])).objects[0].mesh.open[1]
            self.assertEqual(got.tobytes(), by_tree(eye, (skin,)).tobytes())

    def test_what_is_kept_from_one_search_does_not_reach_the_next(self):
        """The search keeps its memory for the next one. More or fewer points than before, or another thread, give what a
        tree gives."""
        from concurrent.futures import ThreadPoolExecutor
        from ashen_core.openness import lidded

        def searched(size):
            rng = np.random.default_rng(size)
            skin = sheet(0, .02, size, 9, rng, .0005)
            eye = np.c_[rng.uniform(-.015, .015, (size*20, 2)), rng.uniform(-.006, .006, size*20)].astype("f4")
            item = lambda mesh: SimpleNamespace(mesh=mesh, transform=np.eye(3), position=np.zeros(3))
            eyes = SimpleNamespace(positions=eye, corners=np.arange(3, dtype="u4"), alive=10)
            got = lidded(SimpleNamespace(objects=[item(eyes), item(skin)])).objects[0].mesh.open[1]
            return got.tobytes(), by_tree(eye, (skin,)).tobytes()

        sizes = (200, 30, 120, 8, 250)
        for size in sizes:
            self.assertEqual(*searched(size), size)
        with ThreadPoolExecutor(3) as threads:
            for size, (got, expected) in zip(sizes*2, threads.map(searched, sizes*2)):
                self.assertEqual(got, expected, size)

    def test_an_eye_with_no_skin_nearby_is_left_as_it_is(self):
        from ashen_core.openness import lidded
        scene, eye, (lid, cheek) = self.scene(4)
        lid.positions, cheek.positions = lid.positions+np.float32(1), cheek.positions+np.float32(1)
        self.assertFalse(hasattr(lidded(scene).objects[0].mesh, "open"))

    def test_what_waits_for_the_next_search_has_one_ceiling_for_all_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        import ctypes as ct
        from ashen_core.openness import _away
        from studio import machine
        from studio.clay import _native
        kept = _native().ashen_kept
        kept.restype = ct.c_int64
        _, eye, skins = self.scene(4)
        with ThreadPoolExecutor(8) as threads:
            for most in (1 << 30, 1000):
                with mock.patch.object(machine, "share", lambda _: most):
                    alone = _away(eye, skins).tobytes()
                    first = kept()
                    self.assertEqual({a.tobytes() for a in threads.map(lambda _: _away(eye, skins), range(40))}, {alone})
                    self.assertEqual(kept(), first)              # eight threads leave no more behind than one
                    self.assertEqual(first > 0, most > 1000)

    def test_an_eye_without_an_end_is_refused_in_time(self):
        """The search for the size of a cell once went on for ever here. Python cannot stop native code, so a thread waits for it."""
        from ashen_core.openness import lidded
        scene, eye, _ = self.scene(5)
        eye[5, 0] = np.inf
        said = []

        def look():
            try:
                said.append(lidded(scene))
            except Exception as exc:
                said.append(exc)

        thread = Thread(target=look, daemon=True)
        thread.start()
        thread.join(20)
        self.assertFalse(thread.is_alive(), "still looking after 20 seconds")
        self.assertIsInstance(said[0], ValueError)
        self.assertRegex(str(said[0]), "not finite")


class Openness(unittest.TestCase):
    def test_it_is_gathered_while_the_rows_are_laid_out(self):
        """Each row gets how open its point is: hair in its finish, the rest beside its place at rest."""
        import ctypes as ct
        from studio.clay import _at, _native
        rng = np.random.default_rng(13)
        points, normals, rest = (rng.normal(0, 1, (900, 3)).astype("f4") for _ in range(3))
        surface, share = rng.random((900, 6)).astype("f4"), rng.random(900).astype("f4")
        corners, first = rng.integers(0, 900, 6000).astype("u4"), rng.permutation(6000)[:5000].astype("u4")
        place = np.zeros((3, 4), "f4")
        place[:, :3] = np.eye(3)
        row = rng.random(20).astype("f4")

        def laid(kind, given):
            out, still = np.empty((len(first), 20), "f4"), np.empty((len(first), 4), "f4")
            _native().ashen_spread(_at(points), _at(normals), _at(surface), _at(rest), _at(corners), _at(first), ct.c_int64(len(first)),
                                   _at(place), _at(place), _at(row), ct.c_int64(20), _at(out), _at(still), kind,
                                   None if given is None else _at(given))
            return out, still

        for kind in (9, 10, 11):
            out, still = laid(kind, None)
            (out[:, 9] if kind == 11 else still[:, 3])[:] = share[corners[first]]
            got, beside = laid(kind, share)
            self.assertEqual(got.tobytes(), out.tobytes())
            self.assertEqual(beside.tobytes(), still.tobytes())


class Laid(unittest.TestCase):
    """What stays the same from pose to pose is worked out once, and the rows are as if it were not."""
    @classmethod
    def setUpClass(cls):
        from test_sculpt import Sculpted
        Sculpted.setUpClass.__func__(cls)

    def scene(self, parts=None, copies=False):
        from studio.direct import Stage
        from ashen_core.deform import pose_scene
        from ashen_core.openness import opened
        from studio.swarm import Swarm
        from test_sculpt import BENT
        stage = Stage(1.3, 2)
        for name, mesh in (parts or self.made.at(1.3, pose=BENT)[0]).items():
            stage.add(mesh, name=name)
        if copies:
            turns = np.stack([np.eye(3), np.diag([-1., -1, 1])*1.5])
            stage.scene.objects.append(Swarm.of(stage.scene.objects[0], turns, np.array([[1., 0, 0], [0, 1, 0]])))
        opened(stage.scene)
        return pose_scene(stage.scene)

    def laid(self, scene, kept):
        from ashen_core.deform import Spread
        from studio.flatten import flatten
        kept.setdefault("sent", False)
        fill = Spread(scene, kept, lifelike=True, share=True)
        vertices = flatten(scene, False, True, optics=True, fill=fill)[0]
        return (vertices.copy(), fill.index.copy(), fill.still.copy(), list(fill.each),
                [None if o is None else np.array(o) for o in fill.orders])

    def same(self, got, scene):
        fresh = self.laid(scene, {})
        for a, b in zip(got[:3], fresh[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(got[3], fresh[3])
        for a, b in zip(got[4], fresh[4]):
            np.testing.assert_array_equal(a, b)

    def test_rows_are_shared_out_once(self):
        from studio.clay import _native
        library, calls = _native(), []
        share = library.ashen_share
        with mock.patch.object(library, "ashen_share", lambda *a: calls.append(1) or share(*a)):
            kept, scene = {}, self.scene(copies=True)
            first = self.laid(scene, kept)
            once = len(calls)
            self.assertGreater(once, 3)
            kept["sent"] = True
            again = self.laid(self.scene(copies=True), kept)
            self.assertEqual(len(calls), once)
            self.assertTrue(kept["sent"])              # nothing new has to go to the card
        for a, b in zip(first[:3], again[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        self.same(again, scene)

    def test_what_changes_is_shared_out_anew(self):
        parts = dict(self.made.at(1.3, pose={"neck": [0, 50, 0]})[0])
        parts["bare"] = bare = copy(self.made.meshes["skin"])
        bare.positions, bare.normals, bare.corners = bare.positions + np.float32([.12, 0, 0]), bare.normals.copy(), bare.corners.copy()
        kept = {}
        self.laid(self.scene(parts), kept)
        for change in (lambda: bare.normals.__setitem__(slice(None, None, 5), 0),        # some points lose their side
                       lambda: bare.corners.__setitem__(slice(None), np.roll(bare.corners, 300)),     # written over in place
                       lambda: bare.normals.__setitem__(slice(None), (0, 0, 1))):
            change()
            kept["sent"] = True
            got = self.laid(self.scene(parts), kept)
            self.assertFalse(kept["sent"])
            self.same(got, self.scene(parts))


class Lengths(unittest.TestCase):
    def test_many_normals_are_measured_on_several_threads(self):
        from studio import flatten
        normals = np.random.default_rng(5).normal(0, 3, (1_000_003, 15)).astype("f4")
        x, y, z = normals[:, 3:6].T
        expected = normals.copy()
        expected[:, 3:6] /= np.sqrt(x*x+y*y+z*z)[:, None]
        with mock.patch.object(flatten, "together", wraps=flatten.together) as shared:
            flatten._normalize(normals[:, 3:6])
        self.assertTrue(shared.called)
        self.assertEqual(normals.tobytes(), expected.tobytes())


class Bounds(unittest.TestCase):
    def test_large_scenes_are_measured_on_several_threads(self):
        from ashen_core import renderer
        rng = np.random.default_rng(7)
        sizes = [1_500_003, 36, 36, 3, 700_002] + [36]*2000 + [6]
        starts = np.cumsum(sizes) - sizes
        vertices = rng.normal(size=(sum(sizes), 16)).astype("f4")
        vertices[starts[4]+5, 1], vertices[starts[0]+900_000, 2] = np.nan, -40
        for layout in (starts, np.array([0])):
            with mock.patch.object(renderer, "together", wraps=renderer.together) as shared:
                low, high = renderer._bounds(vertices, layout)
            self.assertTrue(shared.called)
            for got, op in ((low, np.minimum), (high, np.maximum)):
                np.testing.assert_array_equal(got, op.reduceat(vertices[:, :3], layout))


if __name__ == "__main__":
    unittest.main()
