"""Exercise the shared native solver through Studio's Linux entry point."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from studio import cloth


def ball(radius, n=12):
    """A closed ball. Its triangles run counterclockwise from outside."""
    around, down = np.arange(2*n)*np.pi/n, np.arange(1, n)*np.pi/n
    rings = np.stack([np.outer(np.sin(down), np.cos(around)), np.outer(np.sin(down), np.sin(around)),
                      np.outer(np.cos(down), np.ones(2*n))], -1).reshape(-1, 3)
    points = np.concatenate((rings, [[0, 0, 1], [0, 0, -1]]))*radius
    at = lambda ring, k: ring*2*n+k % (2*n)
    faces = [t for r in range(n-2) for k in range(2*n)
             for t in ((at(r, k), at(r+1, k), at(r+1, k+1)), (at(r, k), at(r+1, k+1), at(r, k+1)))]
    faces += [(len(rings), at(0, k), at(0, k+1)) for k in range(2*n)]
    faces += [(len(rings)+1, at(n-2, k+1), at(n-2, k)) for k in range(2*n)]
    return points, np.array(faces)


def crossings(p, faces):
    """How many edges of a sheet go through one of its triangles."""
    p = np.asarray(p, float)
    e = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), 1), axis=0)
    found = 0
    for f in faces:
        q = p[f]
        n = np.cross(q[1]-q[0], q[2]-q[0])
        a, b = (p[e[:, 0]]-q[0]) @ n, (p[e[:, 1]]-q[0]) @ n
        k = np.flatnonzero((a*b < 0) & ~np.isin(e, f).any(1))
        x = p[e[k, 0]]+(p[e[k, 1]]-p[e[k, 0]])*(a[k]/(a[k]-b[k]))[:, None]
        found += np.all([np.cross(q[(i+1) % 3]-q[i], x-q[i]) @ n > 0 for i in range(3)], axis=0).sum()
    return int(found)


class LinuxCloth(unittest.TestCase):
    def test_compiler_only_needed_on_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = cloth.LIBRARY.parents[1]
            with mock.patch.object(cloth, "LIBRARY", root / ".build/ashen.dylib"):
                self.assertEqual(cloth.linux_status()["status"], "source_unavailable")
            (root / "linux").symlink_to(source / "linux")
            (root / "mac").symlink_to(source / "mac")
            with mock.patch.object(cloth, "LIBRARY", root / ".build/ashen.dylib"):
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(cloth.linux_status()["status"], "compiler_required")
                    with self.assertRaisesRegex(RuntimeError, "C[+][+]17"):
                        cloth._linux_library()
                with mock.patch("shutil.which", return_value="/usr/bin/clang++"):
                    self.assertEqual(cloth.linux_status(), {"status": "build_on_use", "compiler": "clang++"})
                self.assertFalse((root / ".build").exists())
                library = cloth._linux_library()
                self.assertTrue(library.is_file())
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(cloth.linux_status()["status"], "cached")
                    self.assertEqual(cloth._linux_library(), library)

    def test_pins_wind_and_fabric(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        points, quads = cloth.sheet(1, 1, 7, 7)
        links, give = cloth.weave(points, quads)
        free = np.ones(len(points))
        free[:7] = 0
        fabric = cloth.Fabric(quads, len(points), rounds=1)
        panel = cloth.Cloth(points, links, faces=cloth.triangles(quads), freedom=free,
                            give=give, gust=0, weight=.005)
        pins = points + [.1, 0, 0]
        for i in range(24):
            pose = panel.step(i/60, 1/60, wind=(0, 4, 0), pins=pins)
        np.testing.assert_allclose(pose[:7], pins[:7], atol=1e-6)
        self.assertGreater(pose[-7:, 1].mean(), .1)
        lengths = np.linalg.norm(pose[links[:, 0]]-pose[links[:, 1]], axis=1)
        self.assertLess(np.max(abs(lengths - panel.rest)), .01)

        stage = Stage(0, 1)
        stage.camera((0,-2,-.5), (0,0,-.5), 45)
        stage.light((0,-1,1), ambient=.5, fog=0)
        stage.add(fabric.mesh(pose, (.9,.02,.01)))
        with Renderer(128, 96, 128, 1) as renderer:
            rgb = renderer.render(stage.scene, stage.view).astype(int)
        self.assertGreater(np.count_nonzero(rgb[:, :, 0] - rgb[:, :, 1] > 50), 300)

    def test_record_without_settling_uses_initial_pose(self):
        strand = cloth.Cloth([[0,0,1], [1,0,1]], [[0,1]], freedom=[0,0])
        def pins(t):
            return [[0,0,1+t], [1,0,1+t]]

        # Make an unwritten interpolation sample observable on every allocator.
        allocate = np.empty
        def empty(shape, *args, **kwargs):
            a = allocate(shape, *args, **kwargs)
            if a.shape == (5, 2, 3):
                a.fill(np.nan)
            return a

        with mock.patch.object(np, "empty", empty):
            pose = strand.record(1, rate=2, settle=0, pins=pins)
        np.testing.assert_allclose(pose(.25)[:, 2], 1.21875)
        np.testing.assert_array_equal(pose(1), pins(1))
        np.testing.assert_array_equal(pose(2), pins(1))

    def test_zero_duration_holds_both_sides(self):
        points = [[0,0,1], [1,0,1]]
        pose = cloth.Cloth(points, [[0,1]], freedom=[0,0]).record(0, settle=0)
        for t in (-1, 0, 1):
            np.testing.assert_array_equal(pose(t), points)

    def test_short_record_and_reused_pin_buffer(self):
        pins = np.array([[0,0,1], [1,0,1]], "f4")
        strand = cloth.Cloth(pins, [[0,1]], freedom=[0,0])
        times = []
        def move(t):
            times.append(t)
            pins[:, 2] = 1 + t
            return pins

        pose = strand.record(.01, rate=10, settle=0, pins=move)
        self.assertEqual(times, [0, .01])
        np.testing.assert_allclose(pose(.005)[:, 2], 1.005)
        np.testing.assert_array_equal(pose(.01), pins)
        pins[:, 2] = 1
        strand.step(0, .1, pins=pins)
        pins[:, 2] = 3
        np.testing.assert_array_equal(strand.pins[:, 2], 1)

    def test_changing_capsule_count(self):
        strand = cloth.Cloth([[.1,0,0], [2,0,.01]], [[0,1]], give=1)
        capsule = [0,0,-1,.5, 0,0,1,.5]
        bodies = np.array([[5,0,-1,.5, 5,0,1,.5]], "f4")
        strand.step(0, .01, bodies=bodies)
        bodies[0, 0] = 6
        self.assertEqual(strand.bodies[0, 0], 5)
        pose = strand.step(.01, .01, bodies=[bodies[0], capsule])
        self.assertGreaterEqual(pose[0, 0], .5)
        strand.step(.02, .01, bodies=[])
        strand.step(.03, .01, bodies=[capsule])
        with self.assertRaisesRegex(ValueError, "capsule"):
            strand.step(.04, .01, bodies=[[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "pin"):
            strand.step(.04, .01, pins=[[0, 0, 0]])

    def test_capsule_and_floor(self):
        strand = cloth.Cloth([[.1,0,0], [2,0,.01]], [[0,1]], give=1, floor=0)
        pose = strand.step(0, .1, bodies=[[0,0,-1,.5, 0,0,1,.5]])
        self.assertAlmostEqual(pose[0, 0], .5, places=4)
        self.assertEqual(pose[1, 2], 0)

    def falling(self, apart):
        """A strip that lands on its edge and folds up."""
        points, quads = cloth.sheet(.3, .5, 13, 21)
        points = points+[0, 0, .52]
        points[:, 1] = .004*np.sin(12*points[:, 2])
        links, give = cloth.weave(points, quads, bend=2e-5)
        faces = cloth.triangles(quads)
        strip = cloth.Cloth(points, links, faces=faces, give=give, weight=1e-4, floor=0, apart=apart)
        left = 0
        for i in range(60):
            strip.step(i/60, 1/60, wind=(0, .4, 0))
            left += strip.left
        return strip.p.copy(), faces, left

    def test_folds_never_pass_through_each_other(self):
        self.assertGreater(crossings(*self.falling(0)[:2]), 0)
        pose, faces, left = self.falling(.004)
        self.assertEqual(left, 0)
        self.assertEqual(crossings(pose, faces), 0)
        np.testing.assert_array_equal(pose, self.falling(.004)[0])

    def test_skin_moves_and_turns_under_a_sheet(self):
        body, skin = ball(.15)
        points, quads = cloth.sheet(.5, .5, 21, 21)
        points = points[:, [0, 2, 1]]+[0, .25, .17]
        links, give = cloth.weave(points, quads)
        faces = cloth.triangles(quads)
        sheet = cloth.Cloth(points, links, faces=faces, give=give, weight=1e-4, apart=.003, skin=skin, away=.004)
        with self.assertRaisesRegex(ValueError, "skin"):
            sheet.step(0, 1/60)
        for i in range(60):
            t = i/60
            c, s = np.cos(4*t), np.sin(4*t)
            now = body @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])+[.4*t*t, 0, 0]
            pose = sheet.step(t, 1/60, skin=now)
        # Triangles of the ball lie a little deeper than its corners.
        self.assertGreater(np.linalg.norm(pose-[.4*t*t, 0, 0], axis=1).min(), .15*np.cos(np.pi/12)+.0035)
        self.assertEqual(crossings(pose, faces), 0)
        with self.assertRaisesRegex(ValueError, "skin"):
            sheet.step(1, 1/60, skin=body[:-1])

    def test_a_fast_board_lifts_a_still_sheet(self):
        half = np.array([.15, .15, .01])
        board = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*half
        skin = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        points, quads = cloth.sheet(.5, .5, 26, 26)
        points = points[:, [0, 2, 1]]+[0, .25, .5]
        links, give = cloth.weave(points, quads)
        middle = (abs(points[:, :2]) < .1).all(1)
        for speed in (8, 12):
            for start in range(8):                                # where in a step they meet
                sheet = cloth.Cloth(points, links, faces=cloth.triangles(quads), give=give, weight=1e-4, skin=skin, away=.005)
                for i in range(6):
                    at = np.array([0, 0, .4+(i-start/8)*speed/60])
                    pose = sheet.step(i/60, 1/60, skin=board+at)
                    inside = (abs(pose-at) < half-.0005).all(1)
                    self.assertEqual(inside.sum(), 0, (speed, start, i))
                self.assertGreater(pose[middle, 2].min(), at[2], (speed, start))

    def test_a_crease_of_the_skin_pushes_out(self):
        # A particle between two walls that meet at 40 degrees sinks until both hold it.
        a = np.radians(20)
        x, z = .3*np.sin(a), .3*np.cos(a)
        wedge = np.array([[0, -1, 0], [0, 1, 0], [x, 1, z], [x, -1, z], [-x, 1, z], [-x, -1, z],
                          [.5, -1, z], [.5, 1, z], [-.5, -1, z], [-.5, 1, z], [.5, -1, -.3], [.5, 1, -.3], [-.5, -1, -.3], [-.5, 1, -.3]])
        quads = np.array([[0, 3, 2, 1], [0, 1, 4, 5], [3, 6, 7, 2], [5, 4, 9, 8], [6, 10, 11, 7], [8, 9, 13, 12], [10, 12, 13, 11]])
        ends = np.array([[0, 5, 8], [0, 8, 12], [0, 12, 10], [0, 10, 6], [0, 6, 3], [1, 9, 4], [1, 13, 9], [1, 11, 13], [1, 7, 11], [1, 2, 7]])
        skin = np.concatenate((cloth.triangles(quads), ends))
        corners = wedge[skin]
        self.assertGreater(np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])), 0)
        drop = cloth.Cloth([[.03, 0, .2], [.03, .5, .2]], [[0, 1]], skin=skin, away=.004)
        for i in range(120):
            pose = drop.step(i/60, 1/60, skin=wedge)
        off = pose[:, 2]*np.sin(a)-abs(pose[:, 0])*np.cos(a)
        np.testing.assert_allclose(off, .004, atol=6e-4)
        np.testing.assert_allclose(pose[:, 0], 0, atol=1e-3)

    def test_a_ribbed_hem_draws_in(self):
        points, quads = cloth.sheet(.4, .2, 21, 11)
        links, give = cloth.weave(points, quads)
        band = points[:, 2] < -.15
        give, snug = cloth.rib(links, give, band, snug=.8)
        free = (points[:, 2] < -.001)*1.
        panel = cloth.Cloth(points, links, faces=cloth.triangles(quads), freedom=free, give=give, snug=snug, weight=1e-3)
        for i in range(60):
            pose = panel.step(i/60, 1/60)
        self.assertLess(np.ptp(pose[-21:, 0]), .37)
        with self.assertRaisesRegex(ValueError, "faces"):
            cloth.Cloth(points, links, apart=.003)

    def test_a_skin_that_cannot_be_is_refused(self):
        body, skin = ball(.15)
        points, quads = cloth.sheet(.2, .2, 5, 5)
        links, give = cloth.weave(points, quads)
        make = lambda **more: cloth.Cloth(points+[0, 0, .4], links, faces=cloth.triangles(quads), give=give, **more)
        for wrong in (skin+1, np.where(skin == 0, 2**32-1, skin)):
            with self.assertRaisesRegex(ValueError, "count from 0"):
                make(skin=wrong).step(0, 1/60, skin=body)
        lost = body.copy()
        lost[3, 1] = np.nan
        for sheet, now, why in ((make(skin=skin), lost, "place"), (make(skin=skin), [], "count from 0"), (make(skin=skin), np.full_like(body, np.inf), "place")):
            with self.assertRaisesRegex(ValueError, why):
                sheet.step(0, 1/60, skin=now)
        for seconds in (0, -1/60, np.nan):
            with self.assertRaisesRegex(ValueError, "longer than nothing"):
                make(apart=.003).step(0, seconds)
        for more in (dict(apart=-1), dict(apart=np.nan), dict(apart=.003, away=np.inf)):
            with self.assertRaisesRegex(ValueError, "from 0 up"):
                make(**more)
        # No triangles are no skin, and a refused step leaves the sheet as it was.
        plain, empty, again = make(), make(skin=[]), make(skin=skin)
        with self.assertRaises(ValueError):
            again.step(0, 1/60, skin=lost)
        np.testing.assert_array_equal(plain.step(0, 1/60), empty.step(0, 1/60, skin=body))
        np.testing.assert_array_equal(again.step(0, 1/60, skin=body), make(skin=skin).step(0, 1/60, skin=body))
        # record() of no length still settles.
        self.assertTrue(np.isfinite(make(skin=skin, apart=.003).record(0, skin=body, settle=.1)(0)).all())
