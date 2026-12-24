"""Checks for the headless Linux backend. Run with ./run.sh test."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

LINUX = Path(__file__).resolve().parents[1]
ROOT = LINUX.parent
ORIGINAL = ROOT / "Ashen Core" / "src" / "ashen_core"


REFERENCE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import gl
gl.install()
import numpy as np
from ashen_core import Renderer
from ashen_core.examples import SCENES
with Renderer(320, 180) as r:
    np.save(sys.argv[3], r.render(*SCENES["meridian"](2.5)))
"""


def original_render(path):
    """Render with the untouched rc6 Core package in a separate interpreter."""
    import subprocess
    subprocess.run([sys.executable, "-I", "-B", "-c", REFERENCE, str(LINUX), str(ORIGINAL.parent), str(path)],
                   check=True)
    return np.load(path)


class Translation(unittest.TestCase):
    def test_metal_snippets(self):
        from studio.direct import metal_to_glsl
        text = metal_to_glsl("float3 bloom = 0; float2 q = in.position.xy; "
                             "float3 c = image.read(uint2(1,2)).rgb; half h = .5h; float4x4 m;")
        self.assertIn("vec3 bloom = vec3(0);", text)
        self.assertIn("vec2 q = fragIn.position.xy;", text)
        self.assertIn("imageRead(uvec2(1,2))", text)
        self.assertIn("float h = .5;", text)
        self.assertIn("mat4 m;", text)

    def test_glsl_hooks_win(self):
        from studio.direct import shader
        source = shader({"SKY": "sky = float3(1);", "GLSL_SKY": "sky = vec3(0.5);"})
        self.assertIn("sky = vec3(0.5);", source)
        self.assertNotIn("float3(1)", source)


class CoreRenderer(unittest.TestCase):
    def test_doctor(self):
        from ashen_core.cli import main
        self.assertEqual(main(["doctor"]), 0)

    def test_matches_original_renderer(self):
        """The Metal port and the original rc6 GLSL renderer agree on Meridian House."""
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        with Renderer(320, 180) as linux:
            ours = linux.render(*SCENES["meridian"](2.5)).astype(float)
        with tempfile.TemporaryDirectory() as folder:
            theirs = original_render(Path(folder) / "rc6.npy").astype(float)
        self.assertEqual(ours.shape, (180, 320, 3))
        self.assertLess(np.abs(ours - theirs).mean(), .5)

    def test_reflection_and_samples(self):
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        scene, camera = SCENES["meridian"](1.0)
        with Renderer(64, 36, 256, samples=1) as r:
            single = r.render(scene, camera)
        with Renderer(64, 36, 256, samples=4) as r:
            multi = r.render(scene, camera)
            self.assertEqual(r.device["backend"], "OpenGL")
        self.assertGreater(np.ptp(single), 32)
        self.assertLess(np.abs(single.astype(float) - multi).mean(), 12)


class Shots(unittest.TestCase):
    def test_observatory_hooks_compile_and_draw(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "observatory.py"))
        scene, camera = shot.frame(3.0)
        with Renderer(160, 90, 256, 1, source=shot.source) as r:
            rgb = r.render(scene, camera)
        luma = rgb @ [.2126, .7152, .0722]
        self.assertGreater(luma.std(), 10)
        self.assertGreater(np.percentile(luma, 95), 80)

    def test_swarm_matches_single_objects(self):
        """A swarm draws like the same copies added one by one, and hooks can read in.local."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        from studio.swarm import turns
        places = np.array([(-1.2, 0, .6), (0, .5, .9), (1.3, -.2, .5)])
        sizes, angles = np.array([(.5, .4, .6), (.7, .7, .3), (.3, .6, .5)]), np.radians([10, 75, 200])
        spin = turns(np.tile([0, 0, 1.], (3, 1)), angles)
        crowd, single = Stage(0, 1), Stage(0, 1)
        crowd.swarm("box", places, spin, sizes, "#cc7722", name="crowd", metallic=.3, emission=.1)
        for place, size, angle in zip(places, sizes, np.degrees(angles)):
            single.add("box", "#cc7722", place, size, (0, 0, angle), metallic=.3, emission=.1)
        for stage in (crowd, single):
            stage.camera((0, -5, 2), (0, 0, .5), 45)
            stage.water(0, 20)
        source = shader({"SURFACE": "rgb *= .5+.5*abs(in.local);"})
        for options in ({}, {"source": source}):
            with Renderer(160, 90, 256, 1, **options) as r:
                a, b = (r.render(s.scene, s.view).astype(int) for s in (crowd, single))
            self.assertGreater(a.std(), 10)
            self.assertLess(np.abs(a-b).mean(), .05)

    def test_move_hook_moves_only_its_tag(self):
        """Lifting tag 1 in the vertex shader matches lifting the object itself."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def stage(height):
            s = Stage(0, 1)
            s.camera((0, -5, 2), (0, 0, .5), 45)
            s.add("box", "#cc7722", (-.8, 0, height), .5, tag=1, shadow=False)
            s.add("box", "#2277cc", (.8, 0, .2), .5, tag=2, shadow=False)
            return s.scene, s.view
        source = shader({"MOVE": "if (tag == 1.f) at += float3(0, 0, .6f);"})
        with Renderer(160, 90, 256, 1) as r:
            low, high = (r.render(*stage(z)).astype(int) for z in (.2, .8))
        with Renderer(160, 90, 256, 1, source=source) as r:
            moved = r.render(*stage(.2)).astype(int)
        self.assertGreater(np.abs(high-low).mean(), 1)
        self.assertLess(np.abs(moved-high).mean(), .05)

    def test_hook_errors_point_at_the_line(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = undefinedThing;"})
        with self.assertRaises(RuntimeError) as caught:
            Renderer(8, 8, 8, 1, source=source)
        self.assertIn("undefinedThing", str(caught.exception))


class Studio(unittest.TestCase):
    def test_render_plan_does_not_write_a_take_or_revision(self):
        from unittest.mock import patch
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(render, "TAKES", root), patch.object(agent, "STORE", root / "scenes"):
                result = agent.run("render", args, backend=OpenGLStudio())
            self.assertEqual(list(root.iterdir()), [])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["plan"]["internal"], [3840, 2160])
        self.assertEqual(result["plan"]["fps"], 60)
        self.assertEqual(result["plan"]["codec"], "h264")

    def test_soundtrack_plan_and_local_only_clip_paths(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        args = {"scene": "start", "dry_run": True, "soundtrack": "ambient"}
        plan = agent.run("render", args, backend=backend)["plan"]
        self.assertIn("sound", plan)
        for action in ("render", "score", "sound"):
            self.assertNotIn("clips", agent.inputs(action, backend=backend)["properties"])
            self.assertIn("clips", agent.inputs(action, local=True, backend=backend)["properties"])
        args["clips"] = [{"file": "local.wav", "at": 0}]
        self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])

    def test_opengl_capabilities_and_mcp_options(self):
        import encode
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        caps = agent.run("capabilities", {}, backend=backend)
        self.assertEqual(caps["backend"], "OpenGL")
        self.assertEqual(caps["presets"], ["standard", "film", "quick", "high", "cinema", "master"])
        self.assertTrue(caps["cloth"])
        self.assertTrue(caps["bring"])
        self.assertTrue(caps["sculpt"])
        self.assertEqual(caps["scales"], ["native", "quality", "performance"])
        options = agent.inputs("render", backend=backend)["properties"]
        expected_codecs = ["h264", "prores", "hdr"] if encode.supports_hdr() else ["h264", "prores"]
        self.assertEqual(options["codec"]["enum"], expected_codecs)
        self.assertEqual(options["scale"]["enum"], ["native", "quality", "performance"])
        for option in ({"quality": "unknown"}, {"scale": "ultra"}):
            args = {"scene": "start", "dry_run": True, **option}
            self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])
        if not encode.supports_hdr():
            args = {"scene": "start", "dry_run": True, "codec": "hdr"}
            self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])


def lighting_stage():
    """A glossy floor meeting a wall, and a bright box resting on the floor. Box scales are half sizes."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.add("box", "#5b6068", (0, 0, -.1), (4, 4, .1), roughness=.04, metallic=0)
    stage.add("box", "#9aa3ad", (0, 1.5, 1.5), (4, .1, 1.5), roughness=.9)
    stage.add("box", "#ffb347", (0, .6, .4), (.4, .4, .4), emission=1.5, roughness=.5)
    stage.camera((0, -3, 1.2), (0, .6, .4), 50)
    return stage


class ScreenLighting(unittest.TestCase):
    """The high setting: film finish plus screen-space occlusion, reflections and bounce light."""

    def render(self, **options):
        from ashen_core import Renderer
        stage = lighting_stage()
        with Renderer(192, 108, 512, 1, **options) as r:
            pixels = r.render(stage.scene, stage.view).astype(float)
            device = r.device
            occlusion = None
            if hasattr(r, "occlusion"):
                raw = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192, 4)[::-1, :, 0]
                occlusion = raw / 255
        return pixels, device, occlusion

    def test_high_lighting_reports_screen_space(self):
        pixels, device, _ = self.render(lighting="gi", gi_samples=2, subframes=2)
        self.assertEqual(device["lighting_method"], "screen space")
        self.assertEqual(device["diffuse_rays"], 2)
        self.assertGreater(device["ray_pass_frames"], 0)
        self.assertGreater(pixels.std(), 10)

    def test_occlusion_darkens_where_box_meets_floor(self):
        _, _, ao = self.render(lighting="reflections")
        self.assertGreater(np.median(ao), .99)  # open floor and wall stay unshaded
        self.assertLess(ao.min(), .9)           # the box's footing is occluded

    def test_glossy_floor_reflects_the_box(self):
        film, _, _ = self.render(subframes=2)
        high, _, _ = self.render(lighting="reflections", subframes=2)
        below = (slice(80, 96), slice(80, 112))  # floor in front of the bright box
        self.assertGreater(high[below].mean(), film[below].mean() + 4)

    def test_hooks_keep_their_colour(self):
        from studio.direct import shader
        source = shader({"SURFACE": "if (in.tag == 0.0) rgb = float3(1, 0, 0);"})
        hooked, _, _ = self.render(lighting="gi", gi_samples=1, subframes=2, source=source)
        self.assertGreater(hooked[..., 0].mean() - hooked[..., 1].mean(), 60)

    def test_ray_traced_names_need_no_metal(self):
        from ashen_core import Renderer
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, lighting="path")
        with self.assertRaises(ValueError):
            Renderer(7, 8, 8, 1, hdr=True)
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, scale="ultra")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, bit_depth=12)

    def test_presets_resolve(self):
        import encode
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        plan, settings = backend.resolve({"quality": "quick"}, "render", "full", 1920, 1080, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["scale"]), ("gi", 2, "performance"))
        self.assertEqual(plan["internal"], [960, 540])
        plan, settings = backend.resolve({"quality": "high"}, "render", "hd", 1280, 720, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 4, 4))
        self.assertEqual(plan["lighting_method"], "screen space")
        self.assertEqual(settings["bit_depth"], 16)
        plan, settings = backend.resolve({"quality": "cinema"}, "render", "full", 1920, 1080, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 8, 8))
        plan, settings = backend.resolve({"quality": "master"}, "render", "full", 1920, 1080, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 16, 16))
        self.assertEqual(plan["codec"], "hdr" if encode.supports_hdr() else "prores")
        plan, settings = backend.resolve({"quality": "film"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual((settings["lighting"], settings["subframes"], settings["bit_depth"]), ("raster", 4, 8))
        plan, settings = backend.resolve({}, "render", "4k", 3840, 2160, 60, 60)
        self.assertEqual(plan["quality"], "film")
        plan, settings = backend.resolve({}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual(settings, {"lighting": "raster", "scale": "native", "exposure": 0, "samples": 1, "hdr": False, "bit_depth": 8})
        with self.assertRaises(Problem):
            backend.resolve({"gi_samples": 4}, "preview", "draft", 640, 360, 1, 60)

    def test_contact_shadow_darkens_near_object(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.add("box", "#606670", (0, 0, -.1), (4, 4, .1), roughness=.6)
        stage.add("box", "#ffb347", (0, .6, 0), (.5, .5, .6), roughness=.5)
        stage.light((0.0, 0.85, 0.35), power=2.0, ambient=0.3)
        stage.camera((0, -3, 1.2), (0, .6, .3), 50)
        with Renderer(192, 108, 512, 1, lighting="reflections") as r:
            r.render(stage.scene, stage.view)
            raw = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192, 4)[::-1]
            ao = raw[:, :, 0] / 255.0
            contact = raw[:, :, 1] / 255.0
        self.assertGreater(np.median(ao), .95)
        self.assertLess(contact.min(), .75)


class ProductionFeatures(unittest.TestCase):
    """Glass refraction, brushed metal, lamps, area lights, smoke, focus, hooks and caching."""

    def test_glass_refraction_and_brushed_metal(self):
        import json
        from ashen_core import Renderer
        from studio.scene import Shot
        data = json.loads((ROOT / "examples" / "glass.json").read_text())
        shot = Shot(data)
        scene, camera = shot.frame(1.0)
        with Renderer(256, 144, 512, 1, lighting="gi", gi_samples=4, subframes=2) as r:
            glass_img = r.render(scene, camera).astype(float)
            self.assertEqual(r.device["pixel_format"], "RGB8")
        # Compare against the same scene with the decanter made opaque.
        opaque_data = json.loads((ROOT / "examples" / "glass.json").read_text())
        opaque_data["materials"]["sea"]["transmission"] = 0.0
        opaque_scene, opaque_camera = Shot(opaque_data).frame(1.0)
        with Renderer(256, 144, 512, 1, lighting="gi", gi_samples=4, subframes=2) as r:
            opaque_img = r.render(opaque_scene, opaque_camera).astype(float)
        diff = np.abs(glass_img - opaque_img).mean()
        self.assertGreater(diff, 2.0)

    def test_lamps_and_area_light(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def make_stage(with_lamp=False, area_radius=0.0):
            s = Stage(0, 1)
            s.light((0, 0, 1), power=0.0, ambient=0.0, fog=0.0,
                    horizon=(0, 0, 0), zenith=(0, 0, 0),
                    area_position=(0.8, -0.5, 1.8), area_radius=area_radius)
            s.add("box", "#cccccc", (0, 0, -.1), (3, 3, .1), roughness=.6)
            s.add("sphere", "#eeeeee", (0, 0, .5), .5, roughness=.4)
            if with_lamp:
                s.lamp((-.6, -.8, 1.1), "#ffaa55", power=6.0, radius=.08)
            s.camera((0, -3.5, 1.3), (0, 0, .5), 45)
            return s.scene, s.view

        with Renderer(128, 72, 256, 1, subframes=2) as r:
            dark = r.render(*make_stage(with_lamp=False))
            lit = r.render(*make_stage(with_lamp=True))
        self.assertLess(dark.mean(), 2.0)
        self.assertGreater(lit.mean(), 15.0)

        # Area light moves shadow and highlights vs zero-power sun.
        s_area = Stage(0, 1)
        s_area.light((0, 0, 1), power=4.0, ambient=0.05, fog=0.0,
                     horizon=(0, 0, 0), zenith=(0, 0, 0),
                     area_position=(1.2, -0.8, 1.6), area_radius=0.25)
        s_area.add("box", "#cccccc", (0, 0, -.1), (3, 3, .1), roughness=.6)
        s_area.add("sphere", "#eeeeee", (0, 0, .5), .5, roughness=.4)
        s_area.camera((0, -3.5, 1.3), (0, 0, .5), 45)
        with Renderer(128, 72, 256, 1, subframes=2) as r:
            area_img = r.render(s_area.scene, s_area.view)
        self.assertGreater(area_img.std(), 10.0)

    def test_volumetric_smoke_renders(self):
        import json
        from ashen_core import Renderer
        from studio.flatten import flatten
        from studio.scene import Shot
        data = json.loads((ROOT / "examples" / "shallows.json").read_text())
        scene, camera = Shot(data).frame(0.6)
        verts_no_smoke, _ = flatten(scene, shadows=False, smoke=False)
        verts_smoke, _ = flatten(scene, shadows=False, smoke=True)
        self.assertGreater(len(verts_smoke), len(verts_no_smoke))
        with Renderer(160, 90, 512, 1, subframes=2) as r:
            img = r.render(scene, camera)
        self.assertGreater(img.std(), 10.0)

    def test_scene_focus_m_depth_of_field(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def stage(focus):
            s = Stage(0, 1)
            s.camera((0, -4.0, 1.2), (0, 0, .5), 40, focus=focus)
            s.add("box", "#ffffff", (-.7, -2.0, .5), (.25, .25, .5))
            s.add("box", "#cc4422", (.7, 2.5, .5), (.25, .25, .5))
            return s.scene, s.view
        with Renderer(160, 90, 256, 1, subframes=4, aperture=50) as r:
            near = r.render(*stage(2.0)).astype(float)
            far = r.render(*stage(6.5)).astype(float)
        self.assertGreater(np.abs(near - far).max(), 20.0)

    def test_material_hook_clear_and_mark(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        s = Stage(0, 1)
        s.camera((0, -4, 1), (0, 0, .5), 45)
        s.add("box", "#3366cc", (0, 0, .5), .6, tag=1)
        s.add("box", "#cccccc", (0, 2.5, .5), (2, .1, 2), tag=2)
        source = shader({
            "MATERIAL": "if (tag == 1.f) { clear = 0.3f; }",
            "SURFACE": "if (tag == 1.f) { mark = 1.f; }",
            "POST": "if (mark > .25f) color = float3(0, 1, 0);",
        })
        with Renderer(128, 72, 256, 1, subframes=2, source=source) as r:
            rgb = r.render(s.scene, s.view)
        green_dominant = (rgb[:, :, 1].astype(int) - rgb[:, :, 0].astype(int)) > 40
        self.assertGreater(green_dominant.sum(), 50)

    def test_static_geometry_caching(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 1.5), (0, 0, .5), 45)
        s.add("box", "#aa8844", (0, 0, .5), .5)
        s.scene._static_token = object()
        with Renderer(96, 54, 256, 1, subframes=4) as r:
            r.still(s.scene, s.view)()
            r.still(s.scene, s.view)()
            self.assertEqual(r.device["geometry_packs"], 1)
            self.assertGreaterEqual(r.device["geometry_reuses"], 1)

    def test_cloth_banner_renders(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "standard.py"))
        scene, camera = shot.frame(2.5)
        with Renderer(192, 108, 256, 1, subframes=2) as r:
            rgb = r.render(scene, camera)
            self.assertTrue(r.device["cloth"])
        self.assertEqual(rgb.shape, (108, 192, 3))
        self.assertGreater(rgb.std(), 10.0)

    def test_bring_fox_figure_renders(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def render_fox(t, do=()):
            s = Stage(t, 2.0)
            s.camera((0, -2.5, 0.55), (0, 0, 0.45), 32)
            s.bring("fox", (0, 0, 0), do=do)
            with Renderer(160, 120, 256, 1, subframes=2) as r:
                return r.render(s.scene, s.view).astype(float)
        still = render_fox(0.0)
        waved = render_fox(0.5, do="wave")
        self.assertGreater(still.std(), 8.0)
        self.assertGreater(np.abs(waved - still).mean(), 0.5)

    def test_sculpt_and_living_shaders(self):
        from ashen_core import Renderer
        from studio.clay import Clay, coat
        from studio.direct import Stage
        from studio.sculpt import Figure
        # Build a compact sculpted body with native ashen_clay (ball + plates).
        clay = Clay({"body": {"look": "skin", "color": "#c98f72", "strokes": [
            {"add": "ball", "at": [0, 0, 12], "size": [6, 5, 6]},
            {"add": "limb", "path": [[0, 0, 6, 3], [0, 0, 0, 2.5]], "soft": 1.5},
        ]}}, fine=0.6)
        p, q, s, i = clay.raw("body")
        body_mesh = coat(p, q, s, i)
        # Build a minimal mesh carrying every living surface kind: skin, lip, eye, hair, cloth.
        def quad(center, half, kind, color):
            cx, cy, cz = center
            pos = np.array([
                [cx - half, cy, cz - half], [cx + half, cy, cz - half], [cx + half, cy, cz + half],
                [cx - half, cy, cz - half], [cx + half, cy, cz + half], [cx - half, cy, cz + half],
            ], "f4")
            nrm = np.tile([0.0, -1.0, 0.0], (6, 1)).astype("f4")
            surf = np.zeros((6, 6), "f4")
            surf[:, :3] = color
            surf[:, 3] = [-0.5, 0.5, 0.5, -0.5, 0.5, -0.5]
            surf[:, 4] = [-0.5, -0.5, 0.5, -0.5, 0.5, 0.5] if kind != -11.0 else 0.004
            surf[:, 5] = kind
            return Figure(pos, nrm, surf, np.arange(6, dtype=np.uint32))

        st = Stage(0.0, 1.0)
        st.camera((0, -1.6, 0.16), (0, 0, 0.14), 38)
        st.add(body_mesh, "#ffffff", (0, 0.1, 0))
        st.add(quad((-0.24, 0, 0.14), 0.06, -9.3, (0.7, 0.25, 0.22)))   # lip
        st.add(quad((-0.08, 0, 0.14), 0.06, -10.0, (0.2, 0.45, 0.7)))   # eye
        st.add(quad((0.08, 0, 0.14), 0.06, -11.0, (0.25, 0.16, 0.1)))   # hair
        st.add(quad((0.24, 0, 0.14), 0.06, -12.0, (0.2, 0.35, 0.55)))   # cloth
        with Renderer(192, 128, 256, 1, lighting="gi", gi_samples=2, subframes=2) as r:
            rgb = r.render(st.scene, st.view)
            self.assertTrue(r.device["living_shaders"])
        self.assertEqual(rgb.shape, (128, 192, 3))
        self.assertGreater(rgb.std(), 10.0)

    def test_quick_preset_and_spatial_upscaling(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 1.5), (0, 0, .5), 45)
        s.add("box", "#cc8844", (0, 0, .5), .6)
        for scale, expected in (("performance", [160, 90]), ("quality", [240, 135])):
            with Renderer(320, 180, 256, 1, lighting="gi", gi_samples=2, scale=scale) as r:
                rgb = r.render(s.scene, s.view)
                self.assertEqual(rgb.shape, (180, 320, 3))
                self.assertEqual(r.device["internal_size"], expected)
                self.assertEqual(r.device["output_size"], [320, 180])
                self.assertEqual(r.device["scaler"], "Edge-adaptive spatial")
                self.assertGreater(rgb.std(), 8.0)

    def test_smooth_alpha_smoke_and_two_bounce_gi(self):
        import json
        from ashen_core import Renderer
        from studio.scene import Shot
        shallows = json.loads((ROOT / "examples" / "shallows.json").read_text())
        scene, camera = Shot(shallows).frame(0.6)
        with Renderer(192, 108, 256, 1, lighting="gi", gi_samples=2, subframes=1) as r:
            rgb = r.render(scene, camera)
            self.assertEqual(r.device["smoke_blending"], "alpha")
            self.assertGreater(rgb.std(), 10.0)

        glass = json.loads((ROOT / "examples" / "glass.json").read_text())
        g_scene, g_camera = Shot(glass).frame(1.0)
        with Renderer(192, 108, 256, 1, lighting="gi", gi_samples=8, subframes=2) as r:
            rgb = r.render(g_scene, g_camera)
            self.assertEqual(r.device["gi_bounces"], 2)
            self.assertGreater(rgb.std(), 10.0)


class Export(unittest.TestCase):
    def test_h264(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 40, np.uint8) for i in range(6))
            path = encode.write(Path(folder) / "film.mp4", frames, 30, 64, 36)
            self.assertGreater(path.stat().st_size, 0)

    def test_h264_16bit(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "film16.mp4", frames, 30, 64, 36, "h264")
            self.assertGreater(path.stat().st_size, 0)

    def test_prores_hq_16bit(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "film.mov", frames, 30, 64, 36, "prores")
            self.assertGreater(path.stat().st_size, 0)

    def test_hdr10_hevc_16bit(self):
        import encode
        if not encode.supports_hdr():
            self.skipTest("FFmpeg lacks 10-bit libx265")
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "hdr.mp4", frames, 30, 64, 36, "hdr")
            self.assertGreater(path.stat().st_size, 0)

class NvidiaEgl(unittest.TestCase):
    """An NVIDIA GPU whose EGL driver is not registered should get a clear hint, nothing else."""

    def test_hint_only_when_software_and_unregistered(self):
        from unittest import mock
        if str(LINUX) not in sys.path:
            sys.path.insert(0, str(LINUX))
        import gl
        with mock.patch.object(gl.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(gl.os.path, "exists", return_value=False), \
                mock.patch.object(gl.os.path, "isfile", side_effect=lambda p: p == gl.NVIDIA_EGL[0]):
            with mock.patch.object(gl.Path, "glob", side_effect=AssertionError("Fallback scan ran")):
                hint = gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)")
            self.assertIn("register-nvidia-egl.sh", hint)
            self.assertIn(gl.NVIDIA_EGL[0], hint)
            self.assertIsNone(gl.nvidia_egl_hint("NVIDIA L4/PCIe/SSE2"))
        with mock.patch.object(gl.shutil, "which", return_value=None):
            self.assertIsNone(gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)"))


if __name__ == "__main__":
    unittest.main()
