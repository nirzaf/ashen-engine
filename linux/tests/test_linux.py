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
        """Plain Core scenes keep the rc6 shading and shadow filter."""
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


class ShadowBatches(unittest.TestCase):
    def test_only_culled_casters_can_fill_gaps(self):
        from ashen_core.renderer import _runs
        sizes = np.array([3, 3, 3, 9, 3, 6, 3])
        starts = sizes.cumsum() - sizes
        visible = np.array([True, False, True, False, True, False, True])
        eligible = np.ones(7, bool)
        eligible[1] = False
        # The smallest gap is forbidden. Merge across the next smallest.
        self.assertEqual(_runs(visible, starts, sizes, 3, eligible), [(0, 3), (6, 3), (18, 12)])
        self.assertEqual(_runs(visible, starts, sizes, 1, eligible), [(0, 3), (6, 24)])
        self.assertEqual(_runs(visible, starts, sizes, 1, visible), _runs(visible, starts, sizes))

    def test_shadow_flags_survive_draw_order(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(order, lamp):
            s = Stage(0, 1)
            s.camera((0, -8, 5), (0, 0, .25), 38)
            s.light(direction=(.55, .35, 1), power=0 if lamp else 3, ambient=.12, fog=0, softness=0)
            if lamp:
                s.lamp((2, 1, 5), "#ffffff", power=30, radius=.02)
            s.add("box", "#ececec", (0, 0, -.1), (12, 10, .1))
            for j in order:
                pos = ((j % 15 - 7)*.5, (j // 15 - 3.5)*.65, 0)
                s.add("box", "#245387" if j % 2 else "#ec8032", pos, (.105, .105, .46), shadow=j % 2 == 0)
            return renderer.render(s.scene, s.view).astype(float)

        # Alternating casters and non-casters gives 60 ranges, above the batching target of 48.
        with Renderer(160, 90, 512, 1, subframes=2) as renderer:
            for lamp in (False, True):
                with self.subTest(lamp=lamp):
                    grouped = draw(sorted(range(120), key=lambda j: j % 2), lamp)
                    interleaved = draw(range(120), lamp)
                    self.assertLess(np.abs(grouped - interleaved).max(), 3)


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

    def test_material_hook_lamps_and_mark(self):
        """MATERIAL runs before the light, lamps reach a dark room and POST reads the mask."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def draw(hooks=None, power=0, **options):
            s = Stage(0, 1)
            s.camera((0, -5, 1), (0, 0, 1), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
            s.add("box", "#ffffff", (0, 1, 0), (4, .1, 3), tag=1)
            if power:
                s.lamp((0, -1, 1), "#ff8000", power)
            with Renderer(96, 54, 256, 1, source=shader(hooks) if hooks else None, **options) as r:
                return r.render(s.scene, s.view).astype(float)[27, 48]
        self.assertLess(draw().max(), 8)
        lit = draw(power=2)
        self.assertGreater(lit[0], lit[2]+40)
        for options in ({}, dict(subframes=2, bloom=0), dict(subframes=2, lighting="gi", gi_samples=1)):
            glow = draw({"MATERIAL": "if (tag == 1.f) { unlit = true; base = onScreen(float3(.2f, .5f, .1f), view); }"}, **options)
            self.assertLess(np.abs(glow-255*np.array([.2, .5, .1])**(1/2.2)).max(), 4)
            mask = draw({"SURFACE": "mark = 1.f;", "POST": "color = float3(mark, 1.f-image.read(xy).a, 0);"}, **options)
            self.assertLess(np.abs(mask-(255, 255, 0)).max(), 2)

    def test_focus_and_area_light_follow_the_scene(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(focus=None, radius=0, **options):
            s = Stage(0, 1)
            s.camera((0, -4, 1), (0, 0, 1), 40, focus=focus)
            s.light(area_position=(2, -2, 3), area_radius=radius, power=2)
            for k in range(9):
                s.add("box", "#ffffff" if k % 2 else "#202020", (.25*k-1, 0, 0), (.125, .1, 2))
            with Renderer(160, 90, 256, 1, **options) as r:
                return r.render(s.scene, s.view).astype(float)
        lens = dict(subframes=8, aperture=80)
        pinhole = draw(subframes=8)
        blur = lambda focus: np.abs(draw(focus, **lens)-pinhole).mean()
        self.assertLess(3*blur(3.9), blur(1.2))
        self.assertGreater(np.abs(draw()-draw(radius=.5)).mean(), 5)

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

    def test_quick_cli_scale_override(self):
        import contextlib
        import io
        import json
        from studio import agent
        from studio.opengl import OpenGLStudio
        args = ["render", "start", "--quality", "quick", "--scale", "quality", "--size", "320x180", "--dry-run"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = agent.main(args, backend=OpenGLStudio())
        self.assertEqual(status, 0, output.getvalue())
        plan = json.loads(output.getvalue())["plan"]
        self.assertEqual(plan["internal"], [240, 135])
        self.assertEqual(plan["output"], [320, 180])

    def test_opengl_capabilities_and_mcp_options(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        caps = agent.run("capabilities", {}, backend=backend)
        self.assertEqual(caps["backend"], "OpenGL")
        self.assertEqual(caps["presets"], ["draft", "standard", "film", "quick", "high", "cinema", "master"])
        options = agent.inputs("render", backend=backend)["properties"]
        self.assertEqual(set(options["codec"]["enum"]), {"h264", "hevc", "hdr", "prores", "prores_hq", "png16"})
        self.assertTrue(caps["cloth"] and caps["bring"] and caps["sculpt"])
        self.assertEqual(caps["scales"], ["native", "quality", "performance"])
        self.assertEqual(options["scale"]["enum"], caps["scales"])
        self.assertIn("encoder", options)
        self.assertNotIn("encoder",agent.inputs("preview", backend=backend)["properties"])
        self.assertNotIn("resume",options)
        for option in ({"quality": "high", "samples": 4}, {"codec": "hdr", "tone_map": "aces"},
                       {"ray_depth": 2}, {"scale": "ultra"}, {"quality": "unknown"}):
            args = {"scene": "start", "dry_run": True, **option}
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

    def test_extra_filter_preserves_silhouettes_and_flat_light(self):
        from studio.opengl import OpenGLStudio
        from studio import agent
        settings = dict(lighting="gi",gi_samples=1,subframes=2)
        raw, _, _ = self.render(**settings)
        filtered, device, _ = self.render(**settings, denoise=1)
        self.assertEqual(device["denoise"],1)
        self.assertGreater(np.abs(filtered-raw).max(),0)
        self.assertLess(abs(filtered.mean()-raw.mean()),2)
        # The orange box should stay distinct from the floor.
        self.assertGreater(filtered[48:72,84:108,0].mean(),filtered[76:96,20:44,0].mean())
        args = dict(scene="halo",quality="film",denoise=.4,dry_run=True)
        self.assertTrue(agent.tool_result("ashen_preview",args,backend=OpenGLStudio())["isError"])
        args.update(quality="high")
        self.assertEqual(agent.run("preview",args,backend=OpenGLStudio())["plan"]["denoise"],.4)

    def test_glossy_floor_reflects_the_box(self):
        film, _, _ = self.render(subframes=2)
        high, _, _ = self.render(lighting="reflections", subframes=2)
        below = (slice(80, 96), slice(80, 112))  # floor in front of the bright box
        self.assertGreater(high[below].mean(), film[below].mean() + 4)

    def test_hooks_work_on_the_finished_colour(self):
        """A replaced colour stays exact, a tint keeps the reflections and a glow adds to them."""
        from studio.direct import shader
        def draw(body, **options):
            return self.render(source=shader({"SURFACE": body}), **options)[0]
        flat = "rgb = float3(.7, .4, .2);"
        high = dict(lighting="gi", gi_samples=2)
        self.assertLessEqual(np.abs(draw(flat, **high)-draw(flat, exposure=1e-9)).max(), 1)
        plain, half = draw("", **high), draw("rgb *= .5;", **high)
        floor = (slice(80, 96), slice(80, 112))
        self.assertGreater(half[floor].std(), .3*plain[floor].std())
        self.assertLess(half[floor].mean(), .7*plain[floor].mean())

    def test_glass_shows_what_is_behind_it(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(wall):
            stage = Stage(0, 1)
            stage.camera((0, -4, 1), (0, 0, 1), 40)
            stage.add("box", wall, (0, 2, -2), (6, .1, 6), emission=1, shadow=False)
            stage.add("sphere", "#ffffff", (0, 0, 1), .6, roughness=.05, transmission=1)
            with Renderer(96, 54, 256, 1, lighting="gi", gi_samples=1, subframes=2) as r:
                return r.render(stage.scene, stage.view).astype(float)[27, 48]
        red, blue = draw("#ff2000"), draw("#0020ff")
        self.assertGreater(red[0]-red[2], 40)
        self.assertGreater(blue[2]-blue[0], 40)

    def test_ray_traced_names_need_no_metal(self):
        from ashen_core import Renderer
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, lighting="path")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, hdr=True, tone_map="aces")

        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, scale="ultra")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, bit_depth=12)

    def test_presets_resolve(self):
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        plan, settings = backend.resolve({"quality": "quick"}, "render", "full", 1920, 1080, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["scale"]), ("gi", 2, "performance"))
        self.assertEqual((plan["internal"], plan["output"]), ([960, 540], [1920, 1080]))
        plan, settings = backend.resolve({"quality": "high"}, "render", "hd", 1280, 720, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 4, 4))
        self.assertEqual(plan["lighting_method"], "screen space")
        self.assertEqual(settings["bit_depth"], 16)
        plan, settings = backend.resolve({"quality": "film"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual((settings["lighting"], settings["subframes"]), ("raster", 4))
        self.assertEqual(plan["quality"], backend.resolve({}, "preview", "draft", 640, 360, 1, 60)[0]["quality"])
        plan, settings = backend.resolve({"quality": "standard"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual(settings, {"lighting": "raster", "exposure": 0, "samples": 1})
        with self.assertRaises(Problem):
            backend.resolve({"gi_samples": 4}, "preview", "draft", 640, 360, 1, 60)


    def test_hooks_keep_their_colour(self):
        from studio.direct import shader
        source = shader({"SURFACE": "if (in.tag == 0.0) rgb = float3(1, 0, 0);"})
        hooked, _, _ = self.render(lighting="gi", gi_samples=1, subframes=2, source=source)
        self.assertGreater(hooked[..., 0].mean() - hooked[..., 1].mean(), 60)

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
        self.assertTrue(np.isfinite(rgb).all())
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


class Cinematic(unittest.TestCase):
    def test_preset_metadata(self):
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        for quality, lighting, subframes, rays in (("draft","raster",1,0), ("high","gi",4,4),
                                                   ("cinema","ray",4,8), ("master","ray",8,24)):
            plan, settings = backend.resolve(dict(quality=quality), "preview", "full", 1920,1080,1,60)
            self.assertEqual((plan["lighting"], plan["subframes"], plan["gi_samples"]), (lighting,subframes,rays))
            self.assertEqual(plan["effective_msaa"],1)
            self.assertEqual(settings["samples"],1)
        plan, _ = backend.resolve({}, "render", "4k",3840,2160,60,60)
        self.assertEqual((plan["quality"],plan["scene_samples"]),("film",240))
        self.assertEqual(plan["encoding"]["color_space"],"BT.709 SDR")

    def test_focus_changes_per_sample_and_respects_cuts(self):
        from studio.render import Drawing
        from studio.scene import Shot
        from studio.quality import resolve
        data = dict(version="1", duration=1, camera=dict(eye=[0,-3,1],target=[0,0,1],focus=2),
                    views=dict(next=dict(eye=[0,-5,1],target=[0,0,1],focus=4)),
                    cuts=[dict(at=.5,view="next")], tracks={"camera.focus":[[0,1],[.5,2]]},
                    materials={"paint":{"color":"#ffaa00"}},objects={"ball":{"shape":"sphere","material":"paint"}})
        shot = Shot(data)
        args = dict(quality="film", subframes=4, aperture=4, shutter=360, shadow_size=128)
        plan, settings = resolve(args, "render", "draft",96,64,24,24)
        with Drawing(shot,plan,settings,(96,64)) as draw:
            draw(.3)()
            earlier = draw.renderer.device["focus_samples_m"]
            self.assertEqual(len(set(earlier)),4)
            draw(.499)()
            self.assertLessEqual(max(draw.renderer.device["focus_samples_m"]),2)
            draw(.5)()
            self.assertEqual(draw.renderer.device["focus_samples_m"],[4]*4)
        with Drawing(shot,plan,dict(settings,focus=1.5),(96,64)) as draw:
            draw(.5)()
            self.assertEqual(draw.renderer.device["focus_samples_m"],[1.5]*4)
        from ashen_core.renderer import focus_distance
        scene, camera = shot.frame(.5)
        scene.focus_m = None
        self.assertEqual(focus_distance(None,scene,camera,camera.eye),5)
        scene.focus_m = 0
        with self.assertRaises(ValueError):
            focus_distance(None,scene,camera,camera.eye)

    def test_named_focus_opens_lens_and_resets_on_cut(self):
        from ashen_core import Renderer
        from studio.scene import Shot
        data = dict(version="1", duration=1, camera=dict(eye=[0,-3,1],target=[0,0,1],focus="ball"),
                    views=dict(wide=dict(eye=[0,-5,1],target=[0,0,1])),
                    cuts=[dict(at=.5,view="wide")], materials={"paint":{"color":"#ffaa00"}},
                    objects={"ball":{"shape":"sphere","material":"paint","position":[0,-1,1]}})
        shot = Shot(data)
        scene, camera = shot.frame(.25)
        self.assertGreater(scene.aperture_mm,0)
        self.assertAlmostEqual(scene.focus_m,2)
        with Renderer(96,64,128,1,subframes=2) as r:
            r.render(scene,camera)
            self.assertEqual(r.device["aperture_mm"],scene.aperture_mm)
            self.assertEqual(r.device["focus_samples_m"],[scene.focus_m]*2)
            r.render(*shot.frame(.5))
            self.assertEqual(r.device["focus_samples_m"],[])
            self.assertEqual(r.device["aperture_mm"],0)

    @staticmethod
    def _mask(mesh, uv):
        from studio.paint import Paint
        mesh.corners = None
        mesh.wrap = np.empty((len(uv), 3), 'f4')
        mesh.wrap[:, :2] = uv
        mesh.wrap.view('u1')[:, 8:] = 255
        image = np.full((5, 17, 4), 255, 'u1')
        image[:, :8, 3] = 0
        mesh.paint = Paint([image, None, None, None],
                           [1,1,1,1, .5,0,0,1, 0,0,0,1, 0,0,0,0])

    def test_ray_cutout_shadow(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.light(direction=(0,1.5,1), power=4, ambient=.04, fog=0)
        s.camera((0,-5,4), (0,0,0), 44)
        s.add("box", "#ffffff", (0,0,-.1), (10,10,.1))
        mesh = s.mesh([(-1,0,1),(1,0,1),(1,2,1),(-1,2,1)], [(0,1,2),(0,2,3)]).mesh
        # Negative U must repeat, even across the BVH's Morton sort.
        self._mask(mesh, mesh.positions[:, :2]/2 + (-.5, 0))
        with Renderer(160,90,256,1,lighting="ray",subframes=2,gi_samples=1) as r:
            frame = r.render(s.scene, s.view)
            self.assertGreater(frame[48:56,68:74].mean(), 190)
            self.assertLess(frame[48:56,86:92].mean(), 90)
            mesh.wrap.view('u1')[:, 11] = 0
            self.assertGreater(r.render(s.scene, s.view)[48:56,86:92].mean(), 190)

    def test_ray_cutout_storage(self):
        from types import SimpleNamespace
        from ashen_core.bvh import pack
        # Two instances share a single image whose tail crosses 2**16 texels.
        mesh = SimpleNamespace()
        self._mask(mesh, np.zeros((6, 2)))
        image = np.full((513, 513, 4), 255, 'u1')
        mesh.paint.pictures[0] = image
        g = SimpleNamespace(vertices=np.zeros((6, 16), 'f4'), sizes=np.array([3, 3]),
                            paint=np.array([0, 1]), paints=[mesh.paint]*2, extra=mesh.wrap)
        tree, nodes = pack(g, 2048)
        first = 2*nodes + 16 + (513*513 + 3)//4
        self.assertEqual(tree.shape[0], (first + 6 + 2047)//2048)
        data = tree.reshape(-1, 4)
        for i in range(2):
            at = 2*nodes + 8*i
            self.assertEqual(int(data[at, 3]) + 65536*int(data[at+1, 3]), first + 3*i)
        with self.assertRaisesRegex(ValueError, "BVH"):
            pack(g, 2048, budget=tree.nbytes-1)

    def test_ray_cutout_reflection(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.light(power=0, ambient=0, fog=0, horizon=(0,0,0), zenith=(0,0,0))
        s.camera((0,-3,1), (0,0,1), 40)
        s.add("box", "#ffffff", (0,1,0), (4,.1,3), metallic=1, roughness=.04)
        # Two emitters behind the eye. The near red one has a hole on the left.
        s.add("box", "#0012ff", (0,-6,-3), (12,.1,10), emission=2)
        mesh = s.mesh([(-6,-5,-4),(6,-5,-4),(6,-5,6),(-6,-5,6)],
                      [(0,2,1),(0,3,2)], "#ff1200", emission=2).mesh
        self._mask(mesh, mesh.positions[:, [0,2]]/(12,10) + (.5,.4))
        with Renderer(96,64,128,1,lighting="ray",subframes=2,gi_samples=1) as r:
            frame = r.render(s.scene, s.view).astype(int)
            self.assertGreater(frame[32,30,2] - frame[32,30,0], 100)
            self.assertGreater(frame[32,66,0] - frame[32,66,2], 100)

    def test_offscreen_emission_and_static_bvh(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        # The red panel is behind the eye and can only be visible in the mirror.
        def mirror(panel):
            s = Stage(0,1)
            s.light(power=0,ambient=0,fog=0,horizon=(0,0,0),zenith=(0,0,0))
            s.camera((0,-3,1),(0,0,1),40)
            s.add("box","#ffffff",(0,1,0),(4,.1,3),metallic=1,roughness=.04)
            s.add("box",panel,(0,-5,-3),(8,.1,10),emission=2)
            s.scene._static_token = object()
            return s

        s, control = mirror("#ff1200"), mirror("#0012ff")
        with Renderer(96,64,128,1,lighting="ray",subframes=2,gi_samples=1,bounces=2) as r:
            a = r.render(s.scene,s.view)
            b = r.render(s.scene,s.view)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(r.device["bvh_builds"],1)
            self.assertEqual(r.device["geometry_uploads"],1)
            self.assertGreater(int(a[32,48,0])-int(a[32,48,1]),100)
            blue = r.render(control.scene,control.view)
            self.assertGreater(int(blue[32,48,2])-int(blue[32,48,0]),100)
        with Renderer(96,64,128,1,lighting="gi",subframes=2,gi_samples=1) as r:
            # Screen space has the same environment for either off-camera panel.
            np.testing.assert_array_equal(r.render(s.scene,s.view),r.render(control.scene,control.view))

    def test_ray_miss_sees_sky_hook_and_glass_uses_one_material_share(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def sample(sky, transmission=None):
            s = Stage(0,1)
            s.light(power=0,ambient=0,fog=0,horizon=(0,0,0),zenith=(0,0,0))
            s.camera((0,-3,1),(0,0,1),40)
            if transmission is None:
                s.add("box","#ffffff",(0,1,0),(4,.1,3),metallic=1,roughness=.04)
            else:
                s.add("box","#ffffff",(0,1,0),(4,.1,3),transmission=transmission,roughness=.04)
                s.add("box","#ffffff",(0,2,0),(4,.1,3),emission=1)
            source = shader({"GLSL_SKY":"sky = vec3(" + sky + ");"})
            with Renderer(64,36,128,1,source=source,lighting="ray",hdr=True,gi_samples=1) as r:
                return r.render(s.scene,s.view)[18,32].astype(float)
        red = sample("1,0,0")
        blue = sample("0,0,1")
        self.assertGreater(red[0]-red[2],.5)
        self.assertGreater(blue[2]-blue[0],.5)
        full = sample("0",1)
        half = sample("0",.5)
        self.assertGreater(full.min(),.7)
        np.testing.assert_allclose(half/full, .5, atol=.04)

    def test_precision_and_budget(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0,1)
        s.camera((0,-4,1),(0,0,1),45)
        s.add("sphere","#ffeedd",(0,0,1),.4,emission=5)
        with Renderer(128,72,128,1,bit_depth=16,subframes=2,tone_map="aces") as r:
            full = r.render(s.scene,s.view)
            self.assertEqual(full.dtype,np.uint16)
            self.assertGreater(np.unique(full).size,256)
            self.assertTrue((full % 257 != 0).any())
        with Renderer(96,64,128,1,hdr=True) as r:
            hdr = r.render(s.scene,s.view)
            self.assertEqual(hdr.dtype,np.float16)
            self.assertGreater(hdr.max(),1)
            self.assertTrue(np.isfinite(hdr).all())
        with self.assertRaisesRegex(ValueError,"memory_mb"):
            Renderer(1920,1080,memory_mb=1)
        with self.assertRaisesRegex(ValueError,"samples"):
            Renderer(128,72,128,4,lighting="gi")

    def test_two_live_draws_keep_their_context(self):
        from ashen_core import Renderer
        from ashen_core.renderer import capabilities
        from studio.direct import shader
        from studio.film import _blend
        s = lighting_stage()
        def layer(color):
            source = shader({"GLSL_POST": "color = vec3(" + color + ");"})
            return Renderer(64,36,128,1,source=source,bit_depth=16,subframes=2)

        task = dict(layers=[dict(at=0,fade=None),dict(at=0,fade=(0,1))],dim=None)
        with layer("1,0,0") as first:
            red = first.render(s.scene,s.view)
            with layer("0,0,1") as second:
                blue = second.render(s.scene,s.view)
                capabilities()  # A plan can also create and release a context.
                draws = [lambda t: first.still(s.scene,s.view),
                         lambda t: second.submit([(s.scene,s.view)]*2,t)]
                mixed = _blend(draws,task,0,24,False)()
                np.testing.assert_allclose(mixed[12,24],[32768,0,32768],atol=2)
                np.testing.assert_array_equal(second.render(s.scene,s.view),blue)
            np.testing.assert_array_equal(first.render(s.scene,s.view),red)
        first.close()

    def test_sdr_fade_and_title_preserve_rgb16(self):
        from studio.film import _blend
        from studio.titles import _lay
        def draw(level):
            return lambda i: lambda: np.full((2,3,3),level,np.uint16)

        task = dict(layers=[dict(at=0,fade=None),dict(at=0,fade=(0,1))],dim=None)
        frame = _blend([draw(100),draw(60000)],task,0,24,False)()
        self.assertEqual(frame.dtype,np.uint16)
        np.testing.assert_array_equal(frame,30050)
        _lay(frame,np.array([[1,.5,0]],np.float32),0,0,(255,0,0),1)
        np.testing.assert_array_equal(frame[0,0],[65535,0,0])
        np.testing.assert_array_equal(frame[0,1],[47792,15025,15025])
        np.testing.assert_array_equal(frame[0,2],30050)

    def test_static_light_does_not_reseed(self):
        from ashen_core import Renderer
        s = lighting_stage()
        with Renderer(128,72,128,1,lighting="gi",gi_samples=3,subframes=2) as r:
            a = r.render(s.scene,s.view)
            s.scene.surface_time = .731
            b = r.render(s.scene,s.view)
            np.testing.assert_array_equal(a,b)


class Export(unittest.TestCase):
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
            path = encode.write(Path(folder) / "film.mov", frames, 30, 64, 36, "prores_hq")
            self.assertGreater(path.stat().st_size, 0)

    def test_hdr10_hevc_16bit(self):
        import encode
        if not encode.supports_hdr():
            self.skipTest("FFmpeg lacks 10-bit libx265")
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "hdr.mp4", frames, 30, 64, 36, "hdr")
            self.assertGreater(path.stat().st_size, 0)


    def test_h264_and_hevc(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            for codec in ("h264", "hevc"):
                frames = (np.full((36, 64, 3), i * 40, np.uint8) for i in range(6))
                path = encode.write(Path(folder) / f"{codec}.mp4", frames, 30, 64, 36, codec)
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
