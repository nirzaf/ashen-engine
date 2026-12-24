"""Checks for movie export. Run with ./run.sh test. Real encodes use the CPU only."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode

WIDTH, HEIGHT, FPS, FRAMES = 320, 180, 12, 30


def moving():
    """Frames in which every pixel changes."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    for i in range(FRAMES):
        yield np.dstack(((x + i*5) % 256, (y + i*3) % 256, (x + y + i*7) % 256)).astype(np.uint8)


def builds():
    """The bundled FFmpeg and the system's, if it is another one."""
    import imageio_ffmpeg
    return {str(Path(p).resolve()) for p in (imageio_ffmpeg.get_ffmpeg_exe(), shutil.which("ffmpeg", path=os.defpath))
            if p}


class Fresh(unittest.TestCase):
    """Every test gets its own folder and its own link folder, and leaves .build alone."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        for change in (patch.dict(os.environ), patch.object(encode, "BIN", self.folder / "linux-bin")):
            change.start()
            self.addCleanup(change.stop)
        for name in ("ASHEN_FFMPEG", "ASHEN_ENCODER"):
            os.environ.pop(name, None)
        self.forget()
        self.addCleanup(self.forget)

    def forget(self):
        encode.ffmpeg.cache_clear()


class RealMovies(Fresh):
    def test_every_ffmpeg_keeps_the_colour_tags(self):
        """FFmpeg 8 drops primaries and transfer that are only given as output options."""
        for exe in builds():
            os.environ["ASHEN_FFMPEG"] = exe
            self.forget()
            for codec, name, pixels in (("h264", "film.mp4", "yuv420p(tv, bt709, progressive)"),
                                        ("hevc", "film.mp4", "yuv420p(tv, bt709, progressive)"),
                                        ("prores", "film.mov", "yuv422p10le(bt709, progressive)")):
                with self.subTest(ffmpeg=exe, codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                    path = encode.write(Path(out) / name, moving(), FPS, WIDTH, HEIGHT, codec)
                    # Naming bt709 once means matrix, primaries and transfer all carry it.
                    shown = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path)],
                                           capture_output=True, text=True).stderr
                    # FFmpeg 8.1 displays the limited range of ProRes explicitly.
                    if codec == "prores":
                        shown = shown.replace("yuv422p10le(tv, ", "yuv422p10le(")
                    self.assertIn(pixels, shown)


class ProfessionalExport(Fresh):
    def setUp(self):
        super().setUp()
        self.exe = encode.ffmpeg()

    def decode(self, path, fmt="rgb48le"):
        result = subprocess.run([self.exe, "-nostdin", "-hide_banner", "-i", str(path),
                                 "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", fmt, "-"],
                                capture_output=True, check=True)
        return result.stderr.decode(), np.frombuffer(result.stdout, "<u2")

    def test_sdr_gradient_and_profiles(self):
        """A smooth 16-bit ramp should survive with more than 256 distinct luma codes."""
        width, height = 640, 64
        ramp = np.linspace(0, 65535, width, dtype=np.uint16)
        rgb = np.broadcast_to(ramp[None, :, None], (height, width, 3))
        for codec, profile in (("hevc", "Main 10"), ("prores", "Standard"), ("prores_hq", "HQ")):
            if codec not in encode.available_codecs():
                continue
            with self.subTest(codec=codec):
                plan = encode.encoding_plan(codec, width, height, 60)
                path = self.folder / (codec + (".mp4" if codec == "hevc" else ".mov"))
                encode.write(path, [rgb]*3, 60, width, height, codec, encoding=plan)
                info, plane = self.decode(path, plan["pixel_format"])
                self.assertIn(f"({profile})", info)
                self.assertIn(plan["pixel_format"], info)
                self.assertIn("bt709", info)
                y = plane[:height*width].reshape(height, width)[height//2]
                self.assertGreater(len(np.unique(y)), 300)
                np.testing.assert_allclose(y, 64 + 876*ramp.astype(float)/65535, atol=8)

    def test_precise_range_conversion_and_portable_fallback(self):
        rgb = np.zeros((64, 256, 3), np.uint16)
        rgb[:,128:] = 65535
        if "prores_hq" not in encode.available_codecs():
            self.skipTest("No ProRes encoder")
        for precise in {False, encode._has_zscale(self.exe)}:
            with self.subTest(zscale=precise), patch.object(encode, "_has_zscale", return_value=precise):
                plan = encode.encoding_plan("prores_hq", 256, 64, 24)
                self.assertEqual(plan["conversion"], "zscale" if precise else "swscale")
                path = self.folder / f"range-{precise}.mov"
                encode.write(path, [rgb], 24, 256, 64, "prores_hq", encoding=plan)
                info, data = self.decode(path, plan["pixel_format"])
                self.assertIn("bt709", info)
                np.testing.assert_allclose(data[[64,192]], [64,940], atol=1 if precise else 4)

    def test_pq_curve_colorimetry_and_delivery(self):
        # ST 2084 at 0, 100, 203 and 1000 nits. Bright values roll off towards 1000.
        rgb = np.repeat(np.array([0, 100/203, 1, 200], "f4")[None, :, None], 3, axis=2)
        pq = encode.pq_rgb(rgb)[0, :, 1].astype(float)/65535
        np.testing.assert_allclose(pq, [0, .508078, .580689, .751827], atol=.00003)
        if "hdr" not in encode.available_codecs():
            self.skipTest("No Main 10 encoder")
        red = np.full((64, 256, 3), (1, 0, 0), np.float16)
        path = self.folder / "hdr.mp4"
        encode.write(path, [red]*3, 24, 256, 64, "hdr")
        info, plane = self.decode(path, "yuv420p10le")
        self.assertIn("Main 10", info)
        self.assertIn("bt2020nc/bt2020/smpte2084", info)
        # A 203-nit linear Rec.709 red converted into BT.2020 before applying the PQ function.
        y, cb, cr = plane[100], plane[64*256+100], plane[64*256+64*64+100]
        np.testing.assert_allclose([y, cb, cr], [392, 438, 608], atol=4)

    def test_png_sequence_lossless_at_all_codes(self):
        ramp = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        rgb = np.stack((ramp, 65535-ramp, ramp.T), axis=2)
        path = self.folder / "frames"
        encode.write(path, [rgb, rgb[::-1]], 120, 256, 256, "png16")
        for i, frame in enumerate((rgb, rgb[::-1])):
            info, data = self.decode(path / f"{i:08d}.png")
            self.assertIn("rgb48be", info)
            np.testing.assert_array_equal(frame, data.reshape(frame.shape))
        with self.assertRaises(FileExistsError):
            encode.write(path, [rgb], 120, 256, 256, "png16")

    def test_limits_and_encoder_selection(self):
        for kwargs in (dict(crf=52), dict(bitrate=-1), dict(crf=19, bitrate=5000000), dict(encoder="unknown")):
            with self.assertRaises(ValueError):
                encode.encoding_plan("h264", 1920, 1080, 60, **kwargs)
        self.assertIn("10000000", encode.command("video.mp4", 60, 3840, 2160, bitrate=10000000))
        self.assertIn("-crf", encode.command("video.mp4", 120, 1920, 1080, crf=12))
        with patch.object(encode, "_supports", return_value=False):
            self.assertEqual(encode.available_codecs("nvenc"), {})
            with self.assertRaisesRegex(ValueError, "nvenc"):
                encode.encoding_plan("h264", 1920, 1080, 60, encoder="nvenc")
        for codec in ("hevc", "prores", "prores_hq", "hdr", "png16"):
            if codec not in encode.available_codecs():
                continue
            plan = encode.encoding_plan(codec, WIDTH, HEIGHT, FPS)
            with self.assertRaisesRegex(ValueError, "high precision"):
                encode.write(self.folder / "rgb8", moving(), FPS, WIDTH, HEIGHT, codec, encoding=plan)

    def test_interrupted_take_uses_complete_frames_only(self):
        def draw(t):
            k = round(t*60)
            draws.append(k)
            if fail and k == 3:
                raise RuntimeError("Interrupted")
            return lambda: np.full((64, 64, 3), k*10000, np.uint16)
        draws, fail = [], True
        draw.plan = {"codec": "h264", "encoding": encode.encoding_plan("h264", 64, 64, 60),
                     "checkpoint": "abcd"*16}
        draw.report = dict(shader="v1")
        movie = self.folder / "film.mp4"
        with patch.object(encode, "CHECKPOINTS", self.folder / "cache"):
            with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                encode.stream(movie, draw, 6, 60, 64, 64)
            self.assertFalse(movie.exists())
            self.assertEqual(len(list(encode.CHECKPOINTS.glob("*/*.npy"))), 3)
            folder = next(encode.CHECKPOINTS.iterdir())
            (folder / "00000001.npy").write_bytes(b"")  # empty after a hard shutdown
            with (folder / "00000002.npy").open("r+b") as f:
                f.truncate(140)  # valid header, missing almost all the frame
            np.save(folder / "00000003.npy", np.zeros((64, 64, 3), np.uint8))  # stale RGB8
            draws, fail = [], False
            encode.stream(movie, draw, 6, 60, 64, 64)
            self.assertEqual(draws, [1, 2, 3, 4, 5])
            self.assertEqual(draw.report["resumed_frames"], 1)
            self.assertEqual(list(encode.CHECKPOINTS.iterdir()), [])

    def test_resume_detects_damaged_and_misplaced_pixels(self):
        def draw(t):
            i = round(t * 24)
            calls.append(i)
            if interrupt and i == 6:
                raise RuntimeError("Interrupted")
            return lambda: np.full((32, 32, 3), 1000 + i, np.uint16)

        calls, interrupt = [], True
        draw.plan = {"codec": "png16", "checkpoint": "scene"}
        draw.report = {"shader": "v1"}
        dest = self.folder / "frames"
        with patch.object(encode, "CHECKPOINTS", self.folder / "cache"):
            with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                encode.stream(dest, draw, 7, 24, 32, 32)
            saved = sorted(encode.CHECKPOINTS.glob("*/*.npy"))
            self.assertEqual(len(saved), 6)
            # The shape, dtype and file length survive a pixel edit or a frame swap.
            pixels = np.load(saved[1], mmap_mode="r+")
            pixels[0, 0, 0] ^= 1
            pixels.flush()
            del pixels
            original = saved[2].read_bytes()
            saved[2].write_bytes(saved[3].read_bytes())
            saved[3].write_bytes(original)
            # A legacy frame has a complete payload without a checksum.
            np.save(saved[4], np.full((32, 32, 3), 1004, np.uint16))
            calls, interrupt = [], False
            encode.stream(dest, draw, 7, 24, 32, 32)
            self.assertEqual(calls, [1, 2, 3, 4, 6])
            self.assertEqual(draw.report["resumed_frames"], 2)
            self.assertFalse(list(encode.CHECKPOINTS.iterdir()))
            for i in range(7):
                _, data = self.decode(dest / f"{i:08d}.png")
                np.testing.assert_array_equal(data, 1000 + i)

    def test_resume_rejects_hdr_pixels_from_another_render(self):
        # Exercise both renderer formats independently of installed HDR codecs.
        def consume(path, frames, *args, **kwargs):
            return list(frames)

        for precision, dtype in (("linear FP16", np.float16), ("linear FP32", np.float32)):
            def draw(t):
                i = round(t * 24)
                if interrupted and i == 2:
                    raise RuntimeError("Interrupted")
                return lambda: np.full((8, 8, 3), level + i, dtype)[:, ::-1]

            draw.report = {"shader": "v1"}
            draw.plan = {"codec": "hdr", "output_precision": precision}
            cache = self.folder / precision
            with self.subTest(precision=precision), patch.object(encode, "CHECKPOINTS", cache), \
                    patch.object(encode, "write", consume):
                interrupted = True
                for level in (1, 2):
                    draw.plan["checkpoint"] = str(level)
                    with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                        encode.stream(self.folder / "film.mp4", draw, 3, 24, 8, 8)
                    if level == 1:
                        foreign = next(cache.glob("*/00000000.npy"))
                local = next(f for f in cache.glob("*/00000000.npy") if f != foreign)
                shutil.copyfile(foreign, local)
                interrupted = False
                frames = encode.stream(self.folder / "film.mp4", draw, 3, 24, 8, 8)
                self.assertEqual(draw.report["resumed_frames"], 1)
                self.assertEqual([frame[0, 0, 0] for frame in frames], [2, 3, 4])
                self.assertTrue(foreign.is_file())

    def test_120fps_audio_remux_keeps_frame_times(self):
        """Mux digital silence through the existing AAC path and check both playback clocks."""
        import media
        frame = np.zeros((64, 64, 3), np.uint16)
        path = encode.write(self.folder / "video.mp4", [frame]*120, 120, 64, 64)
        out = self.folder / "mux.mp4"
        media.join([path], out, np.zeros((48000, 2), np.float32))
        info, times, *_ = media.look(out)
        self.assertEqual((info["frames"], info["fps"], info["seconds"], info["sound"]), (120, 120, 1., True))
        np.testing.assert_allclose(times, np.arange(120)/120, atol=1e-8)
        # AAC's last block may carry padding. Verify the container's exact presentation end.
        raw = media.run(["-i", out, "-map", "0:a:0", "-c", "copy", "-f", "framecrc", "-"]).stdout
        packets = [list(map(int, row.split(b",")[2:4])) for row in raw.splitlines() if row.startswith(b"0,")]
        self.assertIn(b"#tb 0: 1/48000", raw)
        self.assertEqual(min(pts for pts, _ in packets if pts >= 0), 0)
        self.assertEqual(sum(packets[-1]), 48000)


if __name__ == "__main__":
    unittest.main()
