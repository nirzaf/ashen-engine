"""Checks for movie export. Run with ./run.sh test. Real encodes use the CPU only."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode
import media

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


class InterruptedMovies(Fresh):
    def test_join_propagates_interrupted_input(self):
        source = self.folder / "shot.mp4"
        encode.write(source, [np.zeros((36, 64, 3), np.uint8)], 24, 64, 36)
        movie = self.folder / "whole.mp4"

        def broken():
            raise BrokenPipeError("input interrupted")
            yield

        # Bound the old deadlock where FFmpeg waited for stdin while
        # the parent waited for the end of its diagnostics.
        import signal
        def timeout(*_):
            raise TimeoutError("join stalled")
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.alarm(5)
        try:
            with self.assertRaisesRegex(BrokenPipeError, "input interrupted"):
                media.join([source], movie, sound=broken())
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.folder.glob(".media-*")))

    def test_draw_error_cannot_publish_a_partial_movie(self):
        def frames():
            yield next(moving())
            raise BrokenPipeError("draw interrupted")

        with self.assertRaisesRegex(BrokenPipeError, "draw interrupted"):
            encode.write(self.folder / "film.mp4", frames(), FPS, WIDTH, HEIGHT)
        self.assertFalse((self.folder / "film.mp4").exists())
        self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_encoder_closing_early_cannot_publish_even_on_clean_exit(self):
        # Leave a nonempty output but close the input before accepting the frames.
        script = "import sys; open(sys.argv[1], 'wb').write(b'partial')"
        def command(temp, *_):
            return [sys.executable, "-I", "-c", script, str(temp)]

        with patch.object(encode, "command", command), self.assertRaisesRegex(RuntimeError, "stopped accepting frames"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertFalse((self.folder / "film.mp4").exists())

    def test_large_diagnostic_before_input(self):
        # The alarm bounds this regression test if the two pipes ever deadlock again.
        script = """
import signal, sys
signal.alarm(5)
sys.stderr.write("x" * (2**21) + "encoder detail")
sys.stderr.flush()
signal.alarm(0)
sys.stdin.buffer.read()
sys.exit(1)
"""
        with patch.object(encode, "command", return_value=[sys.executable, "-I", "-c", script]):
            with self.assertRaisesRegex(RuntimeError, "encoder detail") as caught:
                encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertLess(len(str(caught.exception)), 9000)
        self.assertFalse((self.folder / "film.mp4").exists())


class FilmFades(unittest.TestCase):
    def test_film_shots_draw_at_any_speed(self):
        """A film samples each shot at its own rate over the shot's speed, a float. Every shot stopped on that before."""
        import json
        from studio.film import _Drawn
        scene = json.loads((ROOT/"examples"/"start.json").read_text())
        for speed in (1, .5, .7):
            with self.subTest(speed=speed):
                open_ = []
                try:
                    shot = _Drawn({"kind": "scene", "data": scene, "from": 0, "speed": speed, "look": {"quality": "standard"}},
                                  {"size": (64, 36), "fps": 24, "codec": "h264", "name": "draft"}, open_)
                    self.assertEqual(shot.fps, 24/speed)
                    self.assertEqual(shot.draw.plan["sampling_fps"], 24/speed)
                    image = np.asarray(shot(3)())
                    self.assertEqual(image.shape[:2], (36, 64))
                    self.assertGreater(float(image.std()), 1)
                finally:
                    for one in reversed(open_):
                        one.__exit__(None, None, None)

    def test_fades_keep_rounding_and_title_order(self):
        from studio import film
        # A partial last strip, a non-contiguous input and every RGB8 code.
        a = np.arange(211*331*3, dtype=np.uint8).reshape(211, 331, 3)
        b = a[::-1, ::-1]
        a.flags.writeable = b.flags.writeable = False
        word = dict(text="Light", size=.12, place="center", opacity=.75)
        for count in (1, 2):
            draws = [lambda i: lambda: a, lambda i: lambda: b][:count]
            layers = [dict(at=0, fade=None) for _ in draws]
            layers[-1]["fade"] = [0, 7]
            for i in (0, 3, 6):
                share = (i+1)/8
                for words in (False, True):
                    for dim in (None, [7, 9]):
                        task = dict(layers=layers, dim=dim, words=[dict(word, show=[0, 7, 0])] if words else [])
                        expected = a*np.float32(share)
                        if count == 2:
                            expected = a*np.float32(1-share)+b*np.float32(share)
                        if words:
                            expected = film.over(np.rint(expected).astype(np.uint8), [film.title(**word)])
                        expected = np.rint(expected*np.float32((6-i)/9 if dim else 1)).astype(np.uint8)
                        with self.subTest(count=count, frame=i, words=words, dim=dim):
                            actual = film._blend(draws, task, i, 24, False)()
                            self.assertEqual(actual.dtype, np.uint8)
                            self.assertTrue(actual.flags.c_contiguous)
                            np.testing.assert_array_equal(actual, expected)

    def test_crossfade_limits_float_workspace(self):
        import tracemalloc
        from studio import film
        a = np.zeros((1080, 1920, 3), np.uint8)
        task = dict(layers=[dict(at=0, fade=None), dict(at=0, fade=[0, 23])], dim=None)
        draw = film._blend([lambda i: lambda: a]*2, task, 7, 24, False)
        if tracemalloc.is_tracing():
            self.skipTest("A tracing session is already active")
        tracemalloc.start()
        try:
            result = draw()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2*result.nbytes)


class PacketIndex(unittest.TestCase):
    def test_metadata_keeps_final_presentation_duration_with_reordered_packets(self):
        # Two packets share the last presentation time. Neither is last in decode order.
        lines = [b"#media_type 0: video\n", b"#media_type 1: audio\n",
                 b"#tb 0: 1/1000\n", b"#dimensions 0: 64x36\n", b"#codec_id 0: h264\n",
                 b"0, 0, 120, 40, 1\n", b"0, 1, 0, 40, 1\n", b"1, 0, 500, 10, 1\n",
                 b"0, 2, 120, 10, 1\n", b"0, 3, 40, 80, 1\n"]
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                data = media._timestamps(iter(lines), indexed)
                found, times, clock, _ = media._index(*data, b"")
                self.assertEqual((found["frames"], found["fps"], clock), (4, 25, 1000))
                self.assertAlmostEqual(found["seconds"], .13)
                self.assertTrue(found["sound"])
                expected = [0, .04, .12, .12] if indexed else [0, .12]
                np.testing.assert_array_equal(times, expected)


class RealMovies(Fresh):
    def test_release_frame_before_drawing_the_next(self):
        def frames():
            for i in range(3):
                pixels = np.full((HEIGHT, WIDTH, 3), i * 80, np.uint8)
                previous = weakref.ref(pixels)
                yield pixels
                del pixels
                self.assertIsNone(previous(), "writer retained the previous frame")

        encode.write(self.folder / "film.mp4", frames(), FPS, WIDTH, HEIGHT)

    def test_film_reads_only_the_center_crop(self):
        from studio.film import _Drawn
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        # Both a horizontal and a vertical crop, with odd starting offsets.
        full = list(media.frames(movie, 128, 72, rgb16=True))  # Linux films cut in 16 bits
        for size, x, y in (((70, 72), 29, 0), ((128, 38), 0, 17)):
            w, h = size
            shot = _Drawn({"kind": "movie", "file": movie, "from": 0},
                          {"size": size, "fps": FPS*2}, [])
            with self.subTest(size=size), patch.object(media, "look", wraps=media.look) as look:
                try:
                    for i in range(6):
                        image = shot(i)()
                        np.testing.assert_array_equal(image, full[i//2][y:y+h, x:x+w])
                        self.assertTrue(image.flags.c_contiguous)
                        image[:] = 0  # The next request can repeat this frame.
                    self.assertEqual(look.call_count, 1)
                finally:
                    shot.frames.close()

    def test_film_hands_off_the_decode_buffer_after_the_last_repeat(self):
        from studio.film import _Drawn
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        shot = _Drawn({"kind": "movie", "file": movie, "from": 0},
                      {"size": (WIDTH, HEIGHT), "fps": FPS*2}, [])
        buffers = []
        empty = np.empty

        def allocate(*args, **kwargs):
            array = empty(*args, **kwargs)
            if array.shape == (HEIGHT, WIDTH, 3):
                buffers.append(array)
            return array

        with patch.object(media.np, "empty", allocate):
            first = shot(0)()
            self.addCleanup(shot.frames.close)
            original = first.copy()
            first[:] = 0
            second = shot(1)()
            self.assertIs(second, buffers[-1])
            np.testing.assert_array_equal(second, original)
            shot(2)()[:] = 0
            np.testing.assert_array_equal(second, original)

    def test_decode_keeps_frames_independent_and_rejects_short_reads(self):
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        info, times = media.frame_index(movie)
        for gray in (False, True):
            with self.subTest(gray=gray):
                # A stale index asks for one frame beyond the end of the pipe.
                index = info, np.append(times, info["seconds"])
                frames = media.frames(movie, 64, 36, gray=gray, index=index)
                self.addCleanup(frames.close)
                first = next(frames)
                original = first.copy()
                for _ in range(len(times)-1):
                    next(frames)[:] = 0
                np.testing.assert_array_equal(first, original)
                with self.assertRaisesRegex(RuntimeError, "could not decode"):
                    next(frames)

    def test_variable_rate_seeks_follow_presentation_times(self):
        from studio.pictures import Reel
        encode.ffmpeg()
        frames = np.repeat(np.arange(1, 49, dtype=np.uint8)*5, 64*36*3)
        movie = self.folder / "variable.mp4"
        # First and last timestamps imply 24 fps, but the last 24 frames
        # are 1/120 s apart, including the final frame's duration.
        media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", 120,
                   "-i", "pipe:0", "-vf", "setpts='if(lt(N,23),N*9,188+N)'",
                   "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", 0, "-video_track_timescale", 120, movie],
                  input=frames.tobytes())
        info, times, *_ = media.look(movie)
        self.assertEqual(media.info(movie), info)
        self.assertEqual(info["frames"], 48)
        with self.subTest(check="duration"):
            self.assertAlmostEqual(info["seconds"], 236/120)
        indices = [0, 44, 45, 45, 39, 40, 9, 47, 24, 25, 46, 43, 42]
        full_rgb = np.array(list(media.frames(movie, 64, 36)))
        for gray in (False, True):
            with self.subTest(gray=gray):
                full = np.array(list(media.frames(movie, 64, 36, gray=True))) if gray else full_rgb
                # Include times inside frames, backwards seeks and repeated reads.
                selected = list(media.frames(movie, 64, 36, at=times[indices]+.002, gray=gray))
                np.testing.assert_array_equal(selected, full[indices])
                planned = media.frames(movie, 64, 36, at=iter(times[indices]+.002), gray=gray, lookahead=True)
                np.testing.assert_array_equal(list(planned), full[indices])

        with patch.object(media, "look", wraps=media.look) as look:
            reel = Reel(movie)
            self.addCleanup(reel.frames.close)
            for k in indices:
                np.testing.assert_array_equal(reel.at(times[k]+.002), full_rgb[k])
            self.assertIs(reel.at(times[42]+.002), reel.at(times[42]+.003))
            np.testing.assert_array_equal(reel.at(info["seconds"]+.002), full_rgb[0])
            self.assertEqual(look.call_count, 1)

    def test_matroska_index_keeps_b_frames_after_a_cut(self):
        encode.ffmpeg()
        data = np.repeat(np.arange(1, 25, dtype=np.uint8)*9, 64*64*3)
        for b in (0, 3):
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-framerate", 24,
                       "-i", "pipe:0", "-c:v", "libx265", "-pix_fmt", "yuv420p", "-x265-params",
                       f"pools=1:bframes={b}:b-adapt=0:scenecut=0:repeat-headers=1",
                       "-tag:v", "hev1", self.folder / f"{b}.mov"], input=data.tobytes())
        # The first clip plays in decode order, the second does not.
        reel = self.folder / "clips.txt"
        reel.write_text("file 0.mov\nfile 3.mov\n")
        movie = self.folder / "cut.mkv"
        media.run(["-f", "concat", "-i", reel, "-c", "copy", movie])
        times = np.arange(48)/24
        np.testing.assert_allclose(media.look(movie)[1], times, atol=.0005, rtol=0)
        full = list(media.frames(movie, 64, 64))
        selected = list(media.frames(movie, 64, 64, at=times[25:29]+.001))
        np.testing.assert_array_equal(selected, full[25:29])

        # One tick per frame leaves no room to use packet numbers as DTS.
        coarse = self.folder / "coarse.mp4"
        media.run(["-i", self.folder / "3.mov", "-c", "copy", "-video_track_timescale", 24, coarse])
        np.testing.assert_array_equal(media.look(coarse)[1], times[:24])

    def test_watch_uses_source_neighbours_and_elapsed_black_time(self):
        from PIL import Image
        from studio import watch
        encode.ffmpeg()
        movie = self.folder / "watch.mp4"
        frames = np.full((48, 36, 64, 3), 120, np.uint8)
        frames[5:10] = 0       # 5 slow frames, 375 ms
        frames[25:35] = 0      # 10 fast frames, 83 ms
        frames[35:] = np.arange(1, 14)[:, None, None, None]*16
        media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", 120,
                   "-i", "pipe:0", "-vf", "setpts='if(lt(N,23),N*9,188+N)'",
                   "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", 0, movie],
                  input=frames.tobytes())
        reel = watch.Reel(movie)
        shots = [dict(name="slow", start=0, end=211/120, fade=0),
                 dict(name="fast", start=211/120, end=reel.seconds, fade=0)]
        found = watch.pictures(reel, shots, [], 0)
        black = [(f["shot"], f["at"]) for f in found if f["id"].endswith(" black")]
        self.assertEqual(black, [("slow", .375)])

        look = self.folder / "near.png"
        watch.close(movie, look, at=228/120+.001)
        with Image.open(look) as image:
            centers = [image.getpixel((320+640*(i%3), 180+360*(i//3))) for i in range(9)]
        expected = [f[18, 32] for f in media.frames(movie, 64, 36)]
        np.testing.assert_allclose(centers, expected[36:45], atol=2)

    def test_join_keeps_video_when_subtitles_come_first(self):
        source = self.folder / "plain.mp4"
        frames = [np.full((36, 64, 3), i*16, np.uint8) for i in range(12)]
        encode.write(source, frames, 24, 64, 36)
        subtitle = self.folder / "words.srt"
        subtitle.write_text("1\n00:00:00,000 --> 00:00:00,400\nTest\n")
        other = self.folder / "other.mp4"
        encode.write(other, frames[::-1], 24, 64, 36)
        captioned = self.folder / "captioned.mp4"
        media.run(["-i", other, "-i", subtitle, "-map", "1:s", "-map", "0:v",
                   "-c:v", "copy", "-c:s", "mov_text", captioned])
        for i, order in enumerate(([source, captioned], [captioned, source])):
            with self.subTest(first=order[0].name):
                movie = self.folder / f"joined-{i}.mp4"
                media.join(order, movie)
                self.assertEqual(media.info(movie)["frames"], 24)
                expected = [f for clip in order for f in media.frames(clip, 64, 36)]
                np.testing.assert_array_equal(list(media.frames(movie, 64, 36)), expected)

    def test_clean_exit_with_dropped_retimed_or_resized_frames(self):
        command = encode.command
        # These filters consume every input frame and leave a playable movie.
        # Passthrough keeps FFmpeg from filling the gaps with duplicates.
        for effect, message in ((r"select=not(mod(n\,2))", "15 of 30"), ("setpts=2*PTS", "timing"),
                                ("scale=160:90", "160x90")):
            def changed(*args):
                options = command(*args)
                pos = options.index("-vf")+1
                options[pos] = effect + "," + options[pos]
                return [*options[:-1], "-fps_mode", "passthrough", options[-1]]

            path = self.folder / "film.mp4"
            with self.subTest(effect=effect), patch.object(encode, "command", changed):
                with self.assertRaisesRegex(RuntimeError, message):
                    encode.write(path, moving(), FPS, WIDTH, HEIGHT)
                self.assertFalse(path.exists())
                self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_clean_exit_with_unreadable_movie(self):
        script = "import sys; sys.stdin.buffer.read(); open(sys.argv[1], 'wb').write(b'partial')"

        def broken(temp, *_):
            return [sys.executable, "-I", "-c", script, str(temp)]

        path = self.folder / "film.mp4"
        with patch.object(encode, "command", broken), self.assertRaisesRegex(RuntimeError, "verify"):
            encode.write(path, moving(), FPS, WIDTH, HEIGHT)
        self.assertFalse(path.exists())
        self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_join_rejects_short_output_even_on_success(self):
        source = self.folder / "plain.mp4"
        encode.write(source, [np.zeros((36, 64, 3), np.uint8)]*4, 24, 64, 36)
        movie = self.folder / "joined.mp4"
        popen = subprocess.Popen

        def short(args, **kwargs):
            if str(args[-1]).endswith("joined.mp4"):
                args = [*args[:-1], "-frames:v", "5", args[-1]]
            return popen(args, **kwargs)

        with patch.object(subprocess, "Popen", short), self.assertRaisesRegex(RuntimeError, "5 of 8"):
            media.join([source, source], movie)
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.folder.glob(".media-*")))

    def test_join_keeps_short_frames_and_variable_rate_cuts(self):
        encode.ffmpeg()
        # Both tracks average 24 fps from first to last presentation time.
        # Neither clock can represent all the other track's timestamps.
        clips = []
        frames = np.repeat(np.arange(1, 49, dtype=np.uint8)*5, 64*36*3)
        for clock, expression in ((48, "if(lt(N,47),2*N+mod(N,2),2*N)"),
                                  (120, "if(lt(N,23),N*9,188+N)")):
            path = self.folder / f"variable-{clock}.mp4"
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", clock,
                       "-i", "pipe:0", "-vf", f"setpts='{expression}'", "-fps_mode", "passthrough",
                       "-c:v", "libx264", "-bf", 0, "-video_track_timescale", clock, path],
                      input=frames.tobytes())
            info, times, *_ = media.look(path)
            self.assertEqual(info["fps"], 24)
            # The final frame lasts one tick, even when that's only one
            # tick away from the duration implied by the average rate.
            end = 47/24 + 1/clock
            self.assertAlmostEqual(info["seconds"], end)
            clips.append((path, times, end, list(media.frames(path, 64, 36))))
        for i, (a, b) in enumerate((clips, clips[::-1])):
            joined = self.folder / f"cuts-{i}.mp4"
            media.join([a[0], b[0], a[0]], joined)
            info, times, *_ = media.look(joined)
            expected = np.concatenate((a[1], b[1]+a[2], a[1]+a[2]+b[2]))
            np.testing.assert_allclose(times, expected, rtol=0, atol=1e-6)
            self.assertAlmostEqual(info["seconds"], 2*a[2]+b[2])
            np.testing.assert_array_equal(list(media.frames(joined, 64, 36)), a[3]+b[3]+a[3])

    def test_join_starts_each_clip_at_its_first_picture(self):
        source = self.folder / "plain.mp4"
        encode.write(source, list(moving())[:12], FPS, WIDTH, HEIGHT)
        expected = list(media.frames(source, 64, 36))
        for i, streams in enumerate((("0:v", "1:a"), ("1:a", "0:v"))):
            with self.subTest(first=streams[0]):
                delayed = self.folder / f"delayed-{i}.mp4"
                media.run(["-itsoffset", "0.5", "-i", source, "-f", "s16le", "-ar", 48000,
                           "-ac", 1, "-i", "pipe:0", "-map", streams[0], "-map", streams[1],
                           "-c:v", "copy", "-c:a", "aac", delayed], input=bytes(2*48000*2))
                # Standalone playback retains the half-second audio lead.
                self.assertAlmostEqual(media.look(delayed)[1][0], .5)
                joined = self.folder / f"joined-{i}.mp4"
                media.join([delayed, source, delayed], joined)
                info, times, *_ = media.look(joined)
                np.testing.assert_allclose(times, np.arange(36)/FPS, atol=1e-6, rtol=0)
                self.assertAlmostEqual(info["seconds"], 3)
                np.testing.assert_array_equal(list(media.frames(joined, 64, 36)), expected*3)

    def test_join_keeps_hevc_parameter_sets_across_cuts(self):
        encode.ffmpeg()
        # Both tracks have the same dimensions and rate, but the decoder
        # needs each sequence header to know its coding tree unit size.
        clips = []
        data = np.stack(list(moving())[:6]).tobytes()
        for size in (64, 32):
            clip = self.folder / f"blocks-{size}.mp4"
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                       "-framerate", FPS, "-i", "pipe:0", "-c:v", "libx265", "-pix_fmt", "yuv420p",
                       "-x265-params", f"pools=1:bframes=0:ctu={size}", "-tag:v", "hvc1", clip], input=data)
            clips.append(clip)
        for i, order in enumerate((clips, clips[::-1])):
            with self.subTest(first=order[0].name):
                joined = self.folder / f"mixed-{i}.mp4"
                media.join(order, joined)
                expected = [frame for clip in order for frame in media.frames(clip, WIDTH, HEIGHT)]
                np.testing.assert_array_equal(list(media.frames(joined, WIDTH, HEIGHT)), expected)
                np.testing.assert_allclose(media.look(joined)[1], np.arange(12)/FPS, atol=1e-6, rtol=0)

    def test_join_preserves_frames_with_different_track_clocks(self):
        def decoded(path):
            return media.run(["-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                              "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout

        for codec, ext in (("h264", "mp4"), ("hevc", "mp4"), ("prores", "mov")):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                shots = []
                for i, scale in enumerate((1200, 24000)):
                    source = Path(out) / f"source-{i}.{ext}"
                    frames = (np.full((36, 64, 3), i*120+j*10, np.uint8) for j in range(12))
                    encode.write(source, frames, 24, 64, 36, codec)
                    clip = Path(out) / f"clip-{i}.{ext}"
                    media.run(["-i", source, "-c", "copy", "-video_track_timescale", scale, clip])
                    shots.append(clip)
                self.assertEqual([media.look(p)[2] for p in shots], [1200, 24000])
                for j, order in enumerate((shots, shots[::-1])):
                    movie = Path(out) / f"joined-{j}.{ext}"
                    media.join(order, movie)
                    info, times, *_ = media.look(movie)
                    self.assertEqual((info["frames"], info["fps"], info["seconds"]), (24, 24, 1))
                    np.testing.assert_allclose(times, np.arange(24)/24, atol=1e-6)
                    self.assertEqual(decoded(movie), b"".join(decoded(path) for path in order))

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
