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
                    self.assertIn(pixels, shown)


if __name__ == "__main__":
    unittest.main()
