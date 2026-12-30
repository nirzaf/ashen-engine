"""Small matched views and a moving excerpt of a finished movie, with no redraw."""
from contextlib import closing
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from .schema import Problem
from .shared import font


def _movie(path):
    import media
    info = media.info(path)
    if not all(math.isfinite(info[k]) and info[k] > 0 for k in ("width", "height", "fps", "seconds")):
        raise Problem("movie", f"{path.name} needs a picture and a positive duration and frame rate")
    return info


def _numbers(values, n):
    return (isinstance(values, (list, tuple)) and len(values) == n
            and all(type(x) in (int, float) and math.isfinite(x) for x in values))


def _size(size, box):
    scale = min(1., *(b/d for d, b in zip(size, box)))
    return tuple(max(1, round(d*scale)) for d in size)


def _clip(movie, dest, info, span):
    """Sample picture and stereo sound on one clock. Ashen encodes at integer fps."""
    import media
    from encode import stream

    start, seconds = span
    fps = max(1, round(info["fps"]))
    count = max(1, round(fps*seconds))
    times = [start+i/fps for i in range(count)]
    width, height = _size((info["width"], info["height"]), (1280, 1280))
    width, height = max(2, width//2*2), max(2, height//2*2)
    with TemporaryDirectory(dir=dest.parent) as temp:
        silent = Path(temp)/"picture.mp4" if info["sound"] else dest
        with closing(media.frames(movie, width, height, at=times)) as frames:
            stream(silent, lambda t: lambda: next(frames), count, fps, width, height, hdr=False)
        if info["sound"]:
            # The end may fall between samples or the sound may end before the picture.
            n = round(count*48000/fps)
            track = np.zeros((n, 2), np.float32)
            samples = media.sound(movie, start=start, seconds=count/fps)[:n]
            track[:len(samples)] = samples
            media.join([silent], dest, track)
    return dict(clip=str(dest), start=start, seconds=count/fps, fps=fps, sound=info["sound"])


def _views(path, info, at, crop, folder, label):
    """Hold only small views in memory. Write full-scale details one at a time."""
    import media
    size = info["width"], info["height"]
    view = _size(size, (640, 336))
    result, details = [], []
    for i, pixels in enumerate(media.frames(path, *(size if crop else view), at=at)):
        image = Image.fromarray(pixels)
        if crop:
            x, y, w, h = crop
            detail = image.crop((x, y, x+w, y+h))
            detail.save(folder/f"{label}-{i+1:02d}.png", compress_level=2)
            detail.thumbnail((640, 336), Image.Resampling.LANCZOS)
            details.append(detail)
            image = image.resize(view, Image.Resampling.LANCZOS)
        result.append(image)
    if len(result) != len(at):
        raise Problem("movie", f"Could not read every requested moment in {path.name}")
    return result, details


def _sheet(dest, title, times, current, before=None):
    """Keep the pictures free of text. Comparison panels always run left to right."""
    columns = 2 if before else min(3, len(times))
    pictures = [p for pair in zip(before, current) for p in pair] if before else current
    w = max(242, max(p.width for p in pictures))
    h = max(p.height for p in pictures)
    rows = math.ceil(len(pictures)/columns)
    gap, header, label = 10, 48, 30
    out = Image.new("RGB", (gap+(gap+w)*columns, header+(h+label+gap)*rows), "#10151d")
    draw = ImageDraw.Draw(out)
    draw.text((gap, 12), title, font=font(18), fill="#f5e1b3")
    for i, picture in enumerate(pictures):
        row, column = divmod(i, columns)
        x, y = gap+(w+gap)*column, header+(h+gap+label)*row
        moment = row if before else i
        text = f"{moment+1:02d}     {times[moment]:.4f} s"
        if before:
            text += "     NOW" if column else "     EARLIER"
        draw.rectangle((x, y, x+w-1, y+label-1), fill="#222b37")
        draw.text((x+7, y+5), text, fill="#b3c2d7" if before and not column else "#e3f5f1", font=font(15))
        out.paste(picture, (x+(w-picture.width)//2, y+label+(h-picture.height)//2))
    with dest.open("xb") as target:
        out.save(target, "JPEG", quality=92, subsampling=0)
    return str(dest)


def bundle(movie, folder, *, at=None, reference=None, crop=None, span=None):
    """One to twelve moments on the source clock, an optional XYWH detail and [start, duration] excerpt."""
    movie, folder = Path(movie), Path(folder)
    info = _movie(movie)
    end = info["seconds"]
    if span is not None:
        if info["fps"] > 120:
            raise Problem("span", "Motion excerpts support up to 120 fps")
        if (not _numbers(span, 2) or not 0 <= span[0] < end or not 0 < span[1] <= 12
                or sum(span) > end+1e-6):
            raise Problem("span", "Give a start and duration within the movie, up to 12 seconds long")
    if at is None:
        start, length = span if span is not None else (0, end)
        count = min(6, max(1, round(length*info["fps"])))
        at = [start+length*(i+.5)/count for i in range(count)]
    elif isinstance(at, (int, float)): at = [at]
    if (not isinstance(at, (list, tuple)) or not 1 <= len(at) <= 12 or not _numbers(at, len(at))
            or not all(0 <= t < end for t in at)):
        raise Problem("at", "Choose 1 to 12 times in seconds before the end of the movie")
    times = sorted(set(at))
    width, height = info["width"], info["height"]
    if reference is not None:
        reference = Path(reference)
        old = _movie(reference)
        if times[-1] >= old["seconds"]:
            raise Problem("beside", "Choose times inside both movies")
        if crop and (old["width"], old["height"]) != (width, height):
            raise Problem("crop", "For a matched pixel crop both movies must have the same dimensions")
    if crop is not None:
        if not _numbers(crop, 4) or not all(type(n) is int for n in crop):
            raise Problem("crop", "Give four whole pixels for x, y, width and height")
        x, y, w, h = crop
        if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
            raise Problem("crop", f"Choose a rectangle within {width} by {height} pixels")
        if width*height > 8192*4320 or w*h*len(times)*(2 if reference else 1) > 100_000_000:
            raise Problem("crop", "Use at most 8K input and 100 megapixels of detail across the review")
        (folder/"crops").mkdir()

    current, details = _views(movie, info, times, crop, folder/"crops", "current")
    answer = dict(at=times, sheet=_sheet(folder/"moments.jpg", "SELECTED MOMENTS", times, current))
    old_details = None
    if reference is not None:
        before, old_details = _views(reference, old, times, crop, folder/"crops", "reference")
        answer.update(beside=str(reference), sheet=_sheet(
            folder/"comparison.jpg", "MATCHED MOMENTS", times, current, before))
        # A change score helps choose where to look. It cannot rank picture quality.
        if all(a.size == b.size for a, b in zip(current, before)):
            changes = [np.abs(np.asarray(a, dtype=np.int16)-np.asarray(b)).mean() for a, b in zip(current, before)]
            answer["mean_rgb_difference_255"] = [round(float(d), 2) for d in changes]
        else:
            answer["difference_skipped"] = "Sampled views have different dimensions."
    if crop:
        answer.update(crop=list(crop), crops=str(folder/"crops"), detail=_sheet(
            folder/"detail.jpg", "DETAIL", times, details, old_details))
    if span is not None:
        answer["motion"] = _clip(movie, folder/"motion.mp4", info, span)
    return answer
