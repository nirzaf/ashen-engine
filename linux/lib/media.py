"""Read, join and shrink movies and sound with FFmpeg.

The same interface as mac/media.py, which a Mac runs on its own encoders.
linux/main.py puts the pinned FFmpeg on PATH.
"""
from itertools import chain, pairwise
from math import lcm
from pathlib import Path
import array
import re
import subprocess
import tempfile

import numpy as np

from publish import publish, shrink
from studio.schema import Problem

# FFmpeg's sound encoder overshoots hard hits. Without these tools it does so far less.
AAC = ["-c:a","aac","-aac_tns","0","-aac_is","0","-aac_ms","0","-aac_pns","0"]
START = ["ffmpeg","-nostdin","-hide_banner","-y","-protocol_whitelist","file,pipe"]


def run(args, level="error", **options):
    try:
        result = subprocess.run([*START,"-v",level,*map(str,args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    except FileNotFoundError:
        raise RuntimeError("Install FFmpeg to use movies and sound here") from None
    if result.returncode:
        raise RuntimeError("FFmpeg could not finish. "+result.stderr.decode(errors="replace").strip()[-300:])
    return result


def _framecrc(path, maps, consume, level="error"):
    """Drain packet lines as FFmpeg writes them. Keep diagnostics off the pipe."""
    # Matroska can supply presentation times without decode times. When
    # B-frames start after a cut, framecrc may clamp out-of-order PTS to
    # its inferred DTS. For the report only, give decode times one second
    # of headroom for reordering and keep them nondecreasing. The index
    # uses the original presentation times and never reads the DTS column.
    args = [*START, "-v", level, "-nostats", "-i", str(path.absolute()), *maps, "-c", "copy",
            "-bsf:v", r"setts=pts=PTS:dts=max(PREV_OUTDTS\,DTS-1/TB)", "-f", "framecrc", "-"]
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors)
        except FileNotFoundError:
            raise RuntimeError("Install FFmpeg to use movies and sound here") from None
        with process:
            result = consume(process.stdout)
        errors.seek(0)
        diagnostics = errors.read()
    if process.returncode:
        raise RuntimeError("FFmpeg could not finish. "+diagnostics.decode(errors="replace").strip()[-300:])
    return result, diagnostics


def _timestamps(lines, indexed):
    headers = bytearray()
    stamps = array.array("q")
    count = 0
    first = last = duration = None
    for line in lines:
        if line.startswith(b"#"):
            headers.extend(line)
        elif line.startswith(b"0,"):
            fields = line.split(b",", 4)
            pts = int(fields[2])
            count += 1
            if indexed:
                stamps.append(pts)
            elif first is None or pts < first:
                first = pts
            # Packets may arrive out of presentation order. For a tie keep
            # the final duration, as in a stable sort by presentation time.
            if last is None or pts >= last:
                last, duration = pts, int(fields[3])
    # Metadata and joins only need the endpoints and packet count.
    if count and not indexed:
        stamps.extend((first, last))
    return headers.decode(), np.frombuffer(stamps, np.int64), duration, count


def _probe(path, *, indexed=False):
    path = Path(path)
    if not path.is_file():
        raise Problem("file", f"There is no file at {path}")
    try:
        data, diagnostics = _framecrc(path, ["-map", "0:V:0?", "-map", "0:a:0?"],
                                      lambda lines: _timestamps(lines, indexed), "info")
    except RuntimeError as exc:
        if "Install" in str(exc):
            raise
        raise Problem("file", f"{path.name} is not a movie or sound file that FFmpeg can open") from None
    text, stamps, duration, count = data
    if not count:
        raise Problem("file", f"{path.name} has no movie or sound packets")
    return _index(text, stamps, duration, count, diagnostics), diagnostics


def look(path):
    """Read a file's index: `info`, the time of every frame, the clock they use and the codec's settings."""
    return _probe(path, indexed=True)[0]


def _index(text, stamps, duration, count, diagnostics):
    kinds = re.findall(r"#media_type \d+: (\w+)", text)
    head = lambda key: re.search(rf"#{key} 0: (\S+)", text)[1]
    up,down = map(int, head("tb").split("/"))
    stamps.sort()
    times = stamps/down if up == 1 else stamps*up/down
    end = times[-1]+duration*up/down
    found = dict(seconds=float(end), width=0, height=0, fps=0, frames=0, codec=head("codec_id").split("_")[0],
                 sound="audio" in kinds)
    if kinds[0]=="video":
        w,h = map(int, head("dimensions").split("x"))
        if re.search(r"rotation of -?(90|270)", diagnostics.decode(errors="replace")):
            w,h = h,w
        fps = (count-1)/(times[-1]-times[0]) if count>1 else 1/end
        for exact in (round(fps), round(fps*1.001)/1.001):
            if exact and abs(fps/exact-1)<.0004:
                fps = exact
                # An exact average can hide variable frame durations. Snap
                # only a missing duration or rounding to the nearest clock tick.
                nominal = float(times[0]+count/fps)
                if not duration or abs(nominal-end) <= .5*up/down+1e-9:
                    found["seconds"] = nominal
                break
        fps = round(float(fps),5)
        found.update(width=w, height=h, fps=int(fps) if fps==int(fps) else fps, frames=count)
    return found, times, down//up, re.findall(r"#extradata 0: .+", text)


def info(path):
    index, _ = _probe(path)
    return index[0]


def frame_index(path):
    """Metadata and presentation timestamps for a reusable movie panel."""
    return look(path)[:2]


def _requests(times, at, lookahead):
    """Pair each frame number with whether the decoder must keep its pixels."""
    if at is None:
        for k in range(len(times)):
            yield k, False
        return
    # A tenth of a millisecond forgives a time rounded just below its frame.
    wanted = (max(int(np.searchsorted(times, float(t)+1e-4, "right"))-1, 0) for t in at)
    if not lookahead:
        # Interactive reels choose the next time only after receiving this frame.
        for k in wanted:
            yield k, True
        return
    for k, following in pairwise(chain(wanted, (None,))):
        yield k, k == following


def frames(path, width, height, *, at=None, fps=None, gray=False, index=None, crop=None, lookahead=False, deep=False, rgb16=False):
    """Yield uint8 pictures or uint16 RGB for Mac ProRes, in order, at `fps`, or at the requested times.
    Set lookahead only for fixed timelines that can supply the next timestamp early.
    """
    found,times = frame_index(path) if index is None else index
    if not found["width"]:
        raise RuntimeError("This file has no picture.")
    if at is None and fps is not None:
        at = np.arange(int(np.ceil(found["seconds"]*fps-1e-6)))/fps
        lookahead = True
    deep = deep or rgb16
    rgb = "rgb48le" if deep else "rgb24"
    look_like = "out_range=pc,format=yuv444p,extractplanes=y" if gray else f"out_range=pc,format={rgb}"
    # Crop after RGB conversion so an odd offset keeps the same chroma as
    # slicing the scaled frame in Python. Only pipe the pixels the film uses.
    w, h = width, height
    if crop is not None:
        x, y, w, h = crop
        if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
            raise ValueError("Crop must lie inside the scaled frame.")
        if (w, h) != (width, height):
            look_like += f",crop={w}:{h}:{x}:{y}"
    shape = (h,w) if gray else (h,w,3)
    movie = image = None
    shown = -1

    def close():
        if movie:
            movie.kill()
            movie.communicate()

    try:
        for k, keep in _requests(times, at, lookahead):
            if movie is None or not shown<=k<=shown+found["fps"]+1:
                close()
                # FFmpeg returns the first frame at or after the seek point.
                # Stay closer to the requested frame so coarse clocks round forward.
                seek = ["-ss", f"{times[k]-.25*(times[k]-times[k-1]):.6f}"] if k else []
                movie = subprocess.Popen(
                    [*START,"-v","error",*seek,"-i",str(Path(path).absolute()),"-map","0:V:0","-fps_mode","passthrough",
                     "-vf",f"scale={width}:{height}:flags=area:{look_like}","-f","rawvideo","-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                shown = k-1
            if image is None:
                image = np.empty(shape, "<u2" if deep and not gray else np.uint8)
            while shown<k:
                if movie.stdout.readinto(image) != image.nbytes:
                    raise RuntimeError("FFmpeg could not decode this movie to its end.")
                shown += 1
            if keep:
                # Callers can edit a frame before requesting it again.
                yield image.copy()
            else:
                yield image
                image = None
    finally:
        close()


def _audio(path, rate, start, seconds):
    trim = f"atrim=start={start}" + (f":duration={seconds}" if np.isfinite(seconds) else "")
    return ["-i", str(Path(path).absolute()), "-map", "0:a:0", "-af", f"aresample={rate}:async=1:first_pts=0,{trim}",
            "-ac", "2", "-f", "f32le", "-"]


def sound_blocks(path, *, start=0, seconds=np.inf):
    """One second of 48 kHz stereo at a time. Only the last block may be short."""
    args = [*START, "-v", "error", *_audio(path, 48000, start, seconds)]
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors) as process:
            while raw := process.stdout.read(48000*8):
                if len(raw) % 8:
                    raise RuntimeError("FFmpeg returned an incomplete stereo sample.")
                yield np.frombuffer(raw, "<f4").reshape(-1, 2)
        if process.returncode:
            errors.seek(max(0, errors.tell()-1200))
            raise RuntimeError("FFmpeg could not finish. "+errors.read().decode(errors="replace").strip()[-300:])


def sound(path, rate=48000, *, start=0, seconds=np.inf):
    """All of a file's sound as stereo floats, or `seconds` of it from `start`."""
    if not info(path)["sound"]:
        raise RuntimeError("This file has no sound.")
    raw = run(_audio(path, rate, start, seconds)).stdout
    return np.frombuffer(raw, "<f4").reshape(-1,2).copy()


def join(paths, dest, sound=None):
    """Put movies end to end without touching a frame. `sound` is stereo at 48 kHz, whole or in blocks."""
    dest = Path(dest)
    movies = []
    video_first = []
    for path in paths:
        index, diagnostics = _probe(path)
        movies.append(index)
        # Concat matches streams by position. If FFmpeg cannot confirm that
        # the selected picture is stream zero, isolate it before joining.
        mapping = diagnostics.rpartition(b"Stream mapping:")[2]
        video_first.append(mapping.lstrip().startswith(b"Stream #0:0 -> #0:0 (copy)"))
    if not movies or not movies[0][0]["width"]:
        raise RuntimeError("There are no frames to join.")
    first,_,_,settings = movies[0]
    if any(m[key]!=first[key] for m,*_ in movies for key in ("codec","width","height","fps")):
        raise RuntimeError("The movies differ. Make them all with the same size, frame rate, codec and colour.")
    # The first track can be too coarse for a later variable-rate clip.
    # Keep every input tick when possible. Concat offsets use microseconds,
    # so avoid an unbounded common multiple for unrelated track clocks.
    clocks = {m[2] for m in movies}
    scale = max(clocks)
    for clock in clocks:
        scale = lcm(scale, clock)
        if scale > 1_000_000:
            scale = max(1_000_000, max(clocks))
            break
    # A discarded audio track may start before the first picture. Concat
    # starts each isolated video at its first packet, so use the span of
    # its pictures for the cut. Leave single-file soundtrack timing alone.
    ends = np.cumsum([m["seconds"] - (max(times[0], 0) if len(movies) > 1 else 0)
                      for m, times, *_ in movies])

    alike = all(m[3] == settings for m in movies)
    # Concat auto-converts H.264, but for HEVC it can leave the decoder
    # using the first clip's parameter sets across a change of settings.
    # Carry each clip's headers in-band at its random access points.
    mixed_hevc = first["codec"] == "hevc" and not alike

    def write(staging):
        args = ["-i",Path(paths[0]).absolute()]
        if len(paths)>1:
            # Whole microseconds that add up, so no joint drifts however many there are.
            stops = np.rint(ends*1e6).astype(int)
            # The concat demuxer interprets every packet in the first track's
            # time base. A duration directive alone cannot rescale timestamps.
            names = []
            for i, (path, (_, times, clock, _)) in enumerate(zip(paths, movies)):
                path = Path(path).absolute()
                if mixed_hevc or clock != scale or not video_first[i] or times[0] > 0:
                    aligned = staging.with_suffix(f".{i}.mov")
                    headers = ["-bsf:v", "hevc_mp4toannexb", "-tag:v", "hev1"] if mixed_hevc else []
                    run(["-i", path, "-map", "0:V:0", "-c:v", "copy", *headers,
                         "-video_track_timescale", scale, aligned])
                    path = aligned.absolute()
                names.append(str(path).replace("'", r"'\''"))
            reel = staging.with_suffix(".txt")
            reel.write_text("ffconcat version 1.0\n"+"".join(
                f"file '{name}'\nduration {step/1e6:.6f}\n" for name,step in zip(names,np.diff(stops,prepend=0))))
            # Frames made with the same settings pass through as they are.
            args = ["-f","concat","-safe","0","-auto_convert",int(not alike),"-i",reel]
        if sound is not None:
            args += ["-f","f32le","-ar","48000","-ac","2","-i","pipe:0","-map","1:a:0",*AAC,"-b:a","320k"]
        args += ["-map","0:V:0","-c:v","copy","-map_metadata","-1"]
        if first["codec"]=="hevc":
            args += ["-tag:v", "hev1" if mixed_hevc else "hvc1"]
        if dest.suffix.lower() in (".mp4",".mov"):
            args += ["-video_track_timescale",scale,"-movflags","+faststart"]
        # Stderr must drain even while a soundtrack block fills the input pipe.
        with tempfile.TemporaryFile(dir=staging.parent) as errors, subprocess.Popen(
                [*START[:1],*START[2:],"-v","error",*map(str,args),str(staging)],
                stdin=subprocess.PIPE, stderr=errors) as movie:
            left = round(ends[-1]*48000)
            broken = False
            try:
                for block in [sound] if isinstance(sound,np.ndarray) else sound if sound is not None else ():
                    block = np.asarray(block, "<f4")
                    if block.ndim!=2 or block.shape[1]!=2:
                        raise ValueError("Sound needs two channels")
                    # Only pipe errors from FFmpeg itself are encoder failures.
                    try:
                        movie.stdin.write(block[:left].tobytes())
                    except BrokenPipeError:
                        broken = True
                        break
                    left -= min(left,len(block))
                    if not left:
                        break
            except BaseException:
                movie.kill()
                raise
            finally:
                try:
                    movie.stdin.close()
                except BrokenPipeError:
                    broken = True
            if movie.wait() or broken or not staging.is_file() or not staging.stat().st_size:
                errors.seek(max(0, errors.tell()-8192))
                reason = errors.read(8192).decode(errors="replace").strip()
                if broken and not reason:
                    reason = "The encoder stopped accepting sound early."
                raise RuntimeError(("FFmpeg could not join these movies. "+reason[-300:]).strip())

        if len(movies) > 1:
            # A successful concat can still silently drop packets. Count the
            # staged video packets without decoding or building another index.
            expected = sum(m["frames"] for m, *_ in movies)
            actual, _ = _framecrc(staging, ["-map", "0:V:0"],
                                  lambda lines: sum(line.startswith(b"0,") for line in lines))
            if actual != expected:
                raise RuntimeError(f"FFmpeg joined {actual} of {expected} video frames.")

    publish(dest, write, (".mp4",".mov",".mkv"))


def copy(path, dest, *, height, megabytes):
    """A smaller HEVC copy that fits in `megabytes`, with its sound."""
    def encode(staging, wide, high, video, audio):
        with tempfile.TemporaryDirectory(dir=staging.parent) as notes:
            base = ["-i",Path(path).absolute(),"-map","0:V:0","-vf",f"scale={wide}:{high}:flags=lanczos,format=yuv420p10le",
                    "-fps_mode","passthrough","-c:v","libx265","-preset","slow","-b:v",video,"-tag:v","hvc1",
                    "-map_metadata","-1"]
            stats = f"stats={Path(notes).name}/pass:log-level=error"
            run([*base,"-x265-params",stats+":pass=1","-an","-f","null","-"], cwd=staging.parent)
            hear = ["-map","0:a:0",*AAC,"-b:a",audio] if audio else ["-an"]
            run([*base,"-x265-params",stats+":pass=2",*hear,"-movflags","+faststart",staging.absolute()], cwd=staging.parent)

    shrink(info(path), dest, height, megabytes, encode)


def carry(paths, dest):
    """The picture of the first movie with the sound of the second, both copied as they are."""
    new, old = (Path(p).absolute() for p in paths)
    seconds = info(new)["seconds"]
    publish(dest, lambda staging: run(["-i",new,"-i",old,"-map","0:V:0","-map","1:a:0","-map_metadata","-1","-c","copy","-t",f"{seconds:.6f}",
                                       "-movflags","+faststart",staging.absolute()]), (".mp4",".mov",".mkv"))
