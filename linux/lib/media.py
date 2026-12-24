"""Read, join and shrink movies and sound with FFmpeg.

The same five functions as mac/media.py, which a Mac runs on its own encoders.
linux/main.py puts the pinned FFmpeg on PATH.
"""
from pathlib import Path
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


def look(path):
    """Read a file's index: `info`, the time of every frame, the clock they use and the codec's settings."""
    path = Path(path)
    if not path.is_file():
        raise Problem("file", f"There is no file at {path}")
    try:
        result = run(["-i",path.absolute(),"-map","0:V:0?","-map","0:a:0?","-c","copy","-f","framecrc","-"], "info")
    except RuntimeError as exc:
        if "Install" in str(exc):
            raise
        raise Problem("file", f"{path.name} is not a movie or sound file that FFmpeg can open") from None
    text = result.stdout.decode()
    kinds = re.findall(r"#media_type \d+: (\w+)", text)
    head = lambda key: re.search(rf"#{key} 0: (\S+)", text)[1]
    up,down = map(int, head("tb").split("/"))
    rows = np.array([[int(x) for x in line.split(",")[2:4]] for line in text.splitlines() if line.startswith("0,")])
    order = rows[np.argsort(rows[:,0],kind="stable")]*up/down
    times,end = order[:,0], order[:,0].max()+order[-1,1]
    found = dict(seconds=float(end), width=0, height=0, fps=0, frames=0, codec=head("codec_id").split("_")[0],
                 sound="audio" in kinds)
    if kinds[0]=="video":
        w,h = map(int, head("dimensions").split("x"))
        if re.search(r"rotation of -?(90|270)", result.stderr.decode(errors="replace")):
            w,h = h,w
        fps = (len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 1/end
        for exact in (round(fps), round(fps*1.001)/1.001):
            if exact and abs(fps/exact-1)<.0004:
                fps = exact
                found["seconds"] = float(times[0]+len(times)/fps)
                break
        fps = round(float(fps),5)
        found.update(width=w, height=h, fps=int(fps) if fps==int(fps) else fps, frames=len(times))
    return found, times, down//up, re.findall(r"#extradata 0: .+", text)


def info(path):
    return look(path)[0]


def frames(path, width, height, *, at=None, fps=None, gray=False, rgb16=False):
    """Yield pictures as uint8 or RGB16 arrays: every frame, one per `fps` step, or those on screen at the seconds in `at`."""
    found,times,*_ = look(path)
    if not found["width"]:
        raise RuntimeError("This file has no picture.")
    if at is None and fps is not None:
        at = np.arange(int(np.ceil(found["seconds"]*fps-1e-6)))/fps
    # A tenth of a millisecond forgives a time rounded just below its frame.
    wanted = range(len(times)) if at is None else (max(int(np.searchsorted(times, float(t)+1e-4, "right"))-1, 0) for t in at)
    shape = (height,width) if gray else (height,width,3)
    look_like = "out_range=pc,format=yuv444p,extractplanes=y" if gray else "out_range=pc,format=rgb24"
    dtype = np.dtype("u1")
    if rgb16 and not gray:
        look_like = "out_range=pc,format=rgb48le"
        dtype = np.dtype("<u2")
    frame_bytes = int(np.prod(shape))*dtype.itemsize
    movie = image = None
    shown = -1

    def close():
        if movie:
            movie.kill()
            movie.communicate()

    try:
        for k in wanted:
            if movie is None or not shown<=k<=shown+found["fps"]+1:
                close()
                seek = ["-ss", f"{times[k]-.5/found['fps']:.6f}"] if k else []
                movie = subprocess.Popen(
                    [*START,"-v","error",*seek,"-i",str(Path(path).absolute()),"-map","0:V:0","-fps_mode","passthrough",
                     "-vf",f"scale={width}:{height}:flags=area:{look_like}","-f","rawvideo","-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                shown = k-1
            while shown<k:
                data = movie.stdout.read(frame_bytes)
                if len(data)<frame_bytes:
                    raise RuntimeError("FFmpeg could not decode this movie to its end.")
                image = np.frombuffer(data, dtype).reshape(shape)
                shown += 1
            yield image.copy()
    finally:
        close()


def sound(path, rate=48000, *, start=0, seconds=np.inf):
    """All of a file's sound as stereo floats, or `seconds` of it from `start`."""
    if not info(path)["sound"]:
        raise RuntimeError("This file has no sound.")
    trim = f"atrim=start={start}" + (f":duration={seconds}" if np.isfinite(seconds) else "")
    raw = run(["-i",Path(path).absolute(),"-map","0:a:0","-af",f"aresample={rate}:async=1:first_pts=0,{trim}",
               "-ac",2,"-f","f32le","-"]).stdout
    return np.frombuffer(raw, "<f4").reshape(-1,2).copy()


def join(paths, dest, sound=None):
    """Put movies end to end without touching a frame. `sound` is stereo at 48 kHz, whole or in blocks."""
    dest = Path(dest)
    movies = [look(path) for path in paths]
    if not movies or not movies[0][0]["width"]:
        raise RuntimeError("There are no frames to join.")
    first,_,scale,settings = movies[0]
    if any(m[key]!=first[key] for m,*_ in movies for key in ("codec","width","height","fps")):
        raise RuntimeError("The movies differ. Make them all with the same size, frame rate, codec and colour.")
    ends = np.cumsum([m["seconds"] for m,*_ in movies])

    def write(staging):
        args = ["-i",Path(paths[0]).absolute()]
        if len(paths)>1:
            # Whole microseconds that add up, so no joint drifts however many there are.
            stops = np.rint(ends*1e6).astype(int)
            names = [str(Path(path).absolute()).replace("'", r"'\''") for path in paths]
            reel = staging.with_suffix(".txt")
            reel.write_text("ffconcat version 1.0\n"+"".join(
                f"file '{name}'\nduration {step/1e6:.6f}\n" for name,step in zip(names,np.diff(stops,prepend=0))))
            # Frames made with the same settings pass through as they are.
            alike = all(m[3]==settings for m in movies)
            args = ["-f","concat","-safe","0","-auto_convert",int(not alike),"-i",reel]
        if sound is not None:
            args += ["-f","f32le","-ar","48000","-ac","2","-i","pipe:0","-map","1:a:0",*AAC,"-b:a","320k"]
        args += ["-map","0:V:0","-c:v","copy","-map_metadata","-1"]
        if first["codec"]=="hevc":
            args += ["-tag:v","hvc1"]
        if dest.suffix.lower() in (".mp4",".mov"):
            args += ["-video_track_timescale",scale,"-movflags","+faststart"]
        with subprocess.Popen([*START[:1],*START[2:],"-v","error",*map(str,args),str(staging)],
                              stdin=subprocess.PIPE, stderr=subprocess.PIPE) as movie:
            left = round(ends[-1]*48000)
            try:
                for block in [sound] if isinstance(sound,np.ndarray) else sound if sound is not None else ():
                    block = np.asarray(block, "<f4")
                    if block.ndim!=2 or block.shape[1]!=2:
                        raise ValueError("Sound needs two channels")
                    # Sound stops with the picture.
                    movie.stdin.write(block[:left].tobytes())
                    left -= min(left,len(block))
                    if not left:
                        break
                movie.stdin.close()
            except BrokenPipeError:
                pass
            except BaseException:
                movie.kill()
                raise
            reason = movie.stderr.read().decode(errors="replace").strip()
        if movie.returncode:
            raise RuntimeError("FFmpeg could not join these movies. "+reason[-300:])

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
