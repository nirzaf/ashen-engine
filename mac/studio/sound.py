"""Data-only music and cue sheets shared by Studio, MCP and the local CLI."""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
from pathlib import Path
import json
import os
import re
import shutil
import tempfile
from time import perf_counter
import wave

import numpy as np
import media
from publish import publish
from . import score, ways
from .effects import LENGTHS, SURFACES, late, layer, overlaps
from .dialogue import MISSING, SAY, ROOMS, duck, finish, voiced
from .machine import Machine
from .orchestra import INSTRUMENTS, RATE, VOICE, movements, notes
from .schema import Problem, SEED, array, choice, number, record, validate
from .sculpt import rotate

STYLES = ("auto",*score.ROWS,"astra","effects","off")
PATH = {**array({},5,5),"prefixItems":[number(-12,12),number(0,1),number(-1,1),number(0,1e9),number(.5,1.5)]}
CUE = record(dict(at=number(0,3600), kind=choice(*LENGTHS), duration=number(.02,12),
                  gain=number(0,3), pan=number(-1,1), end_pan=number(-1,1),
                  material=choice(*SURFACES),
                  path={**array(PATH,1,64),"description":"Motion keys [seconds from at, relative level, pan, distance in metres, pitch ratio]. Time increases. A flyby begins at its first key."},
                  count=number(1,128,"integer"), every=number(.02,3600),
                  attack=number(0,12),release=number(0,12),
                  wave=choice("sine","triangle","square","saw"),
                  pitch=number(-24,24), hz=number(20,12000), end_hz=number(20,12000)),
             "at","kind")
PART = record(dict(voice=VOICE,at=number(0,3600),
                   bpm=number(30,300),gain=number(0,3),
                   notes={"type":"string","description":"Space-separated notes in beats. D3+A3:2 - Bb3 plays a chord, a rest and a note."}),
              "voice","notes")
SURFACE = record(dict(at=number(0,3600),material=choice(*SURFACES)),"at","material")
LINE = record(dict(at=number(0,3600),duration=number(.12,30),gain=number(0,2),
                   voice={"type":"string","description":"Use an installed voice. The Mac picks one by default."},
                   text={"type":"string","description":"Up to 320 printable characters without square brackets."}),
              "at","duration","text")
OPTIONS = {
    "soundtrack": score.TRACK,
    "sound_name": {"type":"string","description":"Film name to use for the seed."},
    "cues": {**array(CUE,0,128),"description":"Timed sound effects in seconds. Example [{\"at\":1.5,\"kind\":\"reveal\"}]."},
    "parts": array(PART,1,16),
    "surfaces": {**array(SURFACE,1,64),"description":"Timed changes of floor material for footstep cues, including repeats. Start with at=0."},
    "room": {**choice(*ROOMS),"description":"Reflections on generated music, speech and effects. Default dry."},
    "dialogue": {**array(LINE,1,32),"description":"Plain text phrases. Each needs at, duration and text. Uses the installed macOS voice, or eSpeak NG on Linux."},
    "duck": {**number(0,1),"description":"How much to lower generated music during dialogue. Default 0.72."},
    "music": {**number(0,2),"description":"Level of the generated music. Default 1."},
    "effects": {**number(0,2),"description":"Level of the generated effects. Default 1."}, "sound_seed": SEED,
}
CLIP = record(dict(file={"type":"string"}, at=number(0,3600), gain=number(0,3),
                   trim=number(0,3600),duration=number(.01,3600)),"file","at")
LOCAL = {"clips":array(CLIP,0,16)}
TAKE = {"type":"string","pattern":r"^(shot|score)-[a-z0-9_]{8}$"}
AUDIO = "AAC stereo 48 kHz"


def defaults(value):
    bare = isinstance(value,dict) and value.keys() & score.FIELDS["properties"].keys()
    data = {"soundtrack":value} if isinstance(value,str) or bare else value
    validate(data,record({**OPTIONS,**LOCAL}),"SOUNDTRACK")
    return data


def capabilities():
    return dict(soundtracks=STYLES, cues=list(LENGTHS), voices=list(INSTRUMENTS), modes=list(score.MODES), rate=RATE,
                rooms=list(ROOMS),footstep_materials=list(SURFACES),
                dialogue=os.access(SAY,os.X_OK))


class Made(dict):
    """A cue the engine worked out from a scene, or one that was checked before with the shot it is from. There can be as many as it takes."""


def heard(data, drops, seconds, contacts, flights={}, shot=None):
    """The cues of steps and landings as the camera of that moment hears them.

    Each contact is (second, object, point on it in metres before the scene places it, cues). Without an object
    the point is already in world metres. In a shot of a whole person, or closer, it is as loud as its cue says.
    Where things are smaller it is quieter, down to a tenth."""
    from .dynamics import apply_drops
    from .scene import pose
    from .view import Camera
    aspect = {"portrait":9/16,"square":1}.get(data.get("aspect"),16/9)
    rng = np.random.default_rng(633)
    out,taken = [],set()
    for t,name,point,cues in sorted(contacts,key=lambda c:c[0]):
        if t>=seconds: break
        now = min(t,data["duration"])
        camera = frame = None
        if getattr(shot,"joined",False):
            if hasattr(shot,"view_at"):
                frames = shot.sample(now)
                if name is not None: frame = frames.origin(name)
                view = shot.view_at(frames.posed,now,frames=frames)
                camera = Camera(**{k:view[k] for k in ("eye","target","fov","roll") if k in view})
            else:
                scene,camera = shot.frame(now,still=True)
                frame = getattr(scene,"origins",{}).get(name)
        if camera is None or (name is not None and frame is None):
            p = pose(data,now)
            apply_drops(drops,p,now)
        if name is None:
            spots = np.atleast_2d(point)
        elif frame is not None:
            spots = frame.point(point)
        else:
            item = p["objects"][name]
            turn,shift = ways.frames(data,name,p)
            at = item.get("position",(0,0,0))+rotate(*item.get("rotation",()))@(point*np.asarray(item.get("scale",1)))
            spots = turn@at+shift
        if camera is None:
            shown = next((c["view"] for c in reversed(data.get("cuts",[])) if c["at"]<=now),"camera")
            view = p["camera"] if shown=="camera" else p["views"][shown]
            if shown in flights:
                roll = view.get("roll",0) if "fly" in view else 0
                view = dict(view,**flights[shown](now))
                view["roll"] += roll
            camera = Camera(**{k:view[k] for k in ("eye","target","fov","roll") if k in view})
        x,_,_,depth = camera.matrix(aspect)@np.column_stack((spots,np.ones(len(spots)))).T
        # x equals the depth at the edge of the picture. Beside or behind the camera only the side counts.
        pan = .9*x/np.maximum(1e-9,np.hypot(x,depth))
        # Half the height of the picture in metres where the contact is. A shot of a whole person has 1.6 or less.
        half = np.linalg.norm(spots-camera.eye,axis=1)*np.tan(np.radians(camera.fov)/2)
        near = np.clip(1.6/np.maximum(1e-9,half),.1,1)
        for side,level in zip(pan,near):
            # Simultaneous contacts differ in weight, never in time.
            when = round(t,3)
            if when in taken: level *= rng.uniform(.88,.98)
            taken.add(when)
            out += [Made(c,at=float(t),pan=round(float(side),3),
                         gain=round(float(c["gain"]*level),4)) for c in cues]
    return out


def empty(spec):
    return spec and spec["soundtrack"]=="effects" and not any(spec.get(k) for k in ("parts","cues","clips","dialogue"))


def outdoors(spec,weather,seconds):
    # Use the shutter samples already taken, including cuts and Python functions.
    t = sorted(weather)
    rain,wind,snow,wet,roofs = np.array([weather[k] for k in t]).T
    cues = list((spec or {}).get("cues",()))
    for kind,level in (("wind",wind),("rain",rain)):
        if any(c["kind"]==kind for c in cues): continue
        beat = 1 if np.ptp(level)>.1 else 5
        for start in np.arange(0,seconds,beat):
            span = min(seconds-start,beat*1.09)
            mid = start+span*.5
            gain = float(np.interp(mid,t,level))
            if not gain: continue
            cue = Made(kind=kind,at=float(start),duration=span,gain=gain)
            if kind=="rain": cue["pitch"] = -18*float(np.interp(mid,t,roofs))
            cues.append(cue)
    if not cues: return spec
    if not (spec or {}).get("surfaces"):
        sounds = cues
        cues = []
        total = round(seconds*RATE)
        for c in sounds:
            if c["kind"]!="footstep" or "material" in c:
                cues.append(c)
                continue
            for step in repeats(c,total):
                if np.interp(step["at"],t,snow)>.05: step["material"] = "snow"
                elif np.interp(step["at"],t,wet)>.6: step["material"] = "water"
                cues.append(Made(step))
    return plan(dict(spec or {},cues=cues),seconds)


def repeats(c,total=None,first=0):
    one = dict(c)
    count,every = one.pop("count",1),one.pop("every",0)
    for j in range(count):
        item = dict(one,at=c["at"]+j*every)
        if total is None or overlaps(item,total,first): yield item


def placements(spec):
    """Resolve a surface at each actual contact, even in a repeated cue."""
    total = round(spec["seconds"]*RATE) if "seconds" in spec else None
    for c in spec.get("cues",[]):
        for item in repeats(c,total):
            if item["kind"]=="footstep" and "material" not in item:
                for change in spec.get("surfaces",[]):
                    if change["at"]>item["at"]+1e-9:
                        break
                    item["material"] = change["material"]
            yield item


picture = ContextVar("picture",default=(None,{}))


@contextmanager
def for_picture(name, data):
    """Carry the shot through the renderer, including a second plan for weather cues."""
    token = picture.set((name,data))
    try:
        yield
    finally:
        picture.reset(token)


def quiet(track):
    """A track can be any words, but these ask for no music, not for music about nothing."""
    return isinstance(track,str) and track.strip().lower() in ("none","no","no music","no score","nothing","silence","silent","without music")


def plan(args, seconds, default="auto", original=False, *, weather=False, shot=None, before=None):
    data = {k:v for k,v in args.items() if k in OPTIONS or k in LOCAL}
    own = any(data.get(k) for k in ("parts","cues","clips","dialogue"))
    data.setdefault("soundtrack","effects" if own else default)
    # Keep sounds asked for, but settings alone do not start a track.
    if none:=quiet(data["soundtrack"]): data["soundtrack"] = "effects" if own else "off"
    if shot is not None and "soundtrack" in args and data["soundtrack"]!="off":
        from .soundstage import cues
        asked = data.get("cues",[])
        if heard:=cues(shot,seconds,asked): data["cues"] = [*asked,*heard]
    made = [c for c in data.get("cues",[]) if isinstance(c,Made)]
    asked = {k:[c for c in v if not isinstance(c,Made)] if isinstance(v,list) else v for k,v in data.items()}
    validate({k:v for k,v in asked.items() if v!=[] or data[k]==[]},record({**OPTIONS,**LOCAL}),"sound")
    first,total = -round((before or 0)*RATE),round(seconds*RATE)
    if total<1: raise Problem("seconds","Give the sound at least one sample")
    if data["soundtrack"]=="off":
        if len(data)>1 and not none:
            raise Problem("soundtrack","Remove the audio options or choose effects")
        return None
    if "duck" in data and not data.get("dialogue"):
        raise Problem("duck","Include dialogue to lower the music during a phrase")
    for i,line in enumerate(data.get("dialogue",[])):
        if line["at"]>=seconds:
            raise Problem(f"dialogue.{i}.at",f"Start this line before {seconds:g} seconds")
        text = line["text"]
        if not text.strip() or not text.isprintable() or len(text)>320 or "[" in text or "]" in text:
            raise Problem(f"dialogue.{i}.text","Use 1 to 320 printable characters without square brackets")
        over = line["at"]+line["duration"]-seconds
        if over>1/24:
            raise Problem(f"dialogue.{i}.duration",f"End this phrase by {seconds:g} seconds")
        if over>0:                                    # a film ends on a whole frame, a little before the scene may
            data["dialogue"] = [dict(line,duration=line["duration"]-over) if k==i else other for k,other in enumerate(data["dialogue"])]
    if data.get("dialogue"):
        if not os.access(SAY,os.X_OK):
            raise Problem("dialogue",MISSING)
        for i,line in enumerate(data["dialogue"]):
            voiced(line.get("voice"),f"dialogue.{i}.voice")
    previous = -1
    for i,change in enumerate(data.get("surfaces",[])):
        if not previous<change["at"]<seconds or (i==0 and change["at"]!=0):
            raise Problem(f"surfaces.{i}.at","Start at 0 and give increasing times before the end")
        previous = change["at"]
    for group in ("cues","clips"):
        for i,item in enumerate(data.get(group,[])):
            if group=="clips":
                if item["at"]>=seconds:
                    raise Problem(f"clips.{i}.at",f"Choose a time before {seconds:g} seconds")
                try:
                    heard = media.info(Path(item["file"]).expanduser().resolve())["sound"]
                except Problem as exc:
                    raise Problem(f"clips.{i}.file",str(exc)) from None
                if not heard:
                    raise Problem(f"clips.{i}.file","This file has no sound")
            else:
                kind = item["kind"]
                if "path" in item and any(a[0]>=b[0] for a,b in zip(item["path"],item["path"][1:])):
                    raise Problem(f"cues.{i}.path","Give motion keys in increasing time order")
                if "material" in item and kind!="footstep":
                    raise Problem(f"cues.{i}.material","Use material only for footsteps")
                if ("hz" in item or "end_hz" in item) and kind not in ("tone","laser","noise"):
                    raise Problem(f"cues.{i}.hz","Use frequency controls on tone, laser or noise")
                if "wave" in item and kind not in ("tone","laser"):
                    raise Problem(f"cues.{i}.wave","Use wave on a tone or laser")
                if item.get("count",1)>1 and "every" not in item:
                    raise Problem(f"cues.{i}.every","Set seconds between repeats")
                # In a film a cue may lead in from the previous shot, but its mark must belong to this one.
                if not any(before is None or not late(kind,c["at"],seconds) for c in repeats(item,total,first)):
                    if kind=="rise" and not item["at"] and not first:
                        raise Problem(f"cues.{i}.at","A rise ends at its cue time. Choose a time above 0")
                    raise Problem(f"cues.{i}.at",f"Place some of this cue within the {seconds:g} seconds")
    if sum(c.get("count",1) for c in data.get("cues",[]))-len(made)>512:
        raise Problem("cues","Use at most 512 sounds including repeats")
    if "surfaces" in data or any("material" in c for c in data.get("cues",[])):
        counts = {}
        for cue in placements(dict(data,seconds=seconds)):
            if cue["kind"]=="footstep":
                name = cue.get("material","plain")
                counts[name] = counts.get(name,0)+1
        if not counts:
            raise Problem("surfaces","Enable footsteps or add a timed footstep cue")
        data["footfall_counts"] = counts
    notes(data.get("parts",[]),seconds)
    if not weather and empty(data):
        raise Problem("cues","Add a cue, for example --cue 0:impact")
    title, scene = picture.get()
    title = data.get("sound_name") or title or f"sound-{seconds:g}"
    data.setdefault("sound_seed",633 if data["soundtrack"]=="astra" else score.seed_for(title))
    data.update(seconds=seconds,rate=RATE,
                original="mix" if original and not args.get("replace_audio") else "replace" if original else "none")
    if data["soundtrack"] not in ("astra","effects"):
        data["sound_name"] = title
        data["scene_hints"] = list(score.hints(scene))
        points = [c["at"] for c in scene.get("cuts",[]) if 0<c["at"]<seconds]
        prepare(data,points)
    return data


def prepare(spec, points, strongest=None):
    reveals = [c for c in placements(spec) if c["kind"]=="reveal" and c.get("gain",1)]
    spec["score_cuts"] = points
    spec["score"] = score.resolve(spec,points,reveals,strongest)


def cuts(source, duration, reader=media):
    """Find likely cuts from eight tiny gray frames a second."""
    prev = None
    peaks = []
    for i,frame in enumerate(reader.frames(source,96,54,fps=8,gray=True)):
        frame = frame.astype(np.int16)
        at = i/8
        if prev is not None and .28<at<duration-.25:
            change = np.mean(np.abs(frame-prev))
            if change>32:
                if not peaks or at-peaks[-1][0]>.85:
                    peaks.append((at,change))
                elif change>peaks[-1][1]:
                    peaks[-1] = (at,change)
        prev = frame
    return sorted(peaks,key=lambda p:-p[1])[:96]


def noting(blocks, kept, before=()):
    """Pass blocks on and keep a copy of each, or of what it has more than those in `before`."""
    for block in blocks:
        kept.append((block-before[-1] if before else block).astype(np.float32))
        yield block


def arrange(spec, cuts=None, parts=None):
    length = spec["seconds"]
    if cuts is not None and "score" in spec:
        prepare(spec,list(cuts))
    points = spec.get("score_cuts",[])
    accents = []
    explicit = list(placements(spec))
    if spec["soundtrack"]=="auto" and spec.get("effects",1):
        points = [at for at in sorted(points) if .28<at<length-.25] or [spec["score"]["downbeat"]]
        for i,at in enumerate(points):
            if all(abs(at-e["at"])>.55 for e in explicit if "path" not in e):
                kind = "reveal" if at==spec["score"]["downbeat"] and at>.7 else ("impact","flyby")[i%2]
                accents.append(dict(at=at,kind=kind,gain=.83))
        spec["automatic_cues"] = accents
    # The automatic accent is softer, but the pause before it is as deep as ever.
    cues = sorted([*explicit,*(dict(c,hush=1) for c in accents)],key=lambda c:c["at"])
    total = round(length*RATE)
    seed = spec["sound_seed"]
    fx = spec.get("effects",1)
    if not fx: cues = []
    written = notes(spec.get("parts",[]),length)
    settings = spec.get("score",{})
    events = score.compose(settings,seed,length,spec["score_cuts"]) if settings and spec.get("music",1) else []
    music = movements(total,settings,seed,spec.get("music",1),fx,written,events,spec["soundtrack"]=="astra")
    dialogue = spec.get("dialogue",[])
    if dialogue:
        music = duck(music,dialogue,spec.get("duck",.72))
    if parts is not None:
        music = noting(music,parts["music"])
    blocks = layer(music,cues,fx,seed,total) if cues else music
    if parts is not None and cues:
        blocks = noting(blocks,parts["effects"],parts["music"])
    if dialogue or spec.get("room","dry")!="dry":
        return limited(finish(blocks,spec))
    return blocks


def recorded(file, backend=media, **part):
    """The sound of a file. A broken sample in it is silent, so it cannot spoil or turn down what comes after."""
    return clean(backend.sound(file,RATE,**part))


def clean(samples):
    if not samples.flags.writeable: samples = samples.copy()
    samples[~(np.abs(samples)<1000)] = 0
    return samples


def overlay(blocks, spec, original):
    """Lay the movie's own sound and the clips over the score."""
    clips = [(round(c["at"]*RATE),c) for c in spec.get("clips",[])]
    playing = {}
    pos = 0
    for block in blocks:
        end = pos+len(block)
        if original is not None:
            block = .23*block
            own = original[pos:end]
            block[:len(own)] += own
        for i,(start,c) in enumerate(clips):
            if pos<=start<end:
                length = min(c.get("duration",spec["seconds"]),spec["seconds"]-c["at"])
                file = Path(c["file"]).expanduser().resolve()
                stream = media.sound_blocks(file,start=c.get("trim",0),seconds=length)
                playing[i] = start,stream,next(stream,None)
        for i,(at,stream,clip) in list(playing.items()):
            gain = clips[i][1].get("gain",1)
            while clip is not None and at<end:
                n = min(len(clip),end-at)
                block[at-pos:at-pos+n] += gain*clean(clip[:n])
                at += n
                clip = clip[n:] if n<len(clip) else next(stream,None)
            if clip is None: del playing[i]
            else: playing[i] = at,stream,clip
        yield block
        pos = end


def limited(blocks, ceiling=.8, ahead=240):
    """Turn down just ahead of any peak above the ceiling, then recover 6 dB in 50 ms."""
    fall = np.log(2)/2400
    over,wait,last = np.zeros(ahead),np.zeros((0,2)),0.
    for block in chain(blocks,[None]):
        if block is None:
            over = np.r_[over,np.zeros(ahead)]
        else:
            ramp = fall*np.arange(1,len(block)+1)
            need = np.log(np.maximum(np.max(np.abs(block),axis=1)/ceiling,1))
            need = np.maximum(np.maximum.accumulate(need+ramp),last)-ramp
            over,wait,last = np.r_[over,need],np.concatenate([wait,block]),need[-1]
        n = len(over)-2*ahead
        if n>0:
            # Each sample averages 5 ms in which every value already covers it, so none slips past.
            peaks = np.lib.stride_tricks.sliding_window_view(over,ahead+1).max(axis=1)
            turn = np.convolve(peaks,np.full(ahead+1,1/(ahead+1)),"valid")
            yield wait[:n]*np.exp(-turn)[:,None]
            over,wait = over[n:],wait[n:]


def mixed(spec, cuts=None, original=None, parts=None):
    """The whole mix of a plan in float32 stereo blocks. `cuts` are the seconds to accent. `parts` takes the blocks of its music and effects."""
    blocks = arrange(spec,cuts,parts)
    if spec.get("clips") or original is not None:
        blocks = limited(overlay(blocks,spec,original))
    for block in blocks:
        yield block.astype(np.float32)


def write_wave(blocks, dest):
    with wave.open(str(dest),"wb") as file:
        file.setparams((2,2,RATE,0,"NONE","not compressed"))
        for block in blocks:
            file.writeframesraw(np.rint(np.clip(block,-1,1)*32767).astype("<i2").tobytes())


def produce(spec, dest, source=None):
    """Only local CLI callers can supply clips. Preserve the encoded picture."""
    if not source:
        return publish(dest,lambda path: write_wave(mixed(spec),path),(".wav",))
    seconds = spec["seconds"]
    backend = media
    if "score" in spec:
        try:
            found = cuts(source,seconds)
        except RuntimeError:
            # Some Macs can copy the picture but cannot decode its frames.
            if hasattr(media,"ffmpeg") and shutil.which("ffmpeg"):
                backend = media.ffmpeg()
                found = cuts(source,seconds,backend)
            else:
                spec["cut_detection"] = "Could not read frames. Used the planned timing."
                found = []
        known = spec["score_cuts"]
        strongest = None
        if found:
            strongest = found[0][0]
            nearest = min(known,key=lambda t:abs(t-strongest),default=None)
            if nearest is not None and abs(nearest-strongest)<.16:
                strongest = nearest
        points = sorted(set(known+[t for t,_ in found if all(abs(t-k)>.16 for k in known)]))
        prepare(spec,points,strongest)
    original = recorded(source,backend,seconds=seconds) if spec["original"]=="mix" else None
    backend.join([source],dest,sound=mixed(spec,original=original))


def from_take(takes, take):
    validate(take,TAKE,"take")
    folder = takes/take
    if takes.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise Problem("take","Choose a completed local shot or score ID")
    for name in ("scored","film"):
        for ext in (".mp4",".mov",".mkv"):
            candidate = folder/(name+ext)
            if not candidate.is_symlink() and candidate.is_file():
                return candidate
    raise Problem("take","No completed movie in this take")


def container(movie):
    """The kind of file that takes the picture of a movie as it is."""
    end = Path(movie).suffix.lower()
    return ".mkv" if end in (".mkv",".webm",".avi") else ".mov" if end==".mov" else ".mp4"


def resolved(spec):
    """What the mix placed, including the accents it added on cuts."""
    return sorted([*placements(spec), *spec.get("automatic_cues", [])],key=lambda c:c["at"])


def cues(movie):
    """The sounds that were timed for a movie, as its receipt has them."""
    try: receipt = json.loads(Path(movie).with_name("receipt.json").read_text())
    except (OSError, ValueError): return []
    spec = receipt.get("sound") or (receipt.get("plan") or {}).get("sound") if Path(movie).stem in ("film", "scored") else None      # of a score, or of a render
    return resolved(spec) if isinstance(spec, dict) else []


def keep(takes, movie, earlier):
    """A new picture with the sound of an earlier movie, bit for bit."""
    new = media.info(movie)
    if not new["width"] or not new["fps"]: raise Problem("film","Choose a movie with a picture")
    old = media.info(earlier)
    if not old["sound"]: raise Problem("keep_sound", f"{Path(earlier).name} has no sound")
    if abs(new["seconds"]-old["seconds"]) > 1/new["fps"]:
        raise Problem("keep_sound", f"The new picture lasts {new['seconds']:.2f} s and the sound was made for {old['seconds']:.2f} s. Give both the same length")
    directory = Path(tempfile.mkdtemp(prefix="score-", dir=takes)); dest = directory/("scored"+container(movie))
    media.carry([movie, earlier], dest)
    try: said = json.loads(Path(earlier).with_name("receipt.json").read_text())
    except (OSError, ValueError): said = {}
    out = dict(action="score", take=directory.name, file=str(dest), receipt=str(directory/"receipt.json"), seconds=new["seconds"], source_film=str(movie), sound_from=str(earlier))
    (directory/"receipt.json").write_text(json.dumps(dict(out, sound=said.get("sound") or (said.get("plan") or {}).get("sound")), indent=2)+"\n")
    return out


def summary(spec):
    """Keep long cue sheets in the receipt and out of the agent's context."""
    result = spec.copy()
    for key in ("cues","automatic_cues","clips","parts","dialogue","surfaces","score_cuts"):
        if len(result.get(key,[]))>4 or (key=="parts" and key in result):
            result[key+"_count"] = len(result.pop(key))
    return result


def create(takes, action, args, *, film=None):
    start = perf_counter()
    if takes.is_symlink():
        raise Problem("take","Use a local takes directory")
    report = dict(action=action)
    if action=="score":
        source = Path(film).expanduser().resolve() if film else from_take(takes,args["take"])
        suffix = source.suffix.lower()
        if suffix not in (".mov",".mp4",".m4v",".mkv",".webm",".avi"):
            raise Problem("film","Choose a local MP4, MOV, M4V, MKV, WebM or AVI video")
        video = media.info(source)
        if not video["width"]:
            raise Problem("film","No picture found in this file")
        duration, original = video["seconds"],video["sound"]
        suffix = container(source)
        report.update(source_film=str(source),video=video,video_copy=True)
        default = "auto"
    else:
        source, duration, original, suffix = None,args["seconds"],False,".wav"
        default = "cinematic"
    if not .01 <= duration <= 3600:
        raise Problem("seconds","Choose a duration from 0.01 to 3600 seconds")
    scene, audio = {}, None
    name = source.stem if source else None
    if source and source.parent.parent==takes and re.fullmatch(TAKE["pattern"],source.parent.name):
        receipt = source.with_name("receipt.json")
        if receipt.is_file() and not receipt.is_symlink():
            old = json.loads(receipt.read_text())
            audio = old.get("sound") or old.get("plan",{}).get("sound")
            name = old.get("name") or (audio.get("sound_name") if isinstance(audio,dict) else None) or old.get("revision") or name
            saved = source.with_name("scene.json")
            if saved.is_file() and not saved.is_symlink():
                scene = json.loads(saved.read_text())
    with for_picture(name,scene):
        spec = plan(args,duration,default,original)
    if spec and "score" in spec and not scene and isinstance(audio,dict) and audio.get("scene_hints"):
        spec["scene_hints"] = audio["scene_hints"]
        prepare(spec,audio.get("score_cuts",[]))
    if not spec:
        raise Problem("soundtrack","Choose a soundtrack for this action")
    report.update(seconds=duration,sound=spec,audio=AUDIO if source else "PCM16 stereo 48 kHz")
    if args.get("dry_run"):
        return dict(report,dry_run=True)
    directory = Path(tempfile.mkdtemp(prefix=action+"-",dir=takes))
    dest = directory/(("scored" if source else "sound")+suffix)
    with Machine() as machine: produce(spec,dest,source)
    receipt = directory/"receipt.json"
    report.update(file=str(dest),receipt=str(receipt),take=directory.name,machine=machine.told(),elapsed=round(perf_counter()-start,3))
    receipt.write_text(json.dumps(report,indent=2)+"\n")
    return dict(report,sound=summary(spec))
