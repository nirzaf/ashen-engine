"""Data-only music and cue sheets shared by Studio, MCP and the local CLI."""
from itertools import chain
from pathlib import Path
import json
import os
import tempfile
from time import perf_counter
import wave

import numpy as np
import media
from publish import publish
from . import ways
from .effects import LENGTHS, SURFACES, layer
from .dialogue import SAY, ROOMS, duck, finish, voiced
from .orchestra import RATE, movements, notes
from .schema import Problem, SEED, array, choice, number, record, validate
from .sculpt import rotate

STYLES = ("auto","cinematic","astra","ambient","tension","effects","off")
CUE = record(dict(at=number(0,3600), kind=choice(*LENGTHS), duration=number(.02,12),
                  gain=number(0,3), pan=number(-1,1), end_pan=number(-1,1),
                  material=choice(*SURFACES),
                  count=number(1,128,"integer"), every=number(.02,3600),
                  attack=number(0,12),release=number(0,12),
                  wave=choice("sine","triangle","square","saw"),
                  pitch=number(-24,24), hz=number(20,12000), end_hz=number(20,12000)),
             "at","kind")
PART = record(dict(voice=choice("strings","brass","choir"),at=number(0,3600),
                   bpm=number(30,300),gain=number(0,3),
                   notes={"type":"string","description":"Space-separated notes in beats. D3+A3:2 - Bb3 plays a chord, a rest and a note."}),
              "voice","notes")
SURFACE = record(dict(at=number(0,3600),material=choice(*SURFACES)),"at","material")
LINE = record(dict(at=number(0,3600),duration=number(.12,30),gain=number(0,2),
                   voice={"type":"string","description":"An installed voice by its name, such as Daniel. Default is the one set on this Mac."},
                   text={"type":"string","description":"Up to 320 printable characters without square brackets."}),
              "at","duration","text")
OPTIONS = {
    "soundtrack": {**choice(*STYLES), "description":"auto accents likely cuts. astra follows The Tidal Engine. effects plays only specified parts, cues and clips."},
    "cues": {**array(CUE,0,128),"description":"Timed sound effects in seconds. Example [{\"at\":1.5,\"kind\":\"reveal\"}]."},
    "parts": array(PART,1,16),
    "surfaces": {**array(SURFACE,1,64),"description":"Timed changes of floor material for footstep cues, including repeats. Start with at=0."},
    "room": {**choice(*ROOMS),"description":"Reflections on generated music, speech and effects. Default dry."},
    "dialogue": {**array(LINE,1,32),"description":"Plain text phrases. Each needs at, duration and text. Uses the installed macOS voice."},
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
    data = {"soundtrack":value} if isinstance(value,str) else value
    validate(data,record({**OPTIONS,**LOCAL}),"SOUNDTRACK")
    return data


def capabilities():
    return dict(soundtracks=STYLES, cues=list(LENGTHS), voices=PART["properties"]["voice"]["enum"], rate=RATE,
                rooms=list(ROOMS),footstep_materials=list(SURFACES),
                dialogue=os.access(SAY,os.X_OK))


class Made(dict):
    """A cue the engine worked out from a scene, or one that was checked before with the shot it is from. There can be as many as it takes."""


def heard(data, drops, seconds, contacts):
    """The cues of steps and landings as the camera of that moment hears them.

    Each contact is (second, object, point on it in metres before the scene places it, cues). In a shot of a whole
    person, or closer, it is as loud as its cue says. Where things are smaller it is quieter, down to a tenth."""
    from .dynamics import apply_drops
    from .scene import pose
    from .view import Camera
    aspect = {"portrait":9/16,"square":1}.get(data.get("aspect"),16/9)
    rng = np.random.default_rng(633)
    out,taken = [],set()
    for t,name,point,cues in sorted(contacts,key=lambda c:c[0]):
        now = min(t,data["duration"])
        p = pose(data,now)
        apply_drops(drops,p,now)
        item = p["objects"][name]
        turn,shift = ways.frames(data,name,p)
        at = item.get("position",(0,0,0))+rotate(*item.get("rotation",()))@(point*np.asarray(item.get("scale",1)))
        spots = turn@at+shift
        view = next((c["view"] for c in reversed(data.get("cuts",[])) if c["at"]<=now),"camera")
        view = p["camera"] if view=="camera" else p["views"][view]
        camera = Camera(**{k:view[k] for k in ("eye","target","fov","roll") if k in view})
        x,_,_,depth = camera.matrix(aspect)@np.column_stack((spots,np.ones(len(spots)))).T
        # x equals the depth at the edge of the picture. Beside or behind the camera only the side counts.
        pan = .9*x/np.maximum(1e-9,np.hypot(x,depth))
        # Half the height of the picture in metres where the contact is. A shot of a whole person has 1.6 or less.
        half = np.linalg.norm(spots-camera.eye,axis=1)*np.tan(np.radians(camera.fov)/2)
        near = np.clip(1.6/np.maximum(1e-9,half),.1,1)
        for side,level in zip(pan,near):
            # Things that land together, such as copies, sound a little apart. The first stays on the mark.
            when = round(t,3)
            late = rng.uniform(.004,.05) if when in taken else 0
            taken.add(when)
            if round(t+late,5)<seconds:
                out += [Made(c,at=round(float(t+late),5),pan=round(float(side),3),
                             gain=round(float(c["gain"]*level),4)) for c in cues]
    return out


def placements(spec):
    """Resolve a surface at each actual contact, even in a repeated cue."""
    for c in spec.get("cues",[]):
        for j in range(c.get("count",1)):
            at = c["at"]+j*c.get("every",0)
            item = dict(c,at=at)
            if item["kind"]=="footstep" and "material" not in item:
                for change in spec.get("surfaces",[]):
                    if change["at"]>at+1e-9:
                        break
                    item["material"] = change["material"]
            yield item


def plan(args, seconds, default="auto", original=False):
    data = {k:v for k,v in args.items() if k in OPTIONS or k in LOCAL}
    data.setdefault("soundtrack","effects" if any(data.get(k) for k in ("parts","cues","clips","dialogue")) else default)
    made = [c for c in data.get("cues",[]) if isinstance(c,Made)]
    asked = {k:[c for c in v if not isinstance(c,Made)] if isinstance(v,list) else v for k,v in data.items()}
    validate({k:v for k,v in asked.items() if v!=[] or data[k]==[]},record({**OPTIONS,**LOCAL}),"sound")
    if not .01 <= seconds <= 3600:
        raise Problem("seconds","Choose a duration from 0.01 to 3600 seconds")
    if data["soundtrack"]=="off":
        if len(data)>1:
            raise Problem("soundtrack","Remove the audio options or choose effects")
        return None
    if "duck" in data and not data.get("dialogue"):
        raise Problem("duck","Include dialogue to lower the music during a phrase")
    for i,line in enumerate(data.get("dialogue",[])):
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
            raise Problem("dialogue","Use macOS with an installed speech voice")
        for i,line in enumerate(data["dialogue"]):
            voiced(line.get("voice"),f"dialogue.{i}.voice")
    previous = -1
    for i,change in enumerate(data.get("surfaces",[])):
        if not previous<change["at"]<seconds or (i==0 and change["at"]!=0):
            raise Problem(f"surfaces.{i}.at","Start at 0 and give increasing times before the end")
        previous = change["at"]
    for group in ("cues","clips"):
        for i,item in enumerate(data.get(group,[])):
            if item["at"]>=seconds:
                raise Problem(f"{group}.{i}.at",f"Choose a time before {seconds:g} seconds")
            if group=="clips":
                try:
                    heard = media.info(Path(item["file"]).expanduser().resolve())["sound"]
                except Problem as exc:
                    raise Problem(f"clips.{i}.file",str(exc)) from None
                if not heard:
                    raise Problem(f"clips.{i}.file","This file has no sound")
            else:
                kind = item["kind"]
                if "material" in item and kind!="footstep":
                    raise Problem(f"cues.{i}.material","Use material only for footsteps")
                if ("hz" in item or "end_hz" in item) and kind not in ("tone","laser","noise"):
                    raise Problem(f"cues.{i}.hz","Use frequency controls on tone, laser or noise")
                if "wave" in item and kind not in ("tone","laser"):
                    raise Problem(f"cues.{i}.wave","Use wave on a tone or laser")
                if kind=="rise" and not item["at"]:
                    raise Problem(f"cues.{i}.at","A rise ends at its cue time. Choose a time above 0")
                if item.get("count",1)>1 and "every" not in item:
                    raise Problem(f"cues.{i}.every","Set seconds between repeats")
                if item["at"]+(item.get("count",1)-1)*item.get("every",0)>=seconds:
                    raise Problem(f"cues.{i}.count","Last repeat must start before the end")
    if sum(c.get("count",1) for c in data.get("cues",[]))-len(made)>512:
        raise Problem("cues","Use at most 512 sounds including repeats")
    if "surfaces" in data or any("material" in c for c in data.get("cues",[])):
        counts = {}
        for cue in placements(data):
            if cue["kind"]=="footstep":
                name = cue.get("material","plain")
                counts[name] = counts.get(name,0)+1
        if not counts:
            raise Problem("surfaces","Enable footsteps or add a timed footstep cue")
        data["footfall_counts"] = counts
    events = notes(data.get("parts",[]),seconds)
    if data["soundtrack"]=="effects" and not events and not any(data.get(k) for k in ("cues","clips","dialogue")):
        raise Problem("cues","Add a cue, for example --cue 0:impact")
    return dict(**data,seconds=seconds,rate=RATE,
                original="mix" if original and not args.get("replace_audio") else "replace" if original else "none")


def cuts(source, duration):
    """Find likely cuts from eight tiny gray frames a second."""
    prev = None
    peaks = []
    for i,frame in enumerate(media.frames(source,96,54,fps=8,gray=True)):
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
    return sorted(at for at,_ in sorted(peaks,key=lambda p:-p[1])[:96])


def noting(blocks, kept, before=()):
    """Pass blocks on and keep a copy of each, or of what it has more than those in `before`."""
    for i,block in enumerate(blocks):
        kept.append((block-before[i] if before else block).astype(np.float32))
        yield block


def arrange(spec, cuts=None, parts=None):
    length = spec["seconds"]
    accents = []
    explicit = list(placements(spec))
    if spec["soundtrack"]=="auto" and spec.get("effects",1):
        points = [at for at in sorted(cuts or ()) if .28<at<length-.25] or [round(length*.70,5)]
        for i,at in enumerate(points):
            if all(abs(at-e["at"])>.55 for e in explicit):
                kind = "reveal" if i==len(points)-1 and at>.7 else ("impact","flyby")[i%2]
                accents.append(dict(at=at,kind=kind,gain=.83))
        spec["automatic_cues"] = accents
    cues = sorted([*explicit,*accents],key=lambda c:c["at"])
    total = round(length*RATE)
    seed = spec.get("sound_seed",633)
    fx = spec.get("effects",1)
    events = notes(spec.get("parts",[]),length)
    music = movements(total,spec["soundtrack"],seed,spec.get("music",1),fx,events)
    dialogue = spec.get("dialogue",[])
    if dialogue:
        music = duck(music,dialogue,spec.get("duck",.72))
    if parts is not None:
        music = noting(music,parts["music"])
    blocks = layer(music,cues,fx,seed,total) if cues else music
    if parts is not None and cues:
        blocks = noting(blocks,parts["effects"],parts["music"])
    if dialogue or spec.get("room","dry")!="dry":
        return finish(blocks,spec)
    return blocks


def recorded(file, **part):
    """The sound of a file. A broken sample in it is silent, so it cannot spoil or turn down what comes after."""
    samples = media.sound(file,RATE,**part)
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
                playing[i] = start,c.get("gain",1)*recorded(file,start=c.get("trim",0),seconds=length)
        for i,(start,clip) in list(playing.items()):
            a,b = max(pos,start),min(end,start+len(clip))
            if b>a:
                block[a-pos:b-pos] += clip[a-start:b-start]
            if start+len(clip)<=end:
                del playing[i]
        yield block
        pos = end


def limited(blocks, ceiling=.92, ahead=240):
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
    points = cuts(source,seconds) if spec["soundtrack"]=="auto" and spec.get("effects",1) else None
    original = recorded(source,seconds=seconds) if spec["original"]=="mix" else None
    media.join([source],dest,sound=mixed(spec,points,original))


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


def summary(spec):
    """Keep long cue sheets in the receipt and out of the agent's context."""
    result = spec.copy()
    for key in ("cues","automatic_cues","clips","parts","dialogue","surfaces"):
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
        suffix = ".mkv" if suffix in (".mkv",".webm",".avi") else ".mov" if suffix==".mov" else ".mp4"
        report.update(source_film=str(source),video=video,video_copy=True)
        default = "auto"
    else:
        source, duration, original, suffix = None,args["seconds"],False,".wav"
        default = "cinematic"
    spec = plan(args,duration,default,original)
    if not spec:
        raise Problem("soundtrack","Choose a soundtrack for this action")
    report.update(seconds=duration,sound=spec,audio=AUDIO if source else "PCM16 stereo 48 kHz")
    if args.get("dry_run"):
        return dict(report,dry_run=True)
    directory = Path(tempfile.mkdtemp(prefix=action+"-",dir=takes))
    dest = directory/(("scored" if source else "sound")+suffix)
    produce(spec,dest,source)
    receipt = directory/"receipt.json"
    report.update(file=str(dest),receipt=str(receipt),take=directory.name,elapsed=round(perf_counter()-start,3))
    receipt.write_text(json.dumps(report,indent=2)+"\n")
    return dict(report,sound=summary(spec))
