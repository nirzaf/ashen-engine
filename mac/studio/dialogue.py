"""Optional local speech, dialogue automation and bounded stereo room tails."""
from difflib import get_close_matches
from functools import cache
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import media

from .orchestra import RATE
from .schema import Problem


SAY = "/usr/bin/say"
ROOMS = ("dry","studio","hall")
CHECK = "Check the installed macOS speech voice"     # Linux reads lines with espeak-ng and says so in its own words
MISSING = "Use macOS with an installed speech voice"


@cache
def voices():
    """The installed voices, by the names a person would type. Daniel is also Daniel (English (UK))."""
    told = subprocess.run([SAY,"-v","?"],capture_output=True,text=True,timeout=35).stdout
    full = re.findall(r"(?m)^(.+?)\s+[a-z]{2,3}[_-]\w+\s+#",told)
    return {name.casefold():v for v in reversed(full) for name in (v.partition(" (")[0],v)}


def voiced(name, field):
    """The installed voice of that name. The system would read the line in another one without a word."""
    if name is None or name.casefold() in voices():
        return name and voices()[name.casefold()]
    near = [voices()[n] for n in get_close_matches(name.casefold(),voices(),5,.5)]
    raise Problem(field,f"No voice called {name} on this Mac. "+("Close to it: "+", ".join(dict.fromkeys(near))+". " if near else "")+"say -v '?' lists them, and System Settings adds more under Spoken Content")


def stretch(speech, n):
    """Fit speech to n samples at the same pitch. Overlap short windows where their waves line up."""
    size,hop,search = 1920,960,300
    window = .5-.5*np.cos(2*np.pi*np.arange(size)/size)
    ratio = len(speech)/n
    # The last window begins up to a hop past the end, which is `ratio` hops of the speech.
    padded = np.r_[np.zeros(size+search),speech,np.zeros(int(np.ceil(hop*ratio))+2*size+search)]
    out = np.zeros(n+2*size)
    follow = None
    for at in range(0,n+hop,hop):
        # The middle of each window keeps its place in the phrase.
        first = round(at*ratio)+hop
        if follow is not None:
            region = padded[first:first+size+2*search]
            energy = np.convolve(region**2,np.ones(size),"valid")
            first += int(np.argmax(np.correlate(region,padded[follow:follow+size],"valid")/np.sqrt(energy+1e-9)))
        else:
            first += search
        out[at:at+size] += window*padded[first:first+size]
        follow = first+hop
    return out[hop:hop+n]


def synthesized(text, voice, folder):
    """The file the system voice reads the text into."""
    path = Path(folder)/"line.aiff"
    subprocess.run([SAY,*(["-v",voice] if voice else []),"-o",path,"-f","-"],input=text.encode("utf-8"),
                   capture_output=True,timeout=35,check=True)
    return path


def spoken(line, field):
    """Feed plain text to the installed system voice, never shell syntax or paths."""
    voice = voiced(line.get("voice"),field)
    # Trim the synthesizer's preroll and trailing pause before matching phrase duration.
    with tempfile.TemporaryDirectory() as tmp:
        try:
            samples = media.sound(synthesized(line["text"],voice,tmp),RATE,seconds=60).sum(axis=1)*np.sqrt(.5)
        except (OSError,subprocess.SubprocessError,RuntimeError,Problem) as exc:
            raise Problem(field,CHECK) from exc
    active = np.flatnonzero(np.abs(samples)>.001)
    if not len(active):
        raise Problem(field,f"The installed system voice returned silence. {CHECK} and the text.")
    samples = samples[max(0,active[0]-480):active[-1]+721]
    n = round(line["duration"]*RATE)
    ratio = len(samples)/n
    if not .25<=ratio<=4:
        raise Problem(field,f"Adjust duration nearer to the spoken length of {len(samples)/RATE:.2f} seconds")
    if abs(ratio-1)>.02:
        y = stretch(samples,n)
    else:
        y = np.interp(np.linspace(0,len(samples)-1,n),np.arange(len(samples)),samples)
    rms = np.sqrt(np.mean(y*y))
    if not np.isfinite(rms) or rms<1e-6:
        raise Problem(field,"Could not fit speech into this time range")
    y *= min(.145/rms,.78/np.max(np.abs(y)))*line.get("gain",1)
    fade = min(n//2,round(.004*RATE))
    edge = np.linspace(0,1,fade)
    y[:fade] *= edge
    y[-fade:] *= edge[::-1]
    return y


def duck(blocks, dialogue, depth):
    """Anticipate the start of each phrase and use the deeper dip at overlaps."""
    pos = 0
    for block in blocks:
        end = pos+len(block)
        gain = np.ones(len(block))
        for line in dialogue:
            a = round(line["at"]*RATE)
            b = a+round(line["duration"]*RATE)
            x = [a-round(.085*RATE),a,b,b+round(.24*RATE)]
            lo,hi = max(pos,x[0]),min(end,x[-1])
            if lo>=hi or line.get("gain",1)==0:
                continue
            fade = np.interp(np.arange(lo,hi),x,[0,1,1,0])
            view = gain[lo-pos:hi-pos]
            np.minimum(view,1-depth*fade*fade*(3-2*fade),out=view)
        block *= gain[:,None]
        yield block
        pos = end


def impulse(room, seed):
    """A small room or a longer hall with distinct left and right reflections."""
    from scipy.signal import butter, sosfilt
    hall = room=="hall"
    delay,rt60 = (.026,1.46) if hall else (.006,.34)
    t = np.arange(round(rt60*RATE))/RATE
    rng = np.random.default_rng(seed)
    ir = np.empty((len(t),2))
    for side in range(2):
        tail = sosfilt(butter(2,[110,4800],btype="bandpass",fs=RATE,output="sos"),
                       rng.standard_normal(len(t)))
        tail *= np.clip((t-delay*2)/.012,0,1)*np.exp(-6.91*t/rt60)
        tail *= (.21 if hall else .09)/np.linalg.norm(tail)
        for i,scale in enumerate((1,1.48,2.16,3.39,4.11)):
            tap = round(RATE*delay*(scale+.13*((i+side)%2)))
            tail[tap] += .134*(-.79)**i
        ir[:,side] = tail
    return ir


def finish(blocks, spec):
    """Mix phrases one block at a time. Carry speech and reflections across boundaries."""
    from scipy.signal import oaconvolve
    room = spec.get("room","dry")
    ir = impulse(room,spec.get("sound_seed",633)) if room!="dry" else None
    tail = None
    pos = 0
    lines = spec.get("dialogue",[])
    pending = {}
    total = round(spec["seconds"]*RATE)
    peak = 0.
    for block in blocks:
        end = pos+len(block)
        for i,line in enumerate(lines):
            start = round(line["at"]*RATE)
            stop = start+round(line["duration"]*RATE)
            lo,hi = max(pos,start),min(end,stop)
            if hi<=lo or not line.get("gain",1):
                continue
            if i not in pending:
                pending[i] = spoken(line,f"dialogue.{i}")
            block[lo-pos:hi-pos] += pending[i][lo-start:hi-start,None]
            if hi==stop:
                del pending[i]
        if ir is not None:
            reflections = oaconvolve(.83*block+.17*block[:,::-1],ir,axes=0)
            if tail is not None:
                reflections[:len(tail)] += tail
            block += reflections[:len(block)]
            tail = reflections[len(block):].copy()
            fade = min(round(RATE*.015),len(block))
            if end==total:
                block[-fade:] *= np.linspace(1,0,fade)[:,None]
        level = np.max(np.abs(block),axis=1)
        mask = level>.8
        block[mask] *= ((.8+.12*np.tanh((level[mask]-.8)/.12))/level[mask])[:,None]
        peak = max(peak,float(np.max(np.abs(block))))
        yield block
        pos = end
    spec["generated_peak"] = round(peak,5)
