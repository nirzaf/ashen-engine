"""Sample-addressed instruments and stereo rendering at 48 kHz."""
from functools import lru_cache
from math import pi, sqrt, ceil
import re
import numpy as np
from .crew import flow
from .filters import band, folded
from .schema import Problem, UNIT, array, choice, number, record
from .threads import batches, together

RATE = 48000
PIECE = 16384                                # samples that are worth a thread of their own and stay near its core


def notes(parts, seconds):
    """Parse space-separated chords once per timeline. A suffix sets beats."""
    events = []
    for i, part in enumerate(parts):
        key = f"parts.{i}.notes"
        start = part.get("at",0)
        if len(part["notes"])>8192:
            raise Problem(key,"Use at most 8192 characters per part")
        before = len(events)
        for token in part["notes"].split():
            chord, sep, beats = token.partition(":")
            if sep and not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)",beats):
                raise Problem(key,"Put a beat length after the colon, for example D4:1.5")
            duration = float(beats or 1)*60/part.get("bpm",120)
            if not .08 <= duration <= 12:
                raise Problem(key,"Each note or rest must last 0.08 to 12 seconds")
            if chord!="-":
                if start >= seconds-1e-8:
                    raise Problem(key,f"{token} begins after the available audio. Shorten the part")
                pitches = []
                for note in chord.split("+"):
                    match = re.fullmatch(r"([A-G])([#b]?)([1-7])",note)
                    if not match:
                        raise Problem(key,"Use A–G in octaves 1–7, # or b, + for chords and - for rests. Try D3+A3:2 - Bb3")
                    letter, accidental, octave = match.groups()
                    midi = (int(octave)+1)*12 + dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[letter]
                    pitches.append(midi+{"#":1,"b":-1,"":0}[accidental])
                if len(pitches)>6 or len(events)>=1024:
                    raise Problem(key,"Use up to six pitches per chord and 1024 note events per mix")
                voice = instrument(part["voice"])
                events.append((start,duration,voice,pitches,part.get("gain",1)))
            start += duration
        if len(events)==before:
            raise Problem(key,"Add a note, for example D4")
    return events


def astra(job):
    """The original fixed score and performance, including its random draw order."""
    from numpy import sin, exp, sqrt, clip, log2
    a,b,total,seed,music,effects = job
    rate = RATE
    offset,end = max(0,a-4*rate),min(total,b+rate)
    length = end-offset
    duration = total/rate
    whole = length==total
    rng = np.random.default_rng(seed)
    scale = duration/17.5
    tau = 2*pi
    time = np.arange(offset,end)/rate
    stage = np.zeros((length,2))
    close = np.zeros_like(stage)
    wind = np.zeros_like(stage)

    def noise(sl,lo,hi,source=None):
        size = sl.stop-sl.start
        if whole:
            x = band(source if source is not None else rng.normal(size=size),lo,hi,rate)
            return x/max(1e-8,sqrt(np.mean(x*x)))
        # For an extended take, each noise layer has a seekable stream. Warm the
        # filter before the interval and use fixed power across all blocks.
        bits = np.random.PCG64(rng.integers(2**63))
        if not size:
            return np.empty(0)
        bits.advance(offset+sl.start)
        x = np.random.Generator(bits).random(size+4096)-.5
        return band(x,lo,hi,rate)[4096:]*sqrt(6*rate/(hi-lo))

    def ramp(x):
        u = clip(x,0,1)
        return u*u*(3-2*u)

    def span(at, seconds):
        start = min(length,max(0,round(at*rate)-offset))
        stop = max(start,min(length,round(at*rate)-offset+round(seconds*rate)))
        return slice(start,stop), time[start:stop]-at

    def place(track, section, wave, pan):
        track[section,0] += wave*sqrt(1-pan)
        track[section,1] += wave*sqrt(1+pan)

    # Build a periodic pressure wave from a formant envelope. Two tables
    # let the bright partials open independently of the fundamental.
    def tables(hz, family, rng):
        k = np.arange(1, min(120,int(14900/hz))+1)
        f = k*hz
        def peak(center, width):
            return exp(-.5*(log2(f/center)/width)**2)
        if family == 'bow':
            spectrum = (.32+peak(430,.39)+.54*peak(1070,.34)+1.08*peak(2620,.32))/k**.89
        elif family == 'air':
            spectrum = (.035+peak(660,.20)+.55*peak(1110,.17)+.27*peak(2770,.14))/k**.72
        else:
            spectrum = (.34+peak(254,.59)+.68*peak(750,.55)+.32*peak(1450,.36))/k**.81
        harmonics = spectrum*np.exp(1j*rng.uniform(-pi,pi,len(k)))
        def table(spectrum):
            samples = np.fft.irfft(np.r_[0j,spectrum],n=4096)
            return np.r_[samples,samples[0]]
        soft = table(harmonics*exp(-(f/810)**2))
        loud = table(harmonics)
        gain = np.std(loud)
        return soft/gain, loud/gain

    def section(voice, at, duration, pitches, level, attack, fall, swell, rng=rng):
        sl, x = span(at,duration)
        if (whole and len(x)<2) or not music:
            return
        slide = .0023*min(1,duration/.8)                       # a quick note has no time to slide up to its pitch
        players = 7 if voice!='horn' else 5
        chairs, waves = [], []
        for row, note in enumerate(pitches):
            freq = 440*2**((note-69)/12)
            waves.append(tables(freq,voice,rng))
            for i in range(players):
                # Individual tuning, breath, bow pressure, vibrato and portamento.
                pan = (i/(players-1)-.5)*1.42 + rng.uniform(-.1,.1)
                bow = rng.uniform(.69,1.22)
                phase = rng.uniform(0,tau)
                late = rng.uniform(.0,.071)
                detune = rng.normal(0,.0035 if voice=='air' else .0024)
                chairs.append((row*4097,freq,pan,bow,phase,late,detune,rng.uniform(4.23,5.72),rng.random()))
        if not x.size: return
        table,freq,pan,bow,phase,late,detune,pulse,turn = np.array(chairs).T[:,:,None]
        table = table.astype(np.int32)
        soft, bright = np.concatenate(waves,axis=1)

        # Every player is a function of the time alone. So one core plays them all for a short while, and other cores what follows.
        def bars(piece):
            t = x[piece]
            bloom = ramp(t/(duration*.8))**swell
            age = np.maximum(0.,t-late)
            amp = ramp(age/(attack*bow))*ramp((duration-t)/fall)
            amp *= (.49+.51*bloom)*(.91+.09*sin(age*6.3*bow+phase))
            pitch = age*(1+detune)-slide*(1-exp(-age*13))
            pitch += .00019*sin(3.7*age+phase)+.00011*sin(tau*pulse*age+phase)*ramp(age/.5)
            idx = ((freq*pitch+turn)%1)*4096
            ix = idx.astype(np.int32)
            u = idx-ix
            ix += table
            a = soft[ix]+(soft[ix+1]-soft[ix])*u
            b = bright[ix]+(bright[ix+1]-bright[ix])*u
            sheen = (.27+.69*bloom) if voice=='horn' else (.5+.43*bloom)
            tone = (a+(b-a)*sheen)*amp*level/sqrt(len(chairs))
            here = slice(sl.start+piece.start,sl.start+piece.start+len(t))
            for wave, side in zip(tone,pan[:,0]):
                place(stage,here,wave,side)
        together(bars,batches(len(x),PIECE))

    # Skin and shell have different inharmonic modes. Offset the paired
    # strokes by a few milliseconds, with a short burst of stick noise.
    def drum(at, hz, strength, pan):
        sl,x = span(at,1.85)
        if whole and len(x)<2:
            return
        body = np.zeros_like(x)
        for j,ratio in enumerate((1,1.51,1.91,2.37,2.96,3.76,4.62)):
            phase = tau*ratio*hz*(x+.011*(1-exp(-x*31)))
            body += sin(phase+rng.uniform(-.7,.7))*exp(-x*(3+j*1.67))/(1+j*.52)
        crack = noise(sl,180,3600)
        head = noise(sl,63,310)
        wave = body+.33*crack*exp(-x*44)+.42*head*exp(-x*7.9)
        place(stage,sl,strength*wave*ramp(x/.004)*ramp((1.85-x)/.15),pan)

    # The world moves past the camera. Direction, width and pitch of
    # each pass are tied to a picture event, including the final pull-in.
    def passby(at, width, level, direction):
        sl,x = span(max(0.,at-3*width),6*width)
        q = (time[sl]-at)/width
        gust = rng.normal(size=x.size) if whole else None
        roar = noise(sl,66,460,gust)+.46*noise(sl,480,2700,gust)
        whistle = sin(tau*(196*x-76*width*np.log(np.cosh(q))))
        motion = level*(roar+.39*whistle)*exp(-q*q*1.7)
        place(wind,sl,motion,direction*.94*np.tanh(2.7*q))

    def bass(at,dur,hz,gain):
        sl,x = span(at,dur)
        phase = tau*hz*(x-.002*sin(x*4.2))
        env = ramp(x/.19)*ramp((dur-x)/min(1.5,dur*.32))
        place(close,sl,gain*env*(sin(phase)+.49*sin(2*phase)+.19*sin(3*phase)),0)

    def score(voice, at, dur, notes, level, attack, fall, swell):
        section(voice, at*scale, dur*scale, notes, level, attack*scale, fall*scale, swell)
    # A low D under the shoreline. Open the harmony a section at a time.
    score('bow',0,4.0,[38,45,50],.074,.88,.86,1.5)
    score('air',.38,3.48,[62,69],.038,1.48,.52,1)
    score('horn',1.24,2.64,[38,45],.080,.78,.63,2)
    score('horn',3.43,3.33,[34,41,46,50],.097,.25,.67,1.9)
    score('bow',3.45,3.49,[53,57,62,69],.063,.59,.81,1)
    score('air',5.09,2.38,[65,72],.044,.92,.69,1)
    score('bow',6.4,3.74,[41,48,53,57,60],.086,.34,.85,1.3)
    score('air',6.46,3.52,[69,72,77],.058,.62,.79,1.6)
    score('horn',6.48,2.7,[41,48,53],.08,.29,1.2,.8)
    score('horn',9.4,2.84,[36,43,50,55],.105,.31,.21,2)
    score('bow',9.2,3.08,[48,55,62,64,69],.087,.38,.18,2.2)
    score('bow',10.28,1.97,[72,74,76,81],.041,1.12,.15,2)
    # A sudden break, then a major third above the returning D.
    score('horn',12.49,4.74,[38,45,50,54,57],.156,.19,1.95,.67)
    score('bow',12.51,4.91,[50,57,62,66,69],.105,.34,1.36,.64)
    score('air',12.59,4.86,[62,69,76],.076,.6,1.6,.92)
    score('bow',13.91,3.45,[69,74,81],.047,.56,1.29,.7)
    # Tuned subwoofer glissandi reinforce the bass on small speakers via
    # the second and third harmonics. Keep this band centred and dry.
    for at,dur,hz,gain in [(0,3.8,36.708,.115),(3.48,3.3,29.135,.137),
                           (6.49,3.37,43.654,.123),(9.49,2.8,32.703,.148),
                           (12.49,4.96,36.708,.193)]:
        bass(at*scale,dur*scale,hz,gain*music)
    stage *= music
    for i,at in enumerate((3.5,4.25,4.63,5.,5.75,6.13,6.5,7.25,8.,8.75,9.12,
                           9.5,10.25,10.62,11.,11.37,11.56,11.75,11.94)):
        gain = (.144 if i in (0,6,11) else .077)*(.82+.23*sin(i*1.3))
        at *= scale
        gain *= music
        drum(at, 74+(i%3)*12, gain,(-1)**i*.52)
        drum(at+.024, 103+(i%4)*14, gain*.53,(-1)**(i+1)*.44)
    base_stage = stage.copy()
    base_close = close.copy()
    for at,gain in ((.22,.56),(3.49,.86),(6.49,1.),(9.49,.86),(12.5,1.24),(14.03,.59)):
        at *= scale
        sl,x = span(at,3.)
        thud = sin(tau*(32*x+3.06*(1-exp(-18*x))+.91*(1-exp(-4*x))))
        place(close,sl,.41*gain*thud*ramp(x/.009)*exp(-x*2.51),0)
        drum(at+.008,52,.212*gain,.22)
        drum(at+.041,64,.113*gain,-.26)
        for side in (-1,1):
            thunder = noise(sl,33,156)
            dust = noise(sl,350,7100)
            wave = (.084*thunder*exp(-2.6*x)+.037*dust*exp(-3.8*x))*gain*ramp(x/.014)
            place(wind,sl,wave,side)
    for cue in ((3.47,.62,.076,1),(4.31,.33,.026,-1),(5.18,.26,.029,1),
                (6.39,.48,.098,-1),(6.98,.16,.053,1),(7.5,.28,.092,-1),
                (7.86,.14,.063,1),(8.33,.42,.064,1),(9.44,.48,.105,-1),
                (10.7,.78,.061,1),(11.95,.37,.125,-1),(14.35,.87,.04,1)):
        passby(cue[0]*scale,cue[1]*scale,*cue[2:])
    for side in (-1,1):
        air = noise(slice(0,length),1100,9800)
        surf = noise(slice(0,length),90,665)
        tide = .032*exp(-((time/scale-1.65)/1.37)**2)+.022*exp(-((time/scale-15.2)/1.68)**2)
        rise = ramp((time/scale-9.85)/2.3)**3
        wash = (surf+.37*air)*tide + rise*(.084*air+.058*surf)*ramp((12.24-time/scale)/.15)
        place(wind,slice(None),wash,side)
        for i in range(12):
            at = (3.5+.25*i+.015*side)*scale
            sl,x = span(at,.25)
            tick = noise(sl,760,6200)*exp(-x*104)
            place(stage,sl,.069*tick*ramp(x/.001),side)
        for _ in range(58):
            sl,x = span(rng.uniform(6.55,8.63)*scale,.24)
            chips = noise(sl,1800,9400)
            place(wind,sl,.022*chips*ramp(x/.002)*exp(-x*rng.uniform(20,90)),side)
    if effects != 1:
        stage = base_stage+(stage-base_stage)*effects
        close = base_close+(close-base_close)*effects
    wind *= effects
    del base_stage, base_close
    # A distant hall with staggered first reflections and diffuse tails.
    mix = stage+close+wind
    hall_t = np.arange(3*rate)/rate
    for ch in range(2):
        tail = band(rng.normal(size=len(hall_t)),128,5100,rate)
        tail *= exp(-hall_t*2.62)*ramp((hall_t-.037)/.075)
        tail /= np.linalg.norm(tail)
        for j,ms in enumerate((27,42,59,81,105,133)):
            tail[round((ms+ch*(j%3+1))*rate/1000)] += .42*.83**j
        send = stage[:,ch]*.77+stage[:,1-ch]*.23+.37*wind[:,ch]
        mix[:,ch] += .43*folded(send,tail)[:length]

    clock = time/scale
    hush = 1-.986*ramp((clock-12.09)/.17)*ramp((12.505-clock)/.028)
    mix *= hush[:,None]
    mix *= (ramp(time/min(.16,duration*.1))*ramp((duration-time)/min(.79,duration*.25)))[:,None]
    mix = band(mix,24,17200,rate)
    # Linked stereo gain keeps low impacts centred and gives the AAC encoder headroom.
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    peak = maximum_filter1d(np.max(np.abs(mix),axis=1),size=4801)
    # Leave space for the reveal. The opening is distant, each cut moves
    # closer, and the full ensemble arrives on the downbeat after the break.
    ride = np.interp(time/scale, [0,.22,.7,2.9,3.5,4.2,6.5,8.,9.5,10.1,12.1,12.5,14.4,17.5],
                     [.60,.82,.49,.61,.94,.70,.97,.72,.92,.66,.93,1.12,1.,.76])
    gain = uniform_filter1d(1/np.maximum(.94,peak),size=2401)
    return (.94*np.tanh(mix*(gain*ride)[:,None]*1.26))[a-offset:b-offset].copy()


# Peak triples are Hz, width in octaves and level. Mode triples are ratio, level and decay in seconds.
BASE = dict(slope=1.1, odd=False, floor=1., formants=[], ratios=[], cutoff=3800, closed=550,
            attack=.025, hold=.06, fall=.32, sustain=.74, release=.23, glide=0, vibrato=0,
            players=1, detune=0, width=.42, drive=0, breath=0, drop=0, burst=0)
INSTRUMENTS = {
    "strings":dict(slope=.89,floor=.32,formants=[[430,.39,1],[1070,.34,.54],[2620,.32,1.08]],
                   attack=.32,hold=.38,fall=.87,release=.54,players=4,detune=5,width=.82,
                   glide=38,vibrato=6,cutoff=8600,closed=1050,breath=.016),
    "brass":dict(slope=.81,floor=.34,formants=[[254,.59,1],[750,.55,.68],[1450,.36,.32]],
                 attack=.15,hold=.22,release=.32,players=3,detune=4,width=.64,
                 glide=48,vibrato=3,cutoff=6200,closed=760),
    "choir":dict(slope=.72,floor=.035,formants=[[660,.2,1],[1110,.17,.55],[2770,.14,.27]],
                 attack=.48,hold=.4,fall=1,release=.65,players=4,detune=7,width=.92,
                 glide=41,vibrato=8,cutoff=7400,closed=980,breath=.04),
    "bass":dict(slope=1.25,closed=174,cutoff=950,attack=.009,hold=.018,fall=.16,drive=.64,width=0,glide=14),
    "pulse":dict(slope=.85,odd=True,attack=.007,hold=.026,fall=.15,sustain=.38,
                 cutoff=3400,closed=310,players=2,detune=6,drive=.32,release=.085),
    "glass":dict(ratios=[[1,1,2.4],[2.003,.37,1.8],[3.97,.22,1.1],[6.21,.16,.6],[9.2,.11,.22]],
                 attack=.014,release=.64,cutoff=12000,width=.86),
    "bell":dict(ratios=[[.5,.48,3],[1,1,2.8],[1.19,.43,1.7],[1.51,.36,2],[2.01,.7,1.4],[2.72,.33,.87],[4.12,.26,.45]],
                cutoff=9600,attack=.004,release=.81,burst=.14),
    "felt":dict(ratios=[[1,1,1.7],[2.001,.56,1],[3.006,.32,.66],[4.014,.14,.42],[5.03,.11,.3],[6.06,.07,.24]],
                attack=.005,release=.37,burst=.065,players=2,detune=2),
    "metal":dict(ratios=[[1,1,8],[1.034,.51,6],[1.41,.35,4],[2.63,.49,7],[4.71,.33,5],[6.86,.18,4],[9.53,.23,6]],
                 attack=.58,hold=.64,fall=1.6,release=.7,vibrato=13,glide=-53,breath=.072,width=.84),
    "organ":dict(slope=1.27,formants=[[960,.42,.92]],attack=.045,release=.41,players=2,detune=2,width=.75),
    "reed":dict(slope=1.02,odd=True,formants=[[1250,.37,1.25]],vibrato=10,breath=.052,attack=.076,glide=20),
    "reverse":dict(reverse=True,slope=.88,attack=12,hold=0,fall=.02,release=.092,glide=110,vibrato=6,
                   players=3,detune=11,width=1,breath=.14,closed=160,cutoff=4700),
    "sub":dict(slope=1.79,cutoff=310,closed=135,players=2,detune=3,width=0,attack=.24,release=.7),
    "drum":dict(ratios=[[1,1,.32],[1.51,.49,.21],[1.91,.32,.15],[2.37,.28,.13],[3.76,.17,.08]],
                drop=1.22,burst=.68,attack=.003,hold=.02,fall=.26,sustain=.08,release=.1,width=0),
    "iron":dict(ratios=[[1,1,.34],[1.47,.7,.24],[2.88,.47,.13],[4.27,.56,.22],[6.91,.45,.17],[10.4,.29,.08]],
                attack=.002,drop=.12,burst=.42,cutoff=7800),
    "tick":dict(ratios=[[1,1,.031],[2.41,.67,.017]],attack=.001,burst=.94,drop=.34,cutoff=9300,width=.83),
    "heartbeat":dict(double=True,ratios=[[1,1,.12],[1.94,.31,.08]],drop=.6,attack=.012,burst=.09,width=0,cutoff=260),
}


def triple(a,b,c):
    return dict(array({}),prefixItems=[a,b,c])



FIELDS = record(dict(like=choice(*INSTRUMENTS), slope=number(0,5), odd={"type":"boolean"}, double={"type":"boolean"}, reverse={"type":"boolean"}, floor=number(0,4),
                     formants=array(triple(number(20,16000),number(.01,5),number(0,8)),0,12),
                     ratios=array(triple(number(.05,100),number(0,8),number(.005,60)),0,32),
                     cutoff=number(30,16000),closed=number(30,16000),sustain=UNIT,
                     **dict.fromkeys(("attack","hold","fall","release"),number(0,60)),
                     glide=number(-600,600), vibrato=number(0,100), players=number(1,12,"integer"),
                     detune=number(0,100), width=UNIT, drive=number(0,4), breath=UNIT, drop=number(0,5), burst=UNIT))
VOICE = {"anyOf":[choice(*INSTRUMENTS),FIELDS],"description":"Use an instrument name or its fields. Try felt or a bell with a short release."}


def instrument(value):
    if isinstance(value,str):
        value = dict(like=value)
    return {**BASE,**INSTRUMENTS.get(value.get("like"),{}),**value}


def ramp(x):
    u = np.clip(x,0,1)
    return u*u*(3-2*u)


@lru_cache(1)
def air():
    # Address the filtered noise by sample, including for a note that began in an earlier block.
    return band(np.random.default_rng(581).standard_normal(1<<19),350,5900,RATE)*2


def spectrum(v, hz, limit, rng):
    """Drive the periodic wave before the final spectral cut, at high table resolution."""
    k = np.arange(1,min(161,ceil(limit/hz)),2 if v["odd"] else 1)
    f = k*hz
    a = np.full(len(k),float(v["floor"]))
    for centre,width,gain in v["formants"]:
        a += gain*np.exp(-.5*(np.log2(f/centre)/width)**2)
    a = a/k**v["slope"]*np.exp(1j*rng.uniform(-pi,pi,len(k)))
    def table(cut):
        gains = np.zeros(2049,complex)
        gains[k] = a*np.exp(-(f/max(hz,cut))**2)
        wave = np.fft.irfft(gains)
        if v["drive"]:
            wave = np.tanh(wave*v["drive"]/max(1e-10,wave.std()))
            gains = np.fft.rfft(wave)
            gains[min(321,ceil(limit/hz)):] = 0
            gains[0] = 0
            wave = np.fft.irfft(gains)
        return wave
    bright,soft = table(v["cutoff"]),table(v["closed"])
    return np.stack([soft,bright-soft],axis=1)/max(1e-10,bright.std())


def sound(stage, offset, event):
    start,n,v,pitches,gain,seed,swell = event
    lo,hi = max(offset,start),min(start+n,offset+len(stage))
    if lo>=hi or not gain:
        return
    x = np.arange(lo-start,hi-start)/RATE
    dur = (n-1)/RATE
    out = stage[lo-offset:hi-offset]
    rng = np.random.default_rng(seed)
    attack = min(v["attack"],.35*dur)
    release = min(v["release"],.36*dur)
    if swell or v.get("reverse"):
        release = min(.09 if swell else v["release"],dur*.2)
        attack = dur-release
    up = ramp(x/max(.001,attack))
    down = ramp((dur-x)/max(.002,release))
    decay = np.exp(-np.maximum(0,x-attack-v["hold"])/max(.001,v["fall"]))
    env = up*down*(v["sustain"]+(1-v["sustain"])*decay)
    opened = up*decay*down
    players = v["players"]
    env *= gain/sqrt(len(pitches)*players)
    if v["burst"] or v["breath"]:
        noise = air()[(np.arange(lo-start,hi-start)+seed) & (len(air())-1)]
        out += (env*noise*(v["breath"]+v["burst"]*np.exp(-x*54)))[:,None]
    # Integrate the pitch law analytically. Allow for its highest instantaneous frequency.
    t = x
    if v["drop"]:
        t = t+v["drop"]*(1-np.exp(-x*31))/31
    if v["glide"]:
        t = t-(1-2**(-v["glide"]/1200))*(1-np.exp(-x*13))/13
    limit = 15500/(1+v["drop"]+max(0,2**(-v["glide"]/1200)-1)+.00065*(v["detune"]+v["vibrato"]))
    for p in pitches:
        hz = 440*2**((p-69)/12)
        if not v["ratios"]:
            bank = spectrum(v,hz,limit,rng)
        for i in range(players):
            side = 2*i/(players-1)-1 if players>1 else rng.uniform(-.63,.63)
            pan = side*v["width"]*.88
            age = t
            if players>1:
                age = age+x*(.00057*v["detune"]*(.78*side+.22*rng.uniform(-1,1)))
            if v["vibrato"]:
                rate = rng.uniform(26,36)
                age = age+(.00057*v["vibrato"]/rate)*np.sin(rate*x+rng.uniform(-pi,pi))
            if v["ratios"]:
                wave = np.zeros_like(x)
                power = 0.
                for ratio,amp,life in v["ratios"]:
                    f = hz*ratio
                    if f>=limit:
                        continue
                    amp = amp**(1/(1+.42*v["drive"]))
                    a = amp*np.exp(-(f/max(hz,v["cutoff"]))**2)
                    b = amp*np.exp(-(f/max(hz,v["closed"]))**2)
                    power += a*a
                    phase = rng.uniform(-.4,.4) if not i else rng.uniform(-pi,pi)
                    wave += np.sin(2*pi*f*age+phase)*np.exp(-x/life)*(b+(a-b)*opened)
                wave *= sqrt(2/max(.01,power))
            else:
                phase = (hz*age+rng.random()+1)*4096
                ix = phase.astype(np.intp)
                u = phase-ix
                soft,delta = bank.T
                a,b = ix & 4095,(ix+1) & 4095
                wave = soft[a]*(1-u)+soft[b]*u+(delta[a]*(1-u)+delta[b]*u)*opened
            wave *= env
            out[:,0] += wave*sqrt(1-pan)
            out[:,1] += wave*sqrt(1+pan)


@lru_cache(4)
def room(seed, space, n):
    """Stereo early reflections and a diffuse tail. Also shape the centre and sides."""
    from scipy.fft import rfft, irfft, rfftfreq
    rng = np.random.default_rng(seed)
    t = np.arange(round(1.45*RATE))/RATE
    tails = []
    for ch in range(2):
        tail = band(rng.standard_normal(len(t)),180,4300,RATE)
        tail *= ramp((t-.027)/.06)*np.exp(-t*(10-5.7*space))
        tail /= np.linalg.norm(tail)
        for j,ms in enumerate((24,39,52,76,101,136)):
            tail[round((ms+ch*(j%3+1))*RATE/1000)] += .36*.84**j
        tails.append(rfft(tail*(.11+.52*space),n))
    # Bound both sides of the EQ impulse. No wrap from the far edge of
    # the transform can reach the output or its loudness window.
    radius = 4096
    def response(gain):
        impulse = np.roll(irfft(gain),radius)
        impulse *= ramp((radius-abs(np.arange(-radius,radius)))/(radius*.4))
        return rfft(np.roll(np.pad(impulse,(0,n-2*radius)),-radius))
    f = rfftfreq(2*radius,1/RATE)
    eq = ramp((f-16)/20)*(1-.36*ramp((f-1400)/900)*ramp((6200-f)/1700))*ramp((16000-f)/1800)
    return tails[0],tails[1],response(eq),response(eq*ramp((f-95)/115))


# 1.45 s hall, 86 ms EQ, 410 ms of gain on either side and filter settling time.
HISTORY, LOOKAHEAD = round(2.1*RATE),round(.55*RATE)


def block(job):
    """Read the full impulse history and the gain window, then keep only this interval."""
    from scipy.fft import rfft, irfft, next_fast_len
    from scipy.ndimage import uniform_filter1d
    a,b,total,events,seed,space,hit,music = job
    start,end = a-HISTORY,b+LOOKAHEAD
    n = next_fast_len(end-start,real=True)
    stage = np.zeros((2,n))
    def play(piece):
        for event in events:
            sound(stage[:,piece].T,start+piece.start,event)

    together(play,batches(end-start,2*RATE))
    left,right,mid,side = room(seed,space,n)
    l,r = rfft(stage)
    l,r = l+left*(.77*l+.23*r), r+right*(.77*r+.23*l)
    center,spread = .5*(l+r)*mid,.5*(l-r)*side
    y = irfft(np.stack([center+spread,center-spread]),n)
    keep = slice(a-start,b-start)
    t = np.arange(a,b)/RATE
    length = total/RATE
    gain = music*ramp(t/min(.048,.1*length))*ramp(((total-1)/RATE-t)/min(length*.16,1.18))
    if hit is not None:
        # Give the lowest octave less say in the level ride.
        weighted = band(y.T,57,14500,RATE).T
        power = .25*(y[0]**2+y[1]**2+weighted[0]**2+weighted[1]**2)
        power = uniform_filter1d(power,size=round(.82*RATE))[keep]
        gain *= np.clip(.166/np.sqrt(np.maximum(1e-8,power)),.45,3.5)**.79
        gain *= .71+.29*ramp(t/max(.01,hit))
        breath = min(.49,hit*.21)
        gain *= 1-.987*ramp((t-hit+breath)/max(.001,breath*.36))*ramp((hit-t)/.024)
    mix = (y[:,keep]*gain).T.copy()
    return soften(mix)


def soften(mix):
    peak = np.maximum(abs(mix[:,0]),abs(mix[:,1]))
    mask = peak>.61
    mix[mask] *= ((.61+.19*np.tanh((peak[mask]-.61)/.19))/peak[mask])[:,None]
    return mix


def movements(samples, score, seed, music, effects, parts, events, fixed=False):
    """A single ordered event list. Notes have their own clocks, including their release."""
    written = [(round(at*RATE),round(dur*RATE),voice,pitches,.145*gain,seed+3401+j,False)
               for j,(at,dur,voice,pitches,gain) in enumerate(parts)]
    if not fixed and not score:
        events, written = written, []
    if fixed:
        step = samples if samples<=23*RATE else 12*RATE
        jobs = [(a,min(a+step,samples),samples,seed,music,effects) for a in range(0,samples,step)]
        for (a,b,*_),y in zip(jobs,flow(astra,jobs)):
            if parts and music:
                y = soften(y+block((a,b,samples,written,seed,.58,None,music)))
            yield y
        return
    if not music or not (events or written):
        for pos in range(0,samples,12*RATE):
            yield np.zeros((min(12*RATE,samples-pos),2))
        return
    jobs = []
    events.sort(key=lambda e:e[0])
    live = []
    i = 0
    for a in range(0,samples,8*RATE):
        b = min(samples,a+8*RATE)
        while i<len(events) and events[i][0]<b+LOOKAHEAD:
            live.append(events[i])
            i += 1
        live = [e for e in live if e[0]+e[1]>a-HISTORY]
        jobs.append((a,b,samples,live,seed,score.get("space",.58),score.get("downbeat"),music))
    for job,y in zip(jobs,flow(block,jobs)):
        a,b = job[:2]
        if written:
            y = soften(y+block((a,b,samples,written,seed,.58,None,music)))
        yield y
