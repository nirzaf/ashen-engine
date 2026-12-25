"""Instrument synthesis and bounded-length stereo arrangements at 48 kHz."""
from math import pi, ceil
import re
import numpy as np
from .schema import Problem

RATE = 48000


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
                voice = dict(strings="bow",brass="horn",choir="air")[part["voice"]]
                events.append((start,duration,voice,pitches,part.get("gain",1)))
            start += duration
        if len(events)==before:
            raise Problem(key,"Add a note, for example D4")
    return events


def phrase(length, style, seed, music, effects, index, events, offset, whole):
    """One stereo movement of `whole` seconds. Score in seconds and change the tempo, never the sample rate."""
    from scipy.signal import butter, sosfilt, fftconvolve
    from numpy import sin, exp, sqrt, clip, log2
    rng = np.random.default_rng(seed+index)
    rate = RATE
    duration = length/rate
    scale = duration/17.5
    tau = 2*pi
    time = np.arange(length)/rate
    stage = np.zeros((length,2))
    close = np.zeros_like(stage)
    wind = np.zeros_like(stage)

    def rms(x):
        return x / max(1e-8, sqrt(np.mean(x*x)))

    def band(x, lo, hi):
        return sosfilt(butter(2, (lo,hi), 'bandpass', fs=rate, output='sos'), x, axis=0)

    def ramp(x):
        u = clip(x,0,1)
        return u*u*(3-2*u)

    def span(at, seconds):
        start = max(0, round(at*rate))
        stop = min(length, round(at*rate)+round(seconds*rate))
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
        if len(x) < 2 or not music:
            return
        slide = .0023*min(1,duration/.8)                       # a quick note has no time to slide up to its pitch
        players = 7 if voice!='horn' else 5
        for row, note in enumerate(pitches):
            freq = 440*2**((note-69)/12)
            soft, bright = tables(freq,voice,rng)
            bloom = ramp(x/(duration*.8))**swell
            shape = ramp((duration-x)/fall)
            for i in range(players):
                # Individual tuning, breath, bow pressure, vibrato and portamento.
                pan = (i/(players-1)-.5)*1.42 + rng.uniform(-.1,.1)
                bow = rng.uniform(.69,1.22)
                phase = rng.uniform(0,tau)
                age = np.maximum(0.,x-rng.uniform(.0,.071))
                amp = ramp(age/(attack*bow))*shape
                amp *= (.49+.51*bloom)*(.91+.09*sin(age*6.3*bow+phase))
                detune = rng.normal(0,.0035 if voice=='air' else .0024)
                pulse = rng.uniform(4.23,5.72)
                pitch = age*(1+detune)-slide*(1-exp(-age*13))
                pitch += .00019*sin(3.7*age+phase)+.00011*sin(tau*pulse*age+phase)*ramp(age/.5)
                idx = ((freq*pitch+rng.random())%1)*4096
                ix = idx.astype(np.int32)
                u = idx-ix
                a = soft[ix]+(soft[ix+1]-soft[ix])*u
                b = bright[ix]+(bright[ix+1]-bright[ix])*u
                sheen = (.27+.69*bloom) if voice=='horn' else (.5+.43*bloom)
                tone = (a+(b-a)*sheen)*amp
                place(stage,sl,tone*level/sqrt(len(pitches)*players),pan)

    # Skin and shell have different inharmonic modes. Offset the paired
    # strokes by a few milliseconds, with a short burst of stick noise.
    def drum(at, hz, strength, pan):
        sl,x = span(at,1.85)
        if len(x)<2:
            return
        body = np.zeros_like(x)
        for j,ratio in enumerate((1,1.51,1.91,2.37,2.96,3.76,4.62)):
            phase = tau*ratio*hz*(x+.011*(1-exp(-x*31)))
            body += sin(phase+rng.uniform(-.7,.7))*exp(-x*(3+j*1.67))/(1+j*.52)
        crack = rms(band(rng.normal(size=x.size),180,3600))
        head = rms(band(rng.normal(size=x.size),63,310))
        wave = body+.33*crack*exp(-x*44)+.42*head*exp(-x*7.9)
        place(stage,sl,strength*wave*ramp(x/.004)*ramp((1.85-x)/.15),pan)

    # The world moves past the camera. Direction, width and pitch of
    # each pass are tied to a picture event, including the final pull-in.
    def passby(at, width, level, direction):
        sl,x = span(max(0.,at-3*width),6*width)
        q = (time[sl]-at)/width
        gust = rng.normal(size=x.size)
        roar = rms(band(gust,66,460))+.46*rms(band(gust,480,2700))
        whistle = sin(tau*(196*x-76*width*np.log(np.cosh(q))))
        motion = level*(roar+.39*whistle)*exp(-q*q*1.7)
        place(wind,sl,motion,direction*.94*np.tanh(2.7*q))

    def bass(at,dur,hz,gain):
        sl,x = span(at,dur)
        phase = tau*hz*(x-.002*sin(x*4.2))
        env = ramp(x/.19)*ramp((dur-x)/min(1.5,dur*.32))
        place(close,sl,gain*env*(sin(phase)+.49*sin(2*phase)+.19*sin(3*phase)),0)

    if style == "astra":
        def play(voice, at, dur, notes, level, attack, fall, swell):
            section(voice, at*scale, dur*scale, notes, level, attack*scale, fall*scale, swell)

        # A low D under the shoreline. Open the harmony a section at a time.
        play('bow',0,4.0,[38,45,50],.074,.88,.86,1.5)
        play('air',.38,3.48,[62,69],.038,1.48,.52,1)
        play('horn',1.24,2.64,[38,45],.080,.78,.63,2)
        play('horn',3.43,3.33,[34,41,46,50],.097,.25,.67,1.9)
        play('bow',3.45,3.49,[53,57,62,69],.063,.59,.81,1)
        play('air',5.09,2.38,[65,72],.044,.92,.69,1)
        play('bow',6.4,3.74,[41,48,53,57,60],.086,.34,.85,1.3)
        play('air',6.46,3.52,[69,72,77],.058,.62,.79,1.6)
        play('horn',6.48,2.7,[41,48,53],.08,.29,1.2,.8)
        play('horn',9.4,2.84,[36,43,50,55],.105,.31,.21,2)
        play('bow',9.2,3.08,[48,55,62,64,69],.087,.38,.18,2.2)
        play('bow',10.28,1.97,[72,74,76,81],.041,1.12,.15,2)
        # A sudden break, then a major third above the returning D.
        play('horn',12.49,4.74,[38,45,50,54,57],.156,.19,1.95,.67)
        play('bow',12.51,4.91,[50,57,62,66,69],.105,.34,1.36,.64)
        play('air',12.59,4.86,[62,69,76],.076,.6,1.6,.92)
        play('bow',13.91,3.45,[69,74,81],.047,.56,1.29,.7)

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
                thunder = rms(band(rng.normal(size=len(x)),33,156))
                dust = rms(band(rng.normal(size=len(x)),350,7100))
                wave = (.084*thunder*exp(-2.6*x)+.037*dust*exp(-3.8*x))*gain*ramp(x/.014)
                place(wind,sl,wave,side)

        for cue in ((3.47,.62,.076,1),(4.31,.33,.026,-1),(5.18,.26,.029,1),
                    (6.39,.48,.098,-1),(6.98,.16,.053,1),(7.5,.28,.092,-1),
                    (7.86,.14,.063,1),(8.33,.42,.064,1),(9.44,.48,.105,-1),
                    (10.7,.78,.061,1),(11.95,.37,.125,-1),(14.35,.87,.04,1)):
            passby(cue[0]*scale,cue[1]*scale,*cue[2:])

        for side in (-1,1):
            air = rms(band(rng.normal(size=length),1100,9800))
            surf = rms(band(rng.normal(size=length),90,665))
            tide = .032*exp(-((time/scale-1.65)/1.37)**2)+.022*exp(-((time/scale-15.2)/1.68)**2)
            rise = ramp((time/scale-9.85)/2.3)**3
            wash = (surf+.37*air)*tide + rise*(.084*air+.058*surf)*ramp((12.24-time/scale)/.15)
            place(wind,slice(None),wash,side)
            for i in range(12):
                at = (3.5+.25*i+.015*side)*scale
                sl,x = span(at,.25)
                tick = rms(band(rng.normal(size=x.size),760,6200))*exp(-x*104)
                place(stage,sl,.069*tick*ramp(x/.001),side)
            for _ in range(58):
                sl,x = span(rng.uniform(6.55,8.63)*scale,.24)
                chips = rms(band(rng.normal(size=x.size),1800,9400))
                place(wind,sl,.022*chips*ramp(x/.002)*exp(-x*rng.uniform(20,90)),side)

        if effects != 1:
            stage = base_stage+(stage-base_stage)*effects
            close = base_close+(close-base_close)*effects
        wind *= effects
        del base_stage, base_close
    elif style != "effects":
        # Voice-leading, tempo, voicings and articulation vary per movement.
        quiet = style == "ambient"
        tense = style == "tension"
        bars = max(1, round(duration/(4.7 if quiet else 3.1)))
        bar = duration/bars
        roots = (38,34,41,36,38) if not tense else (38,37,34,33,38)
        transposition = (seed-633)%7
        for j in range(bars):
            at = j*bar
            dur = min(duration-at, bar*1.24)
            root = roots[(j+index*3)%len(roots)]+transposition
            third = 3 if tense or root == 38+transposition else 4
            if not tense and j==bars-1:
                third = 4
            chord = [root,root+7,root+12,root+12+third]
            section('bow',at,dur,chord,.078,.28*bar,.32*bar,1.3)
            section('air',at+.12*bar,dur*.88,[root+24,root+31],.052,.33*bar,.28*bar,1)
            if not quiet:
                section('horn',at,dur,[root,root+7,root+12],.113,.14*bar,.3*bar,1.6)
            bass(at,dur,440*2**((root-81)/12),.065 if quiet else .135)
            if not quiet and music:
                for beat in ((0,.25,.375,.5,.75,.875) if tense else (0,.5,.75)):
                    drum(at+beat*bar,62+23*beat,.134 if beat==0 else .061,(-1)**j*.37)
        stage *= music
        close *= music

    # The same held chord must use the same players on both sides of a crossfade.
    for j,(start,dur,voice,pitches,gain) in enumerate(events):
        at = start-offset
        if at < duration and at+dur > 0:
            section(voice,at,dur,pitches,.145*gain*music,min(.18,.24*dur),
                    min(.42,.31*dur),.76,rng=np.random.default_rng(seed+3401+j))

    # A distant hall with staggered first reflections and diffuse tails.
    mix = stage+close+wind
    hall_t = np.arange(3*rate)/rate
    for ch in range(2):
        tail = band(rng.normal(size=len(hall_t)),128,5100)
        tail *= exp(-hall_t*2.62)*ramp((hall_t-.037)/.075)
        tail /= np.linalg.norm(tail)
        for j,ms in enumerate((27,42,59,81,105,133)):
            tail[round((ms+ch*(j%3+1))*rate/1000)] += .42*.83**j
        send = stage[:,ch]*.77+stage[:,1-ch]*.23+.37*wind[:,ch]
        mix[:,ch] += .43*fftconvolve(send,tail)[:length]

    if style=="astra":
        clock = time/scale
        hush = 1-.986*ramp((clock-12.09)/.17)*ramp((12.505-clock)/.028)
        mix *= hush[:,None]
    # Only the ends of the whole piece fade. In between, one movement passes into the next.
    ends = whole if style != "astra" else offset+duration
    since = time+(offset if style != "astra" else 0)
    mix *= (ramp(since/min(.16,duration*.1))*ramp((ends-offset-time)/min(.79,duration*.25)))[:,None]
    mix = band(mix,24,17200)
    # Linked stereo gain keeps low impacts centred and gives the AAC encoder headroom.
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    peak = maximum_filter1d(np.max(np.abs(mix),axis=1),size=4801)
    # Leave space for the reveal. The opening is distant, each cut moves
    # closer, and the full ensemble arrives on the downbeat after the break.
    ride = np.interp(time/scale, [0,.22,.7,2.9,3.5,4.2,6.5,8.,9.5,10.1,12.1,12.5,14.4,17.5],
                     [.60,.82,.49,.61,.94,.70,.97,.72,.92,.66,.93,1.12,1.,.76])
    if style != "astra":
        ride = .60+.37*ramp(since/whole)
    gain = uniform_filter1d(1/np.maximum(.94,peak),size=2401)
    return .94*np.tanh(mix*(gain*ride)[:,None]*1.26)


def movements(samples, style, seed, music, effects, events):
    """Yield contiguous blocks. Adjacent movements overlap with an equal-power fade."""
    if (style=="effects" and not events) or (not music and style != "astra"):
        for pos in range(0,samples,12*RATE):
            yield np.zeros((min(12*RATE,samples-pos),2))
        return
    count = ceil(samples/(23*RATE))
    overlap = {"astra":1,"ambient":3}.get(style,2)*RATE
    tail = None
    for i in range(count):
        start = i*samples//count
        end = (i+1)*samples//count
        n = end-start+(overlap if i<count-1 else 0)
        y = phrase(n,style,seed,music,effects,i,events,start/RATE,samples/RATE)
        if tail is not None:
            f = np.linspace(0,pi/2,overlap)[:,None]
            y[:overlap] = np.cos(f)*tail+np.sin(f)*y[:overlap]
        if i<count-1:
            tail = y[-overlap:].copy()
        yield y[:end-start]
