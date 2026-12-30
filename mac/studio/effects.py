"""Stereo sound effects. Each cue is independent and deterministic."""
import numpy as np
from .filters import band, fell
from .orchestra import RATE

SURFACES = ("plain","stone","carpet","wood","gravel","water","snow")

# Default lengths in seconds. At is the onset except for a rise (end),
# a pass (closest approach) and a reveal (impact after a moment of silence).
LENGTHS = dict(impact=1.7, reveal=2.2, drum=.85, thunder=4, footstep=.28,
               flyby=1.1, whoosh=.8, rise=1.8, hush=.32, wind=5, rain=5,
               ocean=6, fire=4, ice=1.2, tick=.22, bell=2.1, chime=2.6,
               engine=4, laser=.48, tone=1, noise=1)


def duration(cue):
    return cue.get("duration", LENGTHS[cue["kind"]])


def bounds(cue):
    kind = cue["kind"]
    n = round(duration(cue)*RATE)
    offset = {"flyby":.5, "whoosh":.5, "rise":1}.get(kind,0)
    if kind=="flyby" and "path" in cue:
        return round((cue["at"]+cue["path"][0][0])*RATE),n
    return round(cue["at"]*RATE)-round(n*offset), n


def late(kind, at, end):
    """A shot can end on the last sample of a rise."""
    at,end = round(at*RATE),round(end*RATE)
    return at > end if kind=="rise" else at >= end


def sounds(cue):
    """A reveal also has a lead-in, which can be all the film hears."""
    if "lead" in cue:
        yield from cue["lead"]
    elif cue["kind"]=="reveal":
        gain = cue.get("gain",1)
        yield dict(kind="rise",at=cue["at"]-.28,gain=gain)
        yield dict(kind="hush",at=cue["at"]-.32,gain=cue.get("hush",gain))
    yield cue


def overlaps(cue, total, first=0):
    for part in sounds(cue):
        start,n = bounds(part)
        if start<total and start+n>first: return True
    return False


def synth(cue, seed):
    kind = cue["kind"]
    onset, n = bounds(cue)
    t = np.arange(n)/RATE
    u = t/(n/RATE)
    rng = np.random.default_rng(seed)
    pitch = 2**(cue.get("pitch",0)/12)
    pan = cue.get("pan",0)
    end_pan = cue.get("end_pan",pan)
    if kind in ("flyby","whoosh") and "pan" not in cue:
        pan, end_pan = -.93, cue.get("end_pan",.93)
    pos = pan+(end_pan-pan)*u
    tau = np.pi*2
    moving = "path" in cue
    if moving:
        keys,level,side,metres,ratio = np.asarray(cue["path"]).T
        clock = t+(onset/RATE-cue["at"])
        pos = np.interp(clock,keys,side)
        # Integrate speed, not pitch times elapsed time. A turn must not jump in phase.
        speed = np.interp(clock,keys,ratio)
        travel = np.cumsum(speed)-speed

    def noise(lo,hi):
        count = int(travel[-1])+2 if moving else n
        a = band(rng.normal(size=count),lo,hi,RATE)
        if moving: a = np.interp(travel,np.arange(count),a)
        return a/max(1e-7,np.std(a))

    def bursts(per_second, length):
        count = max(1,int(per_second*n/RATE))
        ix = rng.integers(0,n,count)
        spikes = np.zeros(n)
        spikes[ix] = rng.uniform(.25,1,count)
        return fell(spikes,np.exp(-1/(length*RATE)))

    def voice(hz):
        return np.sin(tau*hz*pitch*t) if hz*pitch<16000 else 0.

    if moving and kind in ("engine","flyby"):
        phase = tau*69*pitch*travel/RATE
        sound = .073*noise(44,280)+.045*noise(440,3300)
        sound += sum(.105*np.sin(i*phase)/i for i in range(1,7))
    elif kind in ("impact","reveal","drum","footstep","thunder"):
        hz = dict(impact=42,reveal=34,drum=83,footstep=118,thunder=32)[kind]
        phase = tau*hz*pitch*((travel/RATE if moving else t)+.032*(1-np.exp(-31*t)))
        sound = (.46*np.sin(phase)+.17*np.sin(phase*1.52)+.11*np.sin(phase*2.37))*np.exp(-6*u)
        sound += .126*noise(56,290)*np.exp(-5*u)+.084*noise(480,5200)*np.exp(-64*u)
        if kind=="footstep":
            # Heel strike followed by toe contact. Keep the floor independent of
            # gait timing, including within a repeated group that crosses a rug.
            floor = cue.get("material","plain")
            toe = np.exp(-((u-.38)/.16)**2)
            if floor=="stone":
                sound = .36*sound+.12*noise(980,6700)*np.exp(-31*u)
                sound += .059*voice(1960)*np.exp(-22*u)+.04*noise(650,3300)*toe
            elif floor=="carpet":
                sound = .13*sound+.052*noise(72,510)*np.exp(-9*u)
                sound += .024*noise(260,1370)*toe
            elif floor=="wood":
                sound = .27*sound+.054*noise(290,2300)*np.exp(-10*u)
                sound += (.088*voice(186)+.047*voice(393)+.023*voice(750))*np.exp(-7*u)
            elif floor in ("gravel","snow"):
                rate,low,high,heel = {"gravel":(210,340,6800,.21),"snow":(384,580,3900,.084)}[floor]
                crunch = np.minimum(2.,bursts(rate,.006))
                sound = heel*sound+.09*crunch*noise(low,high)*np.exp(-3*u)
            elif floor=="water":
                spray = noise(900,8700)*np.minimum(2.,bursts(480,.005))
                sound = .16*sound+.065*spray*np.exp(-3*u)+.062*noise(90,700)*toe
            else:
                sound = .29*sound+.086*noise(167,1930)*np.exp(-9*u)+.059*noise(400,2100)*toe
        if kind=="thunder":
            sound += .124*noise(29,170)*np.exp(-2.7*u)*(.6+bursts(6,.09))
    elif kind in ("flyby","whoosh","rise"):
        q = (u-.5)*6
        if kind=="rise":
            phase = tau*65*pitch*(n/RATE)*(np.exp(3*u)-1)/3
            sound = (.081*np.sin(phase)+.128*noise(190,4800)+.09*noise(48,210))*u**2.7
        else:
            phase = tau*pitch*(218*t-92*n/(6*RATE)*np.log(np.cosh(q)))
            sound = (.118*noise(72,632)+.05*noise(710,5600))*np.exp(-q*q*.61)
            if kind=="flyby":
                sound += .128*np.sin(phase)*np.exp(-q*q*.34)
    elif kind in ("tick","bell","chime","ice"):
        hz = {"tick":1300,"bell":293.665,"chime":659.255,"ice":1790}[kind]
        sound = .036*noise(880,7600)*np.exp(-55*u)
        for i,ratio in enumerate((1,2.01,2.76,4.07,5.42)):
            sound += .15*voice(hz*ratio)*np.exp(-(4+i*2)*u)/(1+i)
        if kind=="ice":
            sound += .109*noise(1800,10300)*bursts(34,.009)*np.exp(-1.6*u)
    elif kind in ("rain","fire","wind","ocean"):
        drift = .67+.25*np.sin(t*3.4)+.14*np.sin(t*5.7+.31)
        if kind=="fire":
            sound = .045*noise(52,220)*drift+.106*noise(1100,7800)*bursts(19,.009)
        elif kind=="rain":
            sound = .04*noise(370,7100)+.048*noise(1600,10300)*bursts(76,.005)
            if pitch<1: sound += .054*(1-pitch)*noise(410*pitch,2300*pitch)*bursts(96,.014)
        elif kind=="wind":
            sound = .069*noise(65,490)*drift+.017*noise(950,3700)
        else:
            wave = .55+.39*np.sin(2.17*t-1.14)+.13*np.sin(4.34*t)
            sound = .064*noise(48,415)*wave+.046*noise(600,6800)*wave**2
        if not moving: sound *= np.minimum(1.,np.minimum(u,1-u)*12)
    elif kind=="engine":
        phase = tau*pitch*(45*t+n/RATE*36*u**2)
        sound = .05*noise(40,265)+sum(.16*np.sin(i*phase)/i for i in range(1,8))
    else:
        start = cue.get("hz",1320 if kind=="laser" else 440)
        end = cue.get("end_hz",70 if kind=="laser" else start)
        if kind=="noise":
            sound = .085*noise(min(start,end)*.5, max(start,end)*1.5)
            if moving:
                # Many overlapping rises and falls, with no single voice out in front.
                sound *= 1+.26*noise(.8,4)
        else:
            if moving:
                hz = (start+(end-start)*u)*speed
                highest = hz.max()
                pitch = min(pitch,15800/highest)
                phase = tau*pitch/RATE*np.r_[0.,np.cumsum((hz[1:]+hz[:-1])*.5)]
            else:
                highest = max(start,end)
                pitch = min(pitch,15800/highest)
                phase = tau*pitch*t*(start+.5*(end-start)*u)
            sound = .2*np.sin(phase)
            wave = cue.get("wave","sine")
            if wave!="sine":
                limit = min(32,int(15900/(highest*pitch)))
                for k in range(2,limit+1):
                    if wave!="saw" and not k%2:
                        continue
                    weight = (-1)**(k//2)/k**2 if wave=="triangle" else 1/k
                    sound += .2*weight*np.sin(k*phase)
            if kind=="laser":
                sound *= np.exp(-4*u)
    edge = np.clip(np.minimum(t/max(.001,cue.get("attack",.004)),
                              ((n-1)/RATE-t)/max(.001,cue.get("release",.004))),0,1)
    if moving:
        air = np.interp(clock,keys,metres)
        dull = air/(air+8)
        sound += dull*(fell(sound,.94)*.06-sound)
        if kind in ("engine","flyby"):
            # Keep the peak on the pass, even when a low rumble beats against the motor.
            power = np.cumsum(np.r_[0.,sound**2])
            j = np.arange(n)
            lo,hi = np.maximum(0,j-960),np.minimum(n,j+961)
            sound *= .115/np.sqrt(.0001+(power[hi]-power[lo])/(hi-lo))
        sound *= np.interp(clock,keys,level)
    wave = sound*edge*cue.get("gain",1)
    return wave[:,None]*np.sqrt(np.stack([1-pos,1+pos],axis=1))


def layer(blocks, cues, level, seed, total):
    """Mix in sample coordinates, including tails that cross a block boundary."""
    events = []
    # The street going by must not change the seed of an accent or a written cue.
    plain = moving = 0
    for cue in cues:
        if not level or not cue.get("gain",1): continue
        if "path" in cue:
            i = 100000+moving
            moving += 1
        else:
            i = plain
            plain += 1
        for event in sounds(cue):
            events.append((*bounds(event),event,i))
    if not any(at<total and at+n>0 for at,n,_,_ in events):
        yield from blocks
        return
    offset = 0
    for block in blocks:
        end = offset+len(block)
        for start,n,cue,i in events:
            if start>=end or start+n<=offset or cue["kind"]=="hush":
                continue
            lo,hi = max(offset,start),min(end,start+n)
            fx = synth(cue,seed+1777+i)
            data = fx[lo-start:hi-start]
            # A sound cut off by either end of the film fades there instead of clicking.
            fade = int(.021*RATE)
            if start+n>=total and hi>total-fade:
                edge = max(lo,total-fade)
                data[edge-lo:] *= ((total-1-np.arange(edge,hi))/(fade-1))[:,None]
            if start<0 and lo<fade:
                edge = min(hi,fade)
                data[:edge-lo] *= (np.arange(lo,edge)/(fade-1))[:,None]
            block[lo-offset:hi-offset] += data*level
        for start,n,cue,i in events:
            if cue["kind"]!="hush" or start>=end or start+n<=offset:
                continue
            lo,hi = max(offset,start),min(end,start+n)
            u = (np.arange(lo,hi)-start)/n
            depth = .98*min(1,cue.get("gain",1))
            block[lo-offset:hi-offset] *= (1-depth*np.clip(np.minimum(u,1-u)*5,0,1))[:,None]
        # Round transients above the knee without changing the stereo balance.
        peak = np.max(np.abs(block),axis=1)
        mask = peak>.66
        block[mask] *= ((.66+.14*np.tanh((peak[mask]-.66)/.14))/peak[mask])[:,None]
        yield block
        offset = end
