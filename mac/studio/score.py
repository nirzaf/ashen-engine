"""Resolve the musical directions, then write a single timeline in sample coordinates."""
from difflib import SequenceMatcher
from hashlib import blake2s
from itertools import permutations, zip_longest
from math import ceil
from random import Random
import re

from .orchestra import RATE, VOICE, instrument
from .schema import Problem, UNIT, WORD, WORLDS, array, choice, number, record

MODES = {"minor":[0,2,3,5,7,8,10], "major":[0,2,4,5,7,9,11], "phrygian":[0,1,3,5,7,8,10],
         "locrian":[0,1,3,5,6,8,10], "harmonic minor":[0,2,3,5,7,8,11],
         "whole tone":[0,2,4,6,8,10], "hollow fifths":[0,7]}
SHAPE = "tension weight warmth dirt space motion light".split()
ROLE = record(dict(role=choice("drone","held","pulse","broken","motif","toll","swell","beat"),
                   voice=VOICE, register=number(24,96,"integer"), gain=number(0,3),
                   count=number(1,24,"integer")), "role","voice")
FIELDS = record(dict(like=WORD, key={"anyOf":[WORD,number(0,11,"integer")],"description":"Use C to B, # or b, or 0 to 11."},
                     mode={"anyOf":[choice(*MODES),array(number(0,11,"integer"),1,12)],
                           "description":"Use a mode or steps from the key, such as [0,1,5,7]."},
                     tempo=number(25,240), metre=number(1,12,"integer"), roles=array(ROLE,1,12),
                     **dict.fromkeys(SHAPE,UNIT)))
TRACK = {"anyOf":[WORD,FIELDS],"description":"Try neon, neon dread or fields such as like, key, mode and tempo. Use auto to follow the picture."}


def row(mode, tempo, shape, *roles):
    return dict(mode=mode, tempo=tempo, **dict(zip(SHAPE,shape)),
                roles=[dict(role=r,voice=v,register=p,gain=g) for r,v,p,g in roles])


# Tension, weight, warmth, dirt, space, motion, light. These use the same fields as a mix.
ROWS = {
    "neon":row("phrygian",83,(.74,.72,.36,.47,.28,.64,.32),
        ("pulse","pulse",46,1),("drone","bass",34,.7),("beat",dict(like="drum",fall=.115,release=.055,sustain=0),34,1.35),("motif","reed",65,.52)),
    "dread":row("locrian",56,(.98,.91,.19,.36,.66,.21,.06),
        ("drone","sub",34,.94),("held","metal",50,.65),("beat","heartbeat",37,1.68),("motif","metal",60,.32)),
    "cathedral":row("harmonic minor",62,(.66,.77,.65,.08,.98,.21,.28),
        ("held","organ",50,.98),("toll","bell",46,.8),("motif","choir",67,.68),("drone","organ",35,.52)),
    "machine":row("locrian",129,(.88,.81,.14,.96,.12,.95,.19),
        ("pulse","bass",39,.86),("beat","iron",50,1.2),("beat","tick",78,.42),("motif","pulse",55,.58)),
    "frost":row("whole tone",70,(.54,.18,.07,.01,.99,.26,.8),
        ("motif","glass",78,.82),("held","strings",74,.35),("broken","glass",67,.49),("swell","reverse",59,.48)),
    "requiem":row("minor",65,(.57,.52,.94,.04,.55,.31,.31),
        ("motif","felt",60,1.13),("drone",dict(like="strings",players=1),43,.58)),
    "storm":row("minor",108,(.81,.99,.43,.46,.51,.85,.24),
        ("beat","drum",35,1.45),("held","brass",47,.92),("motif","brass",55,.76),("broken","strings",60,.54)),
    "void":row("hollow fifths",47,(.75,.97,.25,.14,.94,.06,.02),
        ("drone","sub",30,.95),("swell","reverse",48,.84),("motif","reverse",58,.38)),
    "dawn":row("major",76,(.12,.32,.89,.02,.62,.33,.81),
        ("broken","felt",60,.9),("held","strings",62,.65),("motif","reed",72,.64)),
    "wonder":row("major",94,(.23,.38,.59,.03,.84,.55,.97),
        ("motif","bell",72,.72),("broken","glass",65,.57),("held","choir",62,.76),("drone","strings",45,.5)),
    "chase":row("harmonic minor",145,(.79,.68,.48,.38,.25,1,.55),
        ("broken","strings",55,.92),("beat","drum",40,1.4),("pulse","bass",39,.68),("motif","brass",65,.63)),
    "tender":row("major",69,(.08,.25,1,.01,.4,.26,.69),
        ("motif","felt",67,.93),("broken","reed",56,.42),("held","strings",57,.51)),
    "cinematic":row("minor",86,(.56,.75,.69,.14,.62,.58,.49),
        ("held","strings",56,.8),("drone","bass",36,.82),("motif","brass",57,.83),("beat","drum",36,1.12),("held","choir",69,.51)),
    "ambient":row("hollow fifths",58,(.26,.35,.72,.05,.86,.14,.64),
        ("drone","strings",48,.75),("held","choir",62,.72),("motif","glass",69,.45)),
    "tension":row("phrygian",116,(.94,.65,.33,.41,.34,.9,.19),
        ("pulse","strings",48,.84),("beat","tick",74,.48),("motif","metal",56,.56),("beat","drum",37,1.15))
}


def seed_for(name):
    return int.from_bytes(blake2s(name.encode(),digest_size=4).digest(),"big") & 0x7fffffff


def hints(scene):
    world = scene.get("world",{})
    if isinstance(world,str):
        world = dict(like=world)
    world = {**WORLDS.get(world.get("like"),{}),**world}
    sky = world.get("sky",scene.get("light",{}))
    if isinstance(sky,str):
        sky = dict(like=sky)
    hour = world.get("hour",sky.get("time",12))%24
    objects = list(scene.get("objects",{}).values())
    if hour<6 or hour>=19 or sky.get("like")=="moonlit":
        yield "night"
    if any("town" in o or o.get("shape")=="city" for o in objects):
        yield "town"
    snow = any(o.get("snow") or isinstance(o.get("town"),dict) and o["town"].get("snow") for o in objects)
    if snow or world.get("snow") or (world.get("temperature",20)<1 and world.get("rain")):
        yield "snow"
    elif sky.get("like")=="storm" or world.get("rain",0)>.7:
        yield "storm"


def blend(words, scene, speed, rng):
    clues = {"snow":"frost", "town":"machine", "storm":"storm", "night":"dread"}
    names = []
    for word in words.lower().split() or ["auto"]:
        if word=="auto":
            picks = [clues[k] for k in scene]
            if "town" in scene and "night" in scene:
                picks.insert(0,"neon")
            if speed>.54:
                picks.insert(0,"chase")
            names.extend(picks or [rng.choice(list(ROWS))])
            names.append(rng.choice(list(ROWS)))
        elif word in ROWS:
            names.append(word)
        else:
            names.extend(sorted(ROWS,key=lambda k:-SequenceMatcher(None,k,word).ratio())[:2])
    names = list(dict.fromkeys(names))
    rows = [ROWS[k] for k in names]
    # The first word carries more weight. Take one voice from each row in turn.
    weights = [1/(1+i*1.6) for i in range(len(rows))]
    out = {k:sum(w*r[k] for w,r in zip(weights,rows))/sum(weights) for k in [*SHAPE,"tempo"]}
    roles = []
    for group in zip_longest(*(r["roles"] for r in rows)):
        for part in group:
            if part and part not in roles:
                roles.append(part)
    # Preserve a melodic line when a word adds more than one rhythm section.
    selected = roles[:5]
    if not any(r["role"]=="motif" for r in selected):
        selected[-1] = next((r for r in roles if r["role"]=="motif"),selected[-1])
    out.update(mode=rows[0]["mode"], roles=selected, rows=names)
    return out


def resolve(spec, cuts, reveals, strongest=None):
    """Anchor the grid at the hit. A partial first bar takes up any time outside the tempo range."""
    track, length = spec["soundtrack"], spec["seconds"]
    fields = dict(like=track) if isinstance(track,str) else track
    rng = Random(spec["sound_seed"])
    speed = min(1,len(cuts)/length)
    s = blend(fields.get("like","auto"),spec.get("scene_hints",()),speed,rng)
    s.update(fields)
    key = s.get("key",rng.randrange(12))
    if isinstance(key,str):
        if not re.fullmatch("[A-Ga-g][#b]?",key):
            raise Problem("soundtrack.key","Use a note such as C or Bb")
        key = ("C D EF G A B".index(key[0].upper())+{"":0,"#":1,"b":-1}[key[1:]])%12
    mode = s["mode"]
    scale = MODES[mode] if isinstance(mode,str) else mode
    if scale[0] or list(scale)!=sorted(set(scale)):
        raise Problem("soundtrack.mode","Start at 0 and give rising steps up to 11")
    metre = s.get("metre",rng.choice([3,4,4,4,5]))
    drift = rng.uniform(.87,1.12)
    if "tempo" not in fields:
        s["tempo"] = round(s["tempo"]*drift*(1+.14*speed))
    target = max(reveals,key=lambda c:c.get("gain",1))["at"] if reveals else strongest
    if target is None:
        target = min(cuts,key=lambda t:abs(t-length*.7),default=length*rng.uniform(.61,.76))
    bars = round(s["tempo"]*target/(60*metre))
    fit = 60*metre*bars/target if target else 0
    bpm = fit if abs(fit-s["tempo"])<=s["tempo"]*.06 else s["tempo"]
    rng = Random(seed_for(str(spec["sound_seed"])+" motif"))
    motif = [0]
    for _ in range(rng.randrange(2,5)):
        step = rng.choice([-2,-1,1,2] if len(scale)>4 else [-1,1])
        motif.append(motif[-1]+step if abs(motif[-1]+step)<=len(scale)//2 else 0)
    slots = max(2*metre,len(motif))
    rhythm = [0,*sorted(rng.sample(range(1,slots),len(motif)-1))]
    s.update(key=key,scale=scale,metre=metre,bpm=bpm,downbeat=target,motif=motif,rhythm=rhythm)
    return s


def near(pitch, target):
    return pitch+12*round((target-pitch)/12)


def lead(chord, last):
    """Keep common tones. Try every assignment of the other voices."""
    choices = ([near(p,t) for p,t in zip(order,last)] for order in permutations(chord))
    return min(choices,key=lambda ps:sum((p-q)**2 for p,q in zip(ps,last)))


def compose(s, seed, seconds, cuts):
    rng = Random(seed)
    tension,weight,warmth,dirt,space,motion,light = (s[k] for k in SHAPE)
    steps, motif, hit = s["scale"], s["motif"], s["downbeat"]
    beat = 60/s["bpm"]
    bar = beat*s["metre"]
    first = hit-ceil(hit/bar-1e-9)*bar
    events = []
    roles = s["roles"]
    voices = []
    for part in roles:
        v = instrument(part["voice"])
        explicit = part["voice"] if isinstance(part["voice"],dict) else {}
        if "cutoff" not in explicit:
            v["cutoff"] *= .76+.66*light+.29*(1-warmth)
        if "drive" not in explicit:
            v["drive"] += dirt*.62
        if "width" not in explicit:
            v["width"] *= .55+.45*space
        voices.append(v)

    def pitch(degree):
        octave, i = divmod(degree,len(steps))
        return s["key"]+steps[i]+12*octave

    def walk(root):
        weights = []
        for i in range(len(steps)):
            d = (pitch(i)-pitch(root))%12
            w = {0:.23,1:.1+4*tension,11:.1+3*tension,6:.2+2*tension,
                 5:3-2*tension,7:3-2*tension,3:1+warmth,4:1+warmth}.get(d,1)
            weights.append(w*(1.45 if i==0 else 1))
        return rng.choices(range(len(steps)),weights)[0]

    last = {}
    melody_until = {}
    root = section = until = 0
    # Treat the pickup as its own short phrase, so even a three second film has an opening.
    spans = [max(0,first+i*bar) for i in range(ceil((seconds-first)/bar))]
    for index, at in enumerate(spans):
        stop = spans[index+1] if index+1<len(spans) else at+bar
        if stop-at<1e-6:
            continue
        peak = abs(hit-at)<1e-6
        if index>=until or peak:
            section += 1
            until = index+rng.randint(4,8)
            energy = rng.uniform(.52,1)
            rest = rng.randrange(1,len(roles)) if len(roles)>1 and section>1 and not peak else -1
            turn = rng.choice([-1,1])
        if index and (peak or rng.random()<.46+.48*motion):
            root = 0 if peak else walk(root)
        if at>hit and at+bar*.65>=seconds:
            root = 0
        length = stop-at
        # Harmonic rhythm can also change within a bar, particularly at cuts.
        half = at+length/2
        split = length>1.5 and (any(abs(t-half)<.18*beat for t in cuts) or rng.random()<motion*.38)
        changes = [(at,half if split else stop,root)]
        if split:
            root = walk(root)
            changes.append((half,stop,root))
        for j,(part,voice) in enumerate(zip(roles,voices)):
            role = part["role"]
            if not peak and (j==rest or (at>hit and at>seconds-.32*bar and j>0)):
                continue
            entrance = min(hit*.79,bar*3)*j/len(roles)
            if stop<=entrance:
                continue
            reg = part.get("register",54)
            gain = part.get("gain",1)*(.75+.46*weight if reg<48 else .89+.21*light)
            gain *= (.86+.14*energy) if not peak else 1.13
            def play(start, dur, pitches, amount=1, swell=False):
                if start<entrance-1e-7 or start>=seconds or dur<.015:
                    return
                pitches = [max(22,min(101,p)) for p in pitches]
                events.append((round(start*RATE),round(dur*RATE),voice,pitches,
                               .111*gain*amount*rng.uniform(.91,1.09),rng.getrandbits(32),swell))

            degree = changes[0][2]
            base = near(pitch(degree),reg)
            if role=="held":
                for a,b,d in changes:
                    a = max(a,entrance)
                    if b<=a: continue
                    offsets = [0,1,2] if len(steps)<5 or tension>.9 else [0,2,4]
                    chord = [pitch(d+k) for k in offsets]
                    if len(steps)<3:
                        chord = chord[:len(steps)]
                    prev = [near(p,reg+4) if abs(p-reg-4)>11 else p for p in last.get(j,[reg,reg+4,reg+8])]
                    ps = lead(chord,prev)
                    last[j] = ps
                    play(a,(b-a)*1.13,ps)
            elif role=="drone":
                a = max(at,entrance)
                tone = near(pitch(0 if index%3!=2 else degree),reg)
                play(a,(stop-a)*1.17,[tone])
            elif role=="swell":
                a = max(at,entrance)
                play(a,stop-a+.09,[base],1,True)
            elif role=="toll":
                if peak or index%2==0 or at<entrance:
                    a = max(at,entrance)
                    play(a,min(6,1.45*length),[base])
            elif role=="motif":
                if at<melody_until.get(j,0) and not peak:
                    continue
                direction = 1 if index<2 or peak else -1 if index%4==2 else turn
                unit = length/max(2*s["metre"],len(motif))*(2 if peak else 1)
                starts = [at+slot*unit for slot in s["rhythm"]]
                melody_until[j] = starts[-1]+unit*.5
                for k,(a,step,b) in enumerate(zip(starts,motif,starts[1:]+[at+length*(2 if peak else 1)])):
                    if a<entrance and k==0 and entrance<b:
                        a = entrance
                    d = changes[-1][2] if a>=half else degree
                    note = near(pitch(d),reg)+pitch(d+direction*step)-pitch(d)
                    play(a,(b-a)*(1.18 if motion<.5 else .91),[note],1 if not k else .81)
            else:
                slots = max(1,round(length/beat*2))
                default = round(1+motion*(slots-1)*energy) if role=="beat" else round(slots*(.46+.54*motion))
                count = part.get("count",max(1,default))
                slots = max(slots,count)
                for k in range(count):
                    slot = k*slots//count
                    a = at+length*slot/slots
                    d = changes[-1][2] if a>=half else degree
                    note = near(pitch(d),reg)
                    if role=="beat":
                        note = reg
                    elif role=="broken":
                        note += pitch(d+2*((k+section)%3))-pitch(d)
                    elif k%3==2:
                        note += pitch(d+motif[k%len(motif)])-pitch(d)
                    dur = min(.92,length/count*1.32) if role=="beat" else length/count*(.57+.35*warmth)
                    play(a,dur,[note],1 if not slot else .58+.2*(slot%2==0))
                    if role=="beat" and voice.get("double"):
                        delay = min(.21,length/count*.34)
                        play(a+delay,dur*.66,[note+3],.64)
    return sorted(events,key=lambda e:e[0])
