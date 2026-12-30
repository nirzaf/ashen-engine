# Aperture, roundness, incisor show and tongue elevation. Place a key at
# the centre of each sound, including an explicit seal for /m/, /b/ or /p/.
VISEMES = {
    "rest":(0.,0.,0.,0.), "M":(0.,.12,0.,0.), "F":(.11,0.,.86,0.),
    "A":(.94,.06,.58,.23), "E":(.34,0.,.94,.37), "O":(.62,.78,.18,.18),
    "U":(.27,1.,.06,.16), "L":(.43,.04,.71,.98), "S":(.17,.03,.88,.19),
    "T":(.26,.04,.72,.83)
}


def mouth_at(keys, time):
    if not keys:
        return VISEMES["rest"]
    if time<=keys[0]["at"]:
        return VISEMES[keys[0]["sound"]]
    for a,b in zip(keys,keys[1:]):
        if time<=b["at"]:
            t = (time-a["at"])/(b["at"]-a["at"])
            t = t*t*(3-2*t)
            return tuple(x+(y-x)*t for x,y in zip(VISEMES[a["sound"]],VISEMES[b["sound"]]))
    return VISEMES[keys[-1]["sound"]]
