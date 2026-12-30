"""python -I -B mac/studio/make_matter.py FOLDER

Unpack each ambientCG 1K JPG set into FOLDER/NAME. The sets below supply Color, Displacement, NormalGL and Roughness.
Other folders with Displacement and NormalGL also calibrate depth. An optional sources.json lists set names to use.
"""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.matter import FILE,learn
from studio.shared import whole

keep = dict(bed="Rock022",split="Rock026",furrow="Bark014",smooth="Bark007",
            soil="Ground106",litter="Ground048",sand="Ground080",snow="Snow006",
            cast="Concrete036",fired="Rock029",grain="Wood049",oxide="Metal041C",
            weave="Fabric045",hide="Leather033C")


def maps(folder):
    name = folder.name
    def read(channel,mode="L"):
        with Image.open(folder/f"{name}_1K-JPG_{channel}.jpg") as pic:
            return np.asarray(pic.convert(mode).resize((256,256),Image.Resampling.LANCZOS),float)/255
    h = read("Displacement")
    # Calibrate the unknown depth scale against normal maps across the whole set.
    n = read("NormalGL","RGB")*2-1
    slope = np.std(n[:,:,:2])/max(.001,np.std(np.gradient(h))*256)
    piece = (read("Color","RGB"),h,read("Roughness")) if name in keep.values() else None
    return slope,piece


def build(root):
    from studio.crew import each,several
    source = root/"sources.json"
    names = json.loads(source.read_text()) if source.exists() else sorted(
        d.name for d in root.iterdir() if all((d/f"{d.name}_1K-JPG_{c}.jpg").is_file() for c in ("Displacement","NormalGL")))
    missing = set(keep.values())-set(names)
    if missing: sys.exit("Add the 1K JPG sets for "+", ".join(sorted(missing)))
    samples = dict(zip(names,each(maps,[root/name for name in names])))
    depth = np.median([slope for slope,_ in samples.values()])
    calls = []
    for name in keep.values():
        slope,(c,h,r) = samples[name]
        calls.append((learn,c,(h-h.mean())*np.clip(slope,.5*depth,2*depth),r))
    data = {}
    for key,(g,t) in zip(keep,several(calls)):
        data[key],data[key+"_curve"] = g,t
    with whole(FILE) as fresh:
        np.savez_compressed(fresh,**data)


if __name__=="__main__":
    from studio.make_matter import build
    if len(sys.argv)!=2 or not Path(sys.argv[1]).is_dir():
        sys.exit("Pass a folder with the ambientCG 1K JPG sets")
    try: build(Path(sys.argv[1]))
    except (OSError,ValueError) as exc: sys.exit(f"Check the map folders and sources.json. {exc}")
