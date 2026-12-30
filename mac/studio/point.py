"""Ask what a spot in a take means. ./run.sh agent point TAKE X Y --at S, or ashen_inspect with take,
spot: [X,Y] and at. Across and down from the top left, 0 to 1. On a board or watch sheet point into
the whole picture. Read on from the lens back, change for the source, only_this for one copy of a row, and tracks for what moves it.
Give to for a second spot, or area as a list of points round a patch, largest things first."""
from collections import Counter
from copy import copy
import json
from pathlib import Path
import re
import sys

import numpy as np

from . import closer, hand as hands
from .direct import Script, Stage
from .hand import both, laid_out, written
from .notice import AIR
from .reel import Home
from .scene import Shot
from .surfaces import Refinement


class Calls(dict):
    """Where each name entered the stage, past s.person, s.mesh and the other helpers, and what each thing was called with."""
    def __init__(self):
        self.lines, self.told = {}, {}

    def clear(self):
        super().clear()
        self.told.clear()

    def record(self, key):
        f = sys._getframe(1)
        while f.f_globals["__name__"] in (Script.__module__, Stage.__module__, __name__, hands.__name__):
            f = f.f_back
        self.lines[key] = dict(file=f.f_code.co_filename, line=f.f_lineno)

    def grown(self, name, parts):
        """What a call put here got these parts later, such as the signs of a building. They come from the same line."""
        self.lines.update({part: dict(self.lines[name]) for part in parts})
        for one in self.told.values():
            if name in one["keys"]: one["keys"][(i := one["keys"].index(name)+1):i] = parts

    def __setitem__(self, key, mesh):
        if key not in self: self.record(key)
        super().__setitem__(key, mesh)


def vertices(mesh, faces, start=None, ways=()):
    """The posed vertices, and the faces to look at. A mesh for the GPU may carry only a few points for framing.
    With rays from a start, dense hair is posed only where they can meet it."""
    if not hasattr(mesh, "rest"):
        return mesh.positions, faces
    p = mesh.rest.positions
    if hasattr(mesh, "bind"):
        from .bones import bent
        out = np.empty_like(p)
        def pose(ids):
            for i in range(0, len(ids), 32768):
                at = ids[i:i+32768]
                out[at] = bent(p[at], mesh.bind[at], mesh.bones)
        if start is None or len(p) <= 300000:
            pose(np.arange(len(p)))
            return out, faces
        # One point tells where the 16 around it went. Reach over every face that starts among them.
        block = np.arange(len(p))//16
        some = np.minimum(np.arange(0, len(p), 16)+8, len(p)-1)
        pose(some)
        wide = np.zeros(len(some))
        own = block[faces[:,0]]
        for corner in faces.T:
            np.maximum.at(wide, own, np.linalg.norm(p[corner]-p[some[own]], axis=1))
        keep = np.zeros(len(some), bool)
        for ray in ways:
            d = out[some]-start
            d = d-np.outer(d @ ray/(ray @ ray), ray)
            keep |= np.einsum("ij,ij->i", d, d) <= (1.3*wide+.005)**2
        faces = faces[keep[own]]
        far = np.ones(len(p), bool)
        far[faces] = far[some] = False
        out[far] = out[some[block[far]]]
        far[some] = True
        pose(np.flatnonzero(~far))
        return out, faces
    from .model import bent
    if mesh.amounts:
        p = p.copy()
        for start, n, weight in mesh.amounts:
            row = mesh.shapes[start:start+n]
            p[row["at"]] += weight*row["p"]
    return p if mesh.bones is None else bent(p, mesh.skin, mesh.bones), faces


def copies(one, rays, eye):
    """Rule out whole copies before looking at their faces."""
    if not hasattr(one, "records"):
        yield 0, one.transform, one.position
        return
    place = one.records[:, :12].reshape(-1, 3, 4)
    p = place[:, :, 3]-eye
    near = np.zeros(len(place), bool)
    for ray in rays:
        d = p-np.outer(p @ ray/(ray @ ray), ray)
        near |= np.einsum("ij,ij->i", d, d) <= one.reach**2
    for i in np.flatnonzero(near):
        yield int(i), place[i, :, :3], place[i, :, 3]


def intersections(q, faces, spots, camera):
    """Project without dividing by depth. A triangle astride the lens can still cover the spot."""
    x, y, z = q.T
    for k, (u, v) in enumerate(spots):
        a, b = x-u*z, y-v*z
        side = (a < 0).astype("u1")+2*(b < 0)
        for first in range(0, len(faces), 200000):
            ids = faces[first:first+200000]
            i, j, l = side[ids].T
            near = ((i ^ j) | (i ^ l)) == 3
            if not near.any():
                continue
            f = ids[near]
            # Signed areas opposite the three corners give the depth along this ray.
            A, B, C = a[f].T
            D, E, F = b[f].T
            r, s, t = B*F-C*E, C*D-A*F, A*E-B*D
            with np.errstate(divide="ignore", invalid="ignore"):
                depth = (np.stack((r,s,t), 1)*z[f]).sum(1)/(r+s+t)
            inside = (((r >= 0) & (s >= 0) & (t >= 0)) | ((r <= 0) & (s <= 0) & (t <= 0)))
            good = inside & (depth >= camera.near) & (depth <= camera.far)
            if good.any():
                m = np.where(good, depth, np.inf).argmin()
                yield k, float(depth[m]), int(f[m,0])


def named(data, key, i):
    """Undo the multiplication of group and child copies, last way last."""
    words = key.split(".")
    for j in reversed(range(len(words))):
        if j+1 < len(words) and words[j+1][0].isdigit():
            continue
        if numbers := data.get("numbers", {}).get(".".join(words[:j+1])):
            i, n = divmod(i, len(numbers))
            words.insert(j+1, numbers[n])
    return ".".join(words)


def describe(shot, calls, key, one, i, vertex, q, faces, near, start, towns=()):
    data, mesh, mat = shot.data, one.mesh, one.material
    item = data.get("objects", {}).get(key, {})
    name = whole = named(data, key, i)
    info = {"letter":one.letter} if hasattr(one,"letter") else {}
    if calls is not None and hasattr(one, "records"):
        if not hasattr(one,"who"):
            info["copy"] = int(one.ids[i]) if one.ids is not None else i
            name += "."+str(info["copy"])
    crowd = hasattr(one,"who") and key not in towns
    if crowd:                                          # crowd.12 is one person, for the lens and for except
        name = whole = f"{key}.{one.who[i]}"
        if calls is not None and (own := next((n for n,c in calls.told.items() if c["call"]=="crowd" and key in c["keys"]), None)):
            info["one"] = f"{own}.{one.who[i]}"
            info["only_this"] = f'HAND["{info["one"]}"]'
    if (part := getattr(one, "part", None)) and key!=getattr(one,"known_as",None):
        name += "."+part
    if regions := getattr(mesh, "regions", None):
        q = q[start:min((j for j in regions if j > start), default=len(q))]
        part = regions[start]
        if isinstance(part, tuple):
            part, info["letter"] = str(part[0]), part[1]
        name += "."+part
    shown = q[q[:,2] >= near]
    if len(shown) < len(q):                            # include where a floor cuts through the near plane
        if start or hasattr(mesh,"regions"):
            faces = faces[(faces[:,0] >= start) & (faces[:,0] < start+len(q))]-start
        ahead = q[faces,2] >= near
        crossing = faces[ahead.any(1) & ~ahead.all(1)]
        if len(crossing):
            a, b = q[crossing], q[crossing[:,[1,2,0]]]
            keep = (a[:,:,2] >= near) != (b[:,:,2] >= near)
            a, b = a[keep], b[keep]
            shown = np.vstack((shown, a+(b-a)*((near-a[:,2:])/(b-a)[:,2:])))
    xy = shown[:,:2]/shown[:,2:]
    info["box"] = np.r_[xy.min(0),xy.max(0)].clip(0,1).round(5).tolist()
    look = {k:getattr(mat,k) for k in ("color","roughness","metallic","grain","transmission","reflection","emission") if k=="roughness" or getattr(mat,k,0)}
    if hasattr(one, "records") and calls is not None:
        look.pop("color", None)
        look.update(linear_rgb=one.records[i,24:27].astype(float).round(5).tolist(), emission=float(one.records[i,19]))
    if paint := getattr(rest := getattr(mesh,"rest",mesh), "paint", None):
        look = dict(surface="paint", linear_rgb=paint.numbers[:3].astype(float).round(5).tolist(),
                    roughness=round(float(paint.numbers[4]),5), metallic=round(float(paint.numbers[5]),5))
    elif hasattr(rest, "surface"):
        raw = rest.surface[vertex]
        kind = -round(float(raw[5]))
        rgb = raw[:3]
        if rgb[0] < 0 and hasattr(one,"who"):          # clothes that each one has in another colour
            dye = int(one.records[i,32+int(-rgb[0]-1)])
            rgb = np.array([dye>>16,dye>>8&255,dye&255])**2/65025*rgb[1]
        look = dict(linear_rgb=rgb.astype(float).round(5).tolist())
        if getattr(rest,"hair",False): look["surface"] = "hair"
        if 1 <= kind <= 7:
            look["surface"] = ("skin","lip","hair","eye","fabric","leather","ink")[kind-1]
    if calls is not None:
        change = calls.lines[key]
    elif key=="$.water": change = key
    elif key.startswith("lamp "):
        change = "$.lamps."+key[5:]
    else:
        path = data.get("paths", {}).get(key, "$.objects."+key)
        if "material" in item and "linear_rgb" not in look:
            look["name"] = item["material"]
        field = next((k for k in ("person","sculpture","place","model","figure","text","picture","drop","land","material") if k in item), "")
        if item.get("shape") in ("crowd","city","plant"): field = ""
        if item.get("shape")=="building" and getattr(one,"part",None):
            field = "sign" if "sign" in item else "style"
            look.pop("name",None)
        if "ground" in item and (getattr(one,"part",None) or "").startswith("layer"):
            field = "ground"
            look.pop("name",None)
            if isinstance(item["ground"],dict) and "layers" in item["ground"]:
                layer,_,piece = one.part[5:].partition(".")
                field += ".layers."+layer+(".pieces."+piece if piece else "")
        if item.get("shape")=="person" and look.get("surface") in item.get("person",{}):
            field += "."+look["surface"]
        change = (path+"."+field).rstrip(".")
        if any(w[0].isdigit() for w in whole.split(".")): info["one"] = whole
        for override in reversed(list(re.finditer(r"\.except\.\d+(?:\.\d+)*", path))):
            here = shot.written                        # an override may have inherited this field
            for word in re.findall(r"\d+(?:\.\d+)*|[a-z][\w-]*", change):
                here = here.get(word,{})
            if here != {}: break
            change = change[:override.start()]+change[override.end():]
        if whole != key:                               # change speaks of every copy, only_this of the one under the spot
            words = re.sub(r"\.(\d+(?:\.\d+)*)", r".except.\1", whole)
            one_path = "$.objects."+re.sub(r"(?<!except)\.(?=[a-z_])(?!except\b)", ".objects.", words)+("."+field if field else "")
            if one_path != change:
                info["only_this"] = one_path
        roots = ["objects."+key+".", "materials."+item.get("material","")+"."]
        roots.extend("groups."+g+"." for g in data.get("layout",{}).get(key,()) if isinstance(g,str))
        if tracks := [data.get("said",{}).get(t,t) for t in data.get("tracks",{}) if t.startswith(tuple(roots))]:
            info["tracks"] = tracks
    return dict(name=name, change=change, material=look, **info)


def pick(shot, at, aspect, height, look, spots, area, seen=None):
    """What lies under the spots. Somebody who has the scene already gives it as `seen`, and is told whose each thing is."""
    if seen:
        calls, scene, camera, meshes = seen.calls, copy(seen.scene), seen.camera, dict(seen.meshes)
        scene.objects = [copy(one) for one in scene.objects]
    else:
        calls = Calls() if isinstance(shot, Script) else None
        shot.picture_height = height
        shot.piece_detail = height if look.get("geometry")!="original" else None
        scene, camera = shot.frame(at, calls=calls) if calls is not None else shot.frame(at)
        meshes = shot.meshes
    data = shot.data
    for name, one in zip(meshes, scene.objects):
        one.owner = name
        if calls is None and hasattr(one,"records") and not getattr(one,"covered",False):
            one.ids = np.arange(one.count)
    if any(hasattr(one.mesh,"rule") for one in scene.objects):
        from .grow import seen as grown
        grown(scene,camera,aspect,height)
    if look.get("geometry") != "original":
        fine = Refinement(data, height)
        fine.apply(scene, meshes)
        fine.seen(scene, camera, {})
    m = camera.matrix(aspect).astype(float)
    screen = np.stack(((m[0]+m[3])/2, (m[3]-m[1])/2, m[3]))[:,:3]
    eye = np.asarray(camera.eye)
    rays = np.column_stack((spots, np.ones(len(spots)))) @ np.linalg.inv(screen).T
    layers = [[] for _ in spots]
    towns = getattr(scene,"towns",{})
    for one in scene.objects:
        key, mesh = one.owner, one.mesh
        shape = data.get("objects",{}).get(key,{}).get("shape") or getattr(one,"studio_primitive",(None,))[0]
        paint = getattr(getattr(mesh,"rest",mesh),"paint",None)
        clear = shape in (*AIR,"place") or hasattr(mesh,"smoke") or one.material.transmission > 0 or getattr(paint,"veil",False)
        p = None
        details = {}
        for i, turn, pos in copies(one, rays, eye):
            if p is None:
                rest = getattr(mesh,"rest",mesh).positions
                faces = np.asarray(mesh.corners if hasattr(mesh,"corners") else np.arange(len(rest))).reshape(-1,3)
                back = np.linalg.inv(turn)
                p, faces = vertices(mesh, faces, *(() if hasattr(one,"records") else (back @ (eye-pos), rays @ back.T)))
            if hasattr(mesh,"stride") and one.records[i,28]<0:
                a,b,u = one.records[i,24:27]
                p = (1-u)*mesh.positions[int(a):int(a)+mesh.stride]+u*mesh.positions[int(b):int(b)+mesh.stride]
            q = p @ (screen @ turn).T+screen @ (pos-eye)
            visible = faces
            if hasattr(one,"drawn"):
                first,last = one.records[i,[29,35]].astype(int)
                visible = faces[first:last]
            for k, depth, v in intersections(q, visible, spots, camera):
                row = int(one.ids[i]) if calls is None and getattr(one,"ids",None) is not None and not hasattr(one,"who") else i
                region = max((j for j in getattr(mesh,"regions",()) if j<=v), default=0)
                if (i,region) not in details:
                    details[i,region] = describe(shot, calls, key, one, row, v, q, faces, camera.near, region, towns)
                hit = details[i,region].copy()
                d = depth*rays[k]
                hit.update(world=(eye+d).round(5).tolist(), distance=round(float(np.linalg.norm(d)),5))
                if seen: hit["owner"] = key
                else: hit.pop("one",None)
                if key in towns and one.owner == key and not getattr(one,"part",None):
                    town = towns[key]
                    plots = getattr(mesh,"plots",{})
                    block = plots.get(max((j for j in plots if 4*j<=v),default=0))
                    if hasattr(one,"who"):
                        hit["name"] = key+".person"
                    elif block and mesh.lines and block in mesh.lines:
                        hit["name"] = f"{key} street {block}"
                    elif block:
                        hit["name"] = f"{key} block {mesh.names.get(block,block)}"
                        if calls is not None:
                            whose = next((n for n,c in calls.told.items() if key in c["keys"]),key)
                            hit["only_this"] = f'HAND["{whose}.{block}"]'
                            if seen: hit["one"] = f"{whose}.{block}"
                        else: hit["only_this"] = f'{hit["change"]}.blocks["{block}"]'
                    else:
                        hit["name"] = key+" street"
                layers[k].append((depth, clear, hit))
    def front(hits):
        seen = set()
        for _, clear, hit in sorted(hits, key=lambda h:h[0]):
            if hit["name"] in seen: continue
            yield hit
            seen.add(hit["name"])
            if not clear or len(seen) == 3: return
        yield dict(name="sky", change=calls.lines.get(None) if calls is not None else "$.world" if "world" in data and "light" not in data else "$.light", box=[0,0,1,1],
                   material=dict(horizon=list(scene.horizon),zenith=list(scene.zenith)))
    rows = [list(front(h)) for h in layers]
    result = dict(on=rows[0])
    if area:
        sizes = Counter(h["name"] for row in rows for h in row)
        by_name = {h["name"]:h for row in rows for h in row}
        result["on"] = [dict(by_name[n], share=round(size/len(rows),3)) for n,size in sizes.most_common(3)]
    elif len(rows)>1:
        result["there"] = rows[1]
    view, lo, _ = shot.interval(at)
    result["view"] = view
    for j, cut in enumerate(data.get("cuts",())):
        if lo == cut["at"]:
            result["cut"] = f"$.cuts[{j}]" if calls is None else lo
    if tracks := [k for k in data.get("tracks",{}) if k.startswith("camera." if view=="camera" else f"views.{view}.")]:
        result["camera_tracks"] = tracks
    return result


def patch(points):
    """Sample the inside of a stroke, including small patches on a large picture."""
    p = np.array(points)
    x, y = np.mgrid[.05:1:.1, .05:1:.1].reshape(2,-1)*np.ptp(p, axis=0)[:,None]+p.min(0)[:,None]
    inside = np.zeros(len(x), bool)
    for (a,b), (c,d) in zip(p, np.roll(p, 1, axis=0)):
        if b != d:
            inside ^= ((y>b) != (y>d)) & (x < a+(y-b)*(c-a)/(d-b))
    return np.column_stack((x[inside],y[inside])) if inside.any() else p


def grid(receipt, file):
    """Columns and rows. For older sheets recover the grid from the actual image and the shape of one still."""
    if receipt.get("sheet"):
        return receipt["sheet"]
    from PIL import Image
    with Image.open(file) as image:
        w, h = image.size
    a, b = receipt["plan"]["output"]
    n = len(receipt["stills"])
    possible = []
    for cols in range(1, n+1):
        rows = -(-n//cols)
        if w%cols == h%rows == 0 and abs(w//cols*b-h//rows*a) <= a+b:
            possible.append((cols, rows))
    if len(possible) != 1: raise ValueError("Open one still beside the sheet")
    return possible[0]


def measure(file):
    """Width and height of a picture or a movie."""
    if file.suffix.lower() in (".mp4", ".mov", ".m4v"):
        import media
        about = media.info(file)
        return about["width"], about["height"]
    from PIL import Image
    with Image.open(file) as image: return image.size


def in_frame(spots, layout):
    """A row-major cell number and the coordinates within that frame."""
    cols, rows = layout
    places = spots*(cols, rows)
    cell = np.minimum(places.astype(int), [cols-1, rows-1])
    if np.any(cell != cell[0]): raise ValueError("Point inside one frame of the sheet")
    return int(cell[0] @ [1,cols]), places-cell


def point(take, spot, at=0, to=None, area=None, *, drawing=None, local=True, progress=None, source=None, scene=None, receipt=None, hand=None, view=None):
    """Find the original picture before asking its scene. A missing scene never costs the person their note. A picture that
    lies somewhere else comes with the `source` take it was made in, or with its scene and receipt. Who pointed at it in the
    bench saw it with the changes of a `hand` on it, and maybe from a `view` of their own."""
    from .agent import TAKES
    from .film import FILMS, latest, read
    from PIL import Image
    result = dict(spot=spot, at=at, on=[])
    try:
        if drawing or Path(take).expanduser().resolve().is_relative_to(TAKES.resolve()): source = scene = None
        if source: scene = None                                # the picture of that take shows the same
        if (source or scene) and not local: raise ValueError("Ask about movies outside takes on the command line")
        file = Path(drawing or source or take).expanduser()
        if len(file.parts)==1 and (not local or not file.exists()):
            file = (TAKES/file if (TAKES/file).is_dir() else FILMS/file)
        file = file.resolve()
        folder = file if file.is_dir() else file.parent
        if not local and not folder.is_relative_to(TAKES):
            raise ValueError("Choose a local take ID")
        receipt = json.loads(Path(receipt).read_text()) if scene and receipt else {} if scene else read(folder/"receipt.json")
        if file.is_dir() and not drawing:
            file = (folder/Path(receipt["file"]).name if receipt.get("file") else
                    latest(folder) or next(folder.glob("*.jpg"), folder))
        spots = patch(area) if area else np.array([spot, to] if to else [spot], float)
        if file.name=="sheet.png" and not scene:
            with Image.open(file) as image:
                for i,(x,y,w,h,label) in enumerate(json.loads(image.info.get("cells","[]"))):
                    part = (spots*image.size-[x,y])/[w,h]
                    if ((part >= 0) & (part < 1)).all():
                        result.update(cell=i+1, view=label, in_frame=part[0].round(6).tolist())
                        break
            raise ValueError("This is a work sheet without a saved scene")
        if not (drawing or scene) and file.suffix.lower() == ".jpg" and file.name != "board.jpg":
            with Image.open(file) as image:
                cells = json.loads(image.info.get("comment", b"{}"))
                spots *= image.size
            if "frames" not in cells:
                raise ValueError("There is no frame map for this picture")
            for i,(x,y,t) in enumerate(cells["frames"]):
                part = (spots-[x,y])/cells["cell"]
                if ((part >= 0) & (part < 1)).all():
                    spots, at = part, t
                    result.update(cell=i+1, at=t)
                    break
            else:
                raise ValueError("Point inside one frame of the sheet")
            file = Path(read(folder/"source.json").get("movie", folder/Path(cells["movie"]).name)).resolve()
            folder, receipt = file.parent, read(file.parent/"receipt.json")
            if not local and not folder.is_relative_to(TAKES):
                raise ValueError("Ask about movies outside takes on the command line")
            if file.stat().st_mtime_ns != cells["stamp"]:
                raise ValueError("The movie changed after this sheet was made")
        if drawing and not receipt:
            for path in closer.live.FOLDER.glob("*.json"):
                live = read(path)
                if live.get("folder") == str(folder) and "revision" in live:
                    receipt = dict(live, action=live["doing"], options={"geometry": live["geometry"]})
                    break
        while not scene and receipt.get("action")=="score" and receipt.get("source_film"):
            film = Path(receipt["source_film"]).resolve()
            if not local and not film.is_relative_to(TAKES) or film.stat().st_mtime_ns >= file.stat().st_mtime_ns:
                raise ValueError("The original movie is outside takes or changed after scoring")
            file, folder, receipt = film, film.parent, read(film.parent/"receipt.json")
        height = receipt.get("plan",{}).get("internal",[0,receipt.get("height")])[1]
        action = receipt.get("action")
        if receipt:
            if not (drawing or scene) and (not file.is_file() or file.name != Path(receipt["file"]).name and not (action=="render" and file.name in ("film.mp4","film.mov"))):
                raise ValueError("This picture does not match the take")
            rate = receipt.get("fps",receipt["options"].get("fps",60))
            if action=="board" or action=="preview" and receipt.get("stills"):
                if drawing:
                    i = round(at*rate)
                else:
                    i, spots = in_frame(spots, grid(receipt, file) if action=="preview" else (3,2))
                result["cell"] = i+1
                if action=="preview":
                    if not 0 <= i < len(receipt["stills"]): raise ValueError("Point inside a picture on the sheet")
                    at = receipt["stills"][i]["at"]
                elif receipt.get("times"): at = receipt["times"][i]
            elif action=="preview":
                at = receipt["at"]
            elif action=="render" or scene and action=="score":
                k = min(receipt["frames"]-1, int((at+.0005)*rate))
                result["frame"], at = k, k/rate
            else:
                raise ValueError("There is no scene for this take")
        elif not scene and not (folder/"film.json").is_file():
            raise ValueError("There is no saved scene for this picture")
        elif drawing:
            if not read(folder/"pieces"/"now.json"):
                raise ValueError("This drawing of the film has ended")
            file = None
        result["at"] = at
        shape = None
        if scene and not receipt:
            width, height = measure(file)                      # as finely as it was drawn, as far as anyone can tell
            shape = width/height
        name, what, t, until, look, fps, aspect = closer.source(folder, file, at, point=result, receipt=receipt, local=local, scene=scene, shape=shape)
        if name:
            height = result.pop("height")
            result["scene_at"] = round(t,6)
        elif receipt and receipt["revision"] != closer.told(what):
            raise ValueError("The scene changed since the picture was drawn")
        if "cell" in result: result["in_frame"] = spots[0].round(6).tolist()
        if progress: progress({**result, "why":"The scene did not answer in time for the note"})
        with Home():
            shot = closer.made(what)
            if hand:
                if isinstance(shot,Script): shot.data["hand"] = both(shot.data.get("hand",{}),laid_out(hand))
                else: shot = Shot(written(shot.written,hand))
            if view: shot.data["look"] = closer.looked(view)
            if name:
                shot.data["duration"] = max(shot.data["duration"],until)
            elif action=="board":
                t = result["at"] = float(np.linspace(0,max(0,shot.data["duration"]-1/rate),6)[i])
            result.update(pick(shot, t, aspect, height, look, spots, area))
    except MemoryError as exc:
        from .agent import failure
        problem = failure(exc)
        result.update(problem, why=problem["message"])
    except Exception as exc:
        result["why"] = str(exc) if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else "There is no usable scene for this picture"
    return result


def explain(*, local=False):
    """One answer at a time, so a slow last note never costs the earlier answers."""
    for i, note in enumerate(json.load(sys.stdin)):
        if "file" in note and "spot" in note:
            def give(result):
                if "view" in note: result = {k: v for k, v in result.items() if k != "view"}      # the camera the person turned stays with their words
                print(json.dumps([i,result]), flush=True)
            if "changed" in note:                    # another film lies there now, and what is on the spot in that one is not what they meant
                give({"on":[], "why":"The film was drawn again after these words were begun. Look at seen, the picture they were written about"})
                continue
            give(point(note["file"], local=local, progress=give, **{k:note[k] for k in ("spot","at","drawing","to","area","scene","receipt","hand","view") if k in note}, source=note.get("take")))
