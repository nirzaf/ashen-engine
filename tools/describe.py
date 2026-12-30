"""Check every named example without drawing.

Run with the engine Python and -IB tools/describe.py metal or opengl.
After changing a schema or a sample, use metal --write, then check both.
Fields are checked against their schema. Scene, film, sound and command
fragments also run in context. Python calls are bound, never executed.
"""
import ast
from functools import cache, partial
import inspect
from itertools import batched, combinations
import json
import re
import shlex
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    if sys.argv[1:] not in (["metal"],["opengl"],["metal","--write"]): raise SystemExit(__doc__)
    paths = ("linux/lib","linux","mac") if sys.argv[1]=="opengl" else ("mac",)
    sys.path[:0] = [str(ROOT/p) for p in (*paths,"tools")]
    import ready

from studio import agent, ask, film, quality, schema, sound
from studio.crew import each
from studio.direct import Stage
from studio.scene import check_axes

backend = None


def roots():
    scene = schema.SCENE["properties"]
    return {**agent.SECTIONS, "town":schema.TOWN, "city":schema.record(schema.CITY),
            "volume":scene["volumes"]["additionalProperties"],
            **{k:scene[k] for k in ("water","weather","world","season")},
            **{k:agent.inputs(k,backend=backend) for k in agent.offered(backend)}}


def declarations():
    for head,root in roots().items():
        yield head,root
        yield from walk(head,root)


def walk(path,q):
    for key,child in q.get("properties",{}).items():
        yield path+"."+key,child
        yield from walk(path+"."+key,child)
    if isinstance(child:=q.get("additionalProperties"),dict) and agent.members(q):
        key = "0" if q.get("propertyNames",{}).get("pattern","").startswith(r"^\d") else "ID"
        yield path+"."+key,agent.members(q)
        yield from walk(path+"."+key,child)
    for child in q.get("anyOf",[]): yield from walk(path,child)
    if "items" in q: yield from walk(path,q["items"])
    for i,child in enumerate(q.get("prefixItems",[])):
        yield from walk(path+"."+str(i),child)


def batch(names, backend, raw):
    if raw: ask.examples = dict
    rows = {}
    for name in names:
        a = agent.answer(name,backend=backend) if name else agent.direct_request(["describe"],backend=backend)
        if any(a.get(k) is not None for k in ("example","python","json","file")):
            rows[name] = {k:a[k] for k in ("name","example","python","json","fields","schema","file") if k in a}
    return rows


def extras():
    return ["","wish","clothes","garments",*("hair "+word for word in ask.TIES),*ask.preset_index()]


def collect(specs,raw):
    from describe import batch
    if raw: ask.examples = dict
    names = dict.fromkeys(specs)
    names.update(dict.fromkeys("object "+k for k in schema.SHAPES))
    names.update(dict.fromkeys("s."+k for k in ask.names()))
    names.update(dict.fromkeys(["point","listen","s",*ask.HELPERS,*ask.library(backend).exact]))
    names.update(dict.fromkeys(extras()))
    rows = each(partial(batch,backend=backend,raw=raw),batched(names,512))
    return {k:v for row in rows for k,v in row.items()}


@cache
def source(name):
    return json.loads((ROOT/"examples"/(name+".json")).read_text())


def scene(data):
    laid = schema.check(data)
    check_axes(laid)
    for view in laid.get("views",{}).values():
        check_axes(dict(laid,camera=view,tracks={}))


def context(path):
    path = re.sub(r"^scene\.objects\.ID\.","object.",path)
    path = path.removeprefix("object.") if path.startswith("object.person.") else path
    path = re.sub(r"^filmed\.shots\.","shot.",path)
    path = re.sub(r"^(render|score|filmed\.sound)\.(?=("+ "|".join(sound.OPTIONS)+r")(\.|$))","sound.",path)
    return path


def fragment(path,q,part):
    head,*middle,key = context(path).split(".")
    if middle and key!="ID" and key not in part:
        # A field such as an installed voice can have no portable value. Give the complete row.
        parent = ".".join([head,*middle])
        return fragment(parent,roots()[head]["properties"][middle[0]],part)
    value = next(iter(part.values())) if key=="ID" else part[key]
    schema.validate(value,q,path)
    if head=="object" and middle==["objects"] and key=="ID":
        schema.validate(part,schema.OBJECT["objects"])
        part = {"objects":part}
    elif head=="scene" and middle and key=="ID":
        schema.validate(part,schema.SCENE["properties"][middle[0]])
        part = {middle[0]:part}
    elif head=="sound" and len(middle)==1 and middle[0] in sound.OPTIONS:
        base = sound.OPTIONS[middle[0]]
        if "items" in base:
            rows = source("steps/film")["sound"].get(middle[0],[])
            row = rows[0] if rows else ask.sample(base["items"])
            if "kind" in row and "material" not in part: row = dict(row,kind="tone")
            part = {middle[0]:[{**row,**part}]}
            if "surfaces" in part: part.update(cues=source("steps/film")["sound"]["cues"])
        else:
            part = {middle[0]:part}
    elif len(middle)==1 and head in ("object","person","scene"):
        name, = middle
        for row in sources(head):
            if name not in row: continue
            old = row[name]
            first = old[0] if isinstance(old,list) and old else old
            if not isinstance(first,dict) or key not in first: continue
            new = {**first,**part}
            if isinstance(old,list): new = [new,*old[1:]]
            whole = {name:new}
            if head=="scene": return scene({**row,**whole})
            # The rest of this row may itself rely on its original scene.
            try: fragment(head+"."+name,roots()[head]["properties"][name],{name:old})
            except ValueError: continue
            return fragment(head+"."+name,roots()[head]["properties"][name],whole)
        return
    elif middle:
        return
    if head=="sound" and set(part)&sound.OPTIONS.keys():
        if "dialogue" in part and not Path(sound.SAY).is_file():
            if "voice" in part["dialogue"][0]: raise ValueError("No speech voices")
            return
        sound.plan(part,3)
    elif head in agent.ACTIONS:
        spec = agent.inputs(head,backend=backend)
        args = {k:ask.sample(spec["properties"][k]) for k in spec["required"]}
        if head=="inspect":
            args = dict(take="shot-aaaaaaaa",spot=[.5,.5]) if key in schema.POINT else dict(scene="start")
        schema.validate({**args,**part},spec)
        if head in agent.DEFAULT_SIZE:
            (backend.resolve if backend else quality._plan)(part,head,"draft",960,540,1,60)
        if head=="film" and key=="set":
            film.Film(ROOT/"examples",doc=value)
    elif head in ("filmed","shot"):
        if head=="shot" and ("camera" in part or "dialogue" in part and not Path(sound.SAY).is_file()): return
        doc = {"shots":[{"scene":"start"}]}
        if head=="shot": doc["shots"][0].update(part)
        else: doc.update(part)
        film.Film(ROOT/"examples",doc=doc)
    elif head=="scene":
        scene(agent.merge(source("start"),part))
    elif head=="object":
        for shape in schema.USED_BY.get(key,("sphere",)):
            obj = dict(shape=shape,material="gold")
            if shape in schema.OBJECT: obj[shape] = "hero"
            if "objects" in part: obj = {}
            if "except" in part: obj["copies"] = source("halo")["objects"]["side"]["copies"]
            data = agent.merge(source("start"),{"objects":{"extra":{**obj,**part}}})
            data["objects"].update(hero=dict(shape="person"), desk=source("keyfall")["objects"]["desk"])
            data["materials"]["oak"] = source("keyfall")["materials"]["oak"]
            try: return scene(data)
            except ValueError as e: last = e
        raise last
    elif head=="person":
        data = agent.merge(source("pickup"),{"objects":{"hero":{"person":part}}})
        data["objects"]["trail"] = dict(shape="terrain",material="oak")
        scene(data)
    elif head in ("camera","lamp","material","light","volume","water","weather","world","season"):
        patch = {"lamp":{"lamps":{"key":{"position":[0,0,2],**part}}},
                 "volume":{"volumes":{"fog":part}},
                 "material":{"materials":{"jacket":part}}}.get(head,{head:part})
        scene(agent.merge(source("pickup"),patch))


def python(code):
    for n in ast.walk(ast.parse(code)):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=="s":
            inspect.signature(getattr(Stage,n.func.attr)).bind(None,*n.args,**{k.arg:k.value for k in n.keywords if k.arg})


def inspect_one(path,a,specs):
    q = specs.get(path)
    ex = a.get("example")
    if path in agent.ACTIONS:
        spec = agent.inputs(path,backend=backend)
        if set(a["fields"])!={"action",*spec["properties"]} or a["schema"]["required"]!=["action",*spec["required"]]: raise ValueError("JSON fields")
    if isinstance(ex,dict) and q is not None and "." in path: fragment(path,q,ex)
    if isinstance(ex,dict) and "action" in ex:
        schema.validate({k:v for k,v in ex.items() if k!="action"},agent.inputs(ex["action"],backend=backend))
    if isinstance(ex,dict) and q is None and a.get("name") in specs: fragment(a["name"],specs[a["name"]],ex)
    if isinstance(ex,str):
        if ex.startswith("describe "): agent.answer(ex[9:],backend=backend)
        elif ex.startswith("./run.sh agent "):
            args = shlex.split(ex)[2:]
            if args[0]!="describe": agent.arguments(args,backend=backend).parse_args(args)
        else: python(ex)
    if "json" in a:
        if "version" in a["json"]: scene(a["json"])
    for k in ("python","file"):
        if k in a: python(a[k])


@cache
def sources(head):
    scenes = [source(k) for k in agent.BUILTINS]
    objects = [obj for data in scenes for obj in data["objects"].values()]
    doc = source("steps/film")
    rows = {"scene":scenes, "object":objects+scenes, "person":[o["person"] for o in objects if "person" in o],
            "shot":doc["shots"], "filmed":[doc], "film":[{"set":{"shots":doc["shots"]}}],
            "sound":[doc["sound"],source("dialogue.mix")]}.get(head,[])
    return [doc["look"]] if head in agent.DEFAULT_SIZE else rows


def pieces(path,part):
    """Try complete fields, then keep the siblings they need, from the same example."""
    head,*middle,key = path.split(".")
    rows = sources(head)
    if head in agent.DEFAULT_SIZE:
        spec = agent.inputs(head,backend=backend)
        for name,q in spec.get("dependentSchemas",{}).get(key,{}).get("properties",{}).items():
            yield {**part,name:ask.sample(q)}
    parents = rows
    for word in middle:
        rows = [item for row in rows if word in row for item in (row[word] if isinstance(row[word],list) else [row[word]]) if isinstance(item,dict)]
    if key=="ID":
        for row in rows:
            for k,v in row.items(): yield {k:v}
        return
    for row in rows:
        if key not in row: continue
        yield {key:row[key]}
        if len(row)<12:
            others = [k for k in row if k!=key]
            for n in range(1,len(row)):
                for keep in combinations(others,n):
                    yield {key:row[key],**{k:row[k] for k in keep}}

    if len(middle)==1:
        field, = middle
        for row in parents:
            if field in row: yield {field:row[field]}


def check(raw):
    specs = {}
    for path,q in declarations():
        if path in specs and specs[path] is not q: q = {"anyOf":[specs[path],q]}
        specs[path] = q
    answers = collect(specs,raw)
    bad = {}
    fields = {p for p in answers if p in specs and "." in p}
    for path,a in answers.items():
        try: inspect_one(path,a,specs)
        except (ValueError,TypeError,SyntaxError,KeyError) as exc:
            bad[path] = (getattr(exc,"path",""),str(exc)[:90])
    print(f"{len(answers)-len(bad)}/{len(answers)} descriptions, {len(fields-bad.keys())}/{len(fields)} fields")
    if raw:
        table = {}
        for name,msg in bad.items():
            path = context(name if name in specs else answers[name]["name"])
            if path in table: continue
            if path not in specs: raise ValueError((path,msg))
            for part in pieces(path,answers[name]["example"]):
                try: fragment(path,specs[path],part)
                except (ValueError,KeyError): continue
                table[path] = part
                break
            else:
                raise ValueError((path,msg))
        rows = [f'  "{k}": '+json.dumps(v,separators=(",",":")) for k,v in sorted(table.items())]
        (ROOT/"mac/studio/samples.json").write_text("{\n"+",\n".join(rows)+"\n}\n")
    else:
        for name,msg in bad.items(): print(name,*msg)
        if bad: raise SystemExit(1)


if __name__=="__main__":
    if sys.argv[1]=="opengl":
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
    start = perf_counter()
    check("--write" in sys.argv)
    print(f"{sys.argv[1]} in {perf_counter()-start:.2f} s")
