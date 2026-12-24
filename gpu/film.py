"""Native Warp rays in linear Rec.709. Surface conventions follow Core.metal (Nick, Apache-2.0).

The original Core kernel stays independent. The film kernel integrates the pupil, time,
direct lighting, mirror/glass paths and cosine-weighted diffuse paths before display.
"""
import warp as wp

from kernels import View, World, grain, noise_hash, sample_offset, saturate, sky


@wp.struct
class Film:
    lamps: wp.array2d(dtype=wp.vec4)
    optics: wp.array(dtype=wp.vec3)
    area: wp.vec3
    radius: float
    softness: float
    air: float
    samples: int
    subframe: int
    count: int
    jitter: wp.vec2
    depth: int
    rays: int
    bounces: int
    adaptive: float
    translucent: int


@wp.struct
class Surface:
    p: wp.vec3
    n: wp.vec3
    face: wp.vec3
    albedo: wp.vec3
    diffuse: wp.vec3
    f0: wp.vec3
    rough: float
    brush: float
    emit: float
    transmission: float
    thickness: float
    skin: float
    opacity: float


@wp.func
def frac(x: float):
    return x - wp.floor(x)


@wp.func
def axis(n: wp.vec3):
    up = wp.vec3(0., 0., 1.)
    if wp.abs(n[2]) > .98:
        up = wp.vec3(0., 1., 0.)
    return wp.normalize(wp.cross(up, n))


@wp.func
def disk(n: wp.vec3, seed: float):
    # Low discrepancy across a shutter, fixed pixel phase across frames.
    a = 6.2831853 * frac(seed * .75487767)
    r = wp.sqrt(frac(seed * .56984029))
    u = axis(n)
    return r * (u * wp.cos(a) + wp.cross(n, u) * wp.sin(a))


@wp.func
def fresnel(f0: wp.vec3, cosine: float):
    return wp.lerp(f0, wp.vec3(1.), wp.pow(1. - saturate(cosine), 5.))


@wp.func
def transmission(tint: wp.vec3, metres: float):
    return wp.vec3(wp.pow(wp.max(.001, tint[0]), 10.*metres),
                   wp.pow(wp.max(.001, tint[1]), 10.*metres),
                   wp.pow(wp.max(.001, tint[2]), 10.*metres))


@wp.func
def offset(p: wp.vec3, normal: wp.vec3, direction: wp.vec3):
    bias = wp.max(.000015, .000003 * wp.length(p))
    return p + wp.where(wp.dot(normal, direction) < 0., -bias, bias) * normal


@wp.func
def surface(world: World, cfg: Film, hit: wp.MeshQueryRay, ray: wp.vec3, time: float):
    i = 3 * hit.face
    w = 1. - hit.u - hit.v
    s = Surface()
    s.p = wp.mesh_eval_position(world.mesh, hit.face, hit.u, hit.v)
    s.face = wp.normalize(hit.normal)
    s.n = wp.normalize(hit.u*world.normals[i] + hit.v*world.normals[i+1] + w*world.normals[i+2])
    if wp.dot(s.n, ray) > 0.:
        s.n = -s.n
    s.albedo = hit.u*world.materials[i,0] + hit.v*world.materials[i+1,0] + w*world.materials[i+2,0]
    finish = hit.u*world.materials[i,1] + hit.v*world.materials[i+1,1] + w*world.materials[i+2,1]
    extra = world.materials[i,2]
    optics = cfg.optics[hit.face]
    s.transmission = optics[0]
    s.brush = optics[1]
    s.thickness = optics[2]
    s.emit = extra[1]
    s.rough = wp.clamp(finish[0], .035, 1.)
    metal = saturate(finish[1])
    kind = finish[2]
    s.opacity = 1.
    if kind < -.5:
        metal = 0.
        s.rough = .62
        label = int(-kind+.5)
        if label == 4 or label == 10:
            r = wp.length(wp.vec2(finish[0], finish[1]))
            s.albedo = wp.lerp(wp.vec3(.003, .002, .005), s.albedo, wp.smoothstep(.35, .4, r))
            s.albedo = wp.lerp(s.albedo, wp.vec3(.54, .50, .47), wp.smoothstep(.94, 1., r))
            s.rough = .13
        elif label == 1 or label == 2 or label == 9:
            s.rough = .47
            s.skin = 1.
            if label == 2:
                s.rough = .31
        elif label == 3 or label == 11:
            s.rough = .38
            s.brush = .9
        elif label == 5 or label == 12:
            s.rough = .86
            s.albedo *= 1. + .35*wp.pow(1. - saturate(-wp.dot(s.n, ray)), 3.)
    elif kind > 1.5:
        # Individual smoke shells carry a seed, not a material grain value.
        q = s.p*5. + wp.vec3(kind, 0., -.23*time)
        s.opacity = .48 * wp.smoothstep(.15, .85, grain(q)) * wp.abs(wp.dot(s.n, ray))
    elif kind > 0.:
        s.albedo *= 1. + kind * (.55*(grain(s.p*2.5)-.5) + .38*(grain(s.p*18.)-.5))
    if extra[0] > 0.:
        p = s.p
        w1 = wp.sin(p[1]*4.3 + p[0]*.69 + time*1.4)
        w2 = wp.sin(p[1]*11.7 - p[0]*1.4 - time*1.85)
        s.n = wp.normalize(s.n + extra[0]*wp.vec3(.006*w1, .013*w2, 0.))
        s.rough *= 1.-.8*extra[0]
    s.f0 = wp.lerp(wp.vec3(.04+.15*extra[0]), s.albedo, metal)
    s.diffuse = s.albedo * ((1.-metal) * (1.-s.transmission))
    return s


@wp.func
def visibility(world: World, cfg: Film, origin: wp.vec3, ray: wp.vec3, limit: float):
    if world.casters == wp.uint64(0):
        return wp.vec3(1.)
    if cfg.translucent == 0:
        if wp.mesh_query_ray_anyhit(world.casters, origin, ray, limit):
            return wp.vec3(0.)
        return wp.vec3(1.)
    light = wp.vec3(1.)
    # A separate caster BVH can leave out non-shadowing objects. Its primitive
    # order follows the caster mask, indexed here through shadow_faces.
    for i in range(10):
        hit = wp.mesh_query_ray(world.casters, origin, ray, limit)
        if not hit.result:
            break
        face = world.shadow_faces[hit.face]
        through = cfg.optics[face][0]
        if world.materials[3*face, 1][2] > 1.5:
            light *= .8
        elif through <= 0.:
            return wp.vec3(0.)
        else:
            wall = cfg.optics[face][2]
            tint = transmission(world.materials[3*face, 0], wp.where(wall > 0., wall, .015))
            light = wp.cw_mul(light, tint) * through
        step = hit.t + .00005
        limit -= step
        if limit < .00001:
            break
        origin += step * ray
    return light


@wp.func
def vec(v: wp.vec4):
    return wp.vec3(v[0], v[1], v[2])


@wp.func
def light(world: World, view: View, cfg: Film, s: Surface, ray: wp.vec3, seed: float):
    # The disk light replaces the sun. Local lamps are finite capsules or cones.
    result = s.emit * s.albedo
    nv = wp.max(.001, -wp.dot(s.n, ray))
    for j in range(-1, cfg.lamps.shape[0]):
        color = view.sunlight * view.power
        dist = float(1.e10)
        width = cfg.softness
        l = wp.normalize(view.sun + width * disk(view.sun, seed))
        if j >= 0 or cfg.radius > 0.:
            to = cfg.area - s.p
            radius = cfg.radius
            if j >= 0:
                start = cfg.lamps[j,0]
                to = wp.lerp(vec(start), vec(cfg.lamps[j,1]), frac(seed*.618034)) - s.p
                radius = start[3]
                color = vec(cfg.lamps[j,2])
            d2 = wp.dot(to,to) + radius*radius
            color /= wp.max(.01, d2)
            width = radius / wp.sqrt(wp.max(1.e-8, d2))
            path = to + radius * disk(wp.normalize(to), seed)
            dist = wp.length(path)
            l = wp.normalize(path)
            if j >= 0:
                aim = cfg.lamps[j,3]
                if aim[3] > -1.:
                    color *= wp.smoothstep(aim[3], .45+.55*aim[3], -wp.dot(vec(aim), l))
        nl = wp.dot(s.n, l)
        wrap = .28*s.skin
        if nl+wrap <= 0. or dist <= .0001:
            continue
        vis = visibility(world, cfg, offset(s.p, s.face, l), l, dist-.0001)
        h = wp.normalize(l-ray)
        nh = saturate(wp.dot(s.n,h))
        f = fresnel(s.f0, -wp.dot(ray,h))
        # Anisotropic GGX with Smith masking and emitter angular broadening.
        a = wp.max(.025, s.rough*s.rough + .35*width)
        ax = a * (1.+s.brush)
        ay = a / (1.+s.brush)
        tangent = axis(s.n)
        tx = wp.dot(h,tangent)/ax
        ty = wp.dot(h, wp.cross(s.n,tangent))/ay
        d = tx*tx + ty*ty + nh*nh
        g = .5*a
        masking = (nv*(1.-g)+g) * (saturate(nl)*(1.-g)+g)
        spec = f * (.25*saturate(nl)/wp.max(.00001, ax*ay*d*d*masking))
        diffuse = wp.cw_mul(s.diffuse, wp.vec3(1.)-f) * saturate((nl+wrap)/(1.+wrap))
        result += wp.cw_mul(diffuse+spec, wp.cw_mul(vis,color))
    return result


@wp.func
def ambient(view: View, n: wp.vec3):
    return view.ambient * wp.lerp(.5*view.horizon, .5*view.zenith + wp.vec3(.75), .5+.5*n[2])


@wp.func
def indirect(world: World, view: View, cfg: Film, s: Surface, seed: float):
    total = wp.vec3(0.)
    mean = float(0.)
    variance = float(0.)
    count = int(0)
    for j in range(cfg.rays):
        path = s
        throughput = s.diffuse * .96
        incoming = wp.vec3(0.)
        index = seed*float(cfg.rays)+float(j)
        for k in range(cfg.bounces):
            u = disk(path.n, index + 15.7*float(k))
            ray = u + path.n * wp.sqrt(saturate(1.-wp.dot(u,u)))
            hit = wp.mesh_query_ray(world.mesh, offset(path.p, path.face, ray), ray, view.far)
            if not hit.result:
                incoming += wp.cw_mul(throughput, ambient(view, ray))
                break
            path = surface(world, cfg, hit, ray, view.time)
            lit = light(world, view, cfg, path, ray, index)
            incoming += wp.cw_mul(throughput, lit)
            throughput = wp.cw_mul(throughput, path.diffuse)*.96
            if wp.dot(throughput, throughput) < .0001:
                break
        # Limit individual secondary fireflies before variance estimation.
        incoming *= wp.min(1., 8./wp.max(.01, wp.length(incoming)))
        total += incoming
        count += 1
        lum = wp.dot(incoming, wp.vec3(.2126,.7152,.0722))
        delta = lum - mean
        mean += delta / float(count)
        variance += delta * (lum-mean)
        if cfg.adaptive > 0. and count >= 4:
            tolerance = cfg.adaptive * (.05 + mean)
            if variance < float(count*(count-1)) * tolerance*tolerance:
                break
    return total / float(count)


@wp.func
def scatter(world: World, view: View, cfg: Film, ray: wp.vec3, distance: float, seed: float):
    color = wp.vec3(0.)
    step = distance / 8.
    for i in range(8):
        t = (float(i) + frac(seed*.56984)) * step
        p = view.eye + t*ray
        for j in range(cfg.lamps.shape[0]):
            to = .5*(vec(cfg.lamps[j,0]) + vec(cfg.lamps[j,1])) - p
            d = wp.length(to)
            l = wp.normalize(to)
            energy = cfg.lamps[j,2]
            gain = energy[3] / wp.max(.02, d*d)
            aim = cfg.lamps[j,3]
            if aim[3] > -1.:
                gain *= wp.smoothstep(aim[3], .45+.55*aim[3], -wp.dot(l,vec(aim)))
            if gain > .0001:
                vis = visibility(world, cfg, p, l, d-.0001)
                color += wp.cw_mul(vis, vec(energy)) * (gain*wp.exp(-t*view.fog))
    return color * (.012*cfg.air*step)


@wp.func
def linear(rgb: wp.vec3):
    # The procedural sky and fog endpoints use Ashen's display convention.
    return wp.vec3(wp.pow(wp.max(0.,rgb[0]),2.2), wp.pow(wp.max(0.,rgb[1]),2.2), wp.pow(wp.max(0.,rgb[2]),2.2))


@wp.func
def trace(world: World, view: View, cfg: Film, screen: wp.vec3, seed: float):
    ray = wp.normalize(screen)
    start = view.eye + view.near * screen
    limit = (view.far-view.near) * wp.length(screen)
    weight = wp.vec3(1.)
    total = wp.vec3(0.)
    inside = bool(False)
    for depth in range(cfg.depth+1):
        if world.mesh == wp.uint64(0):
            total += wp.cw_mul(weight, linear(sky(view,ray)))
            break
        hit = wp.mesh_query_ray(world.mesh, start, ray, limit)
        if not hit.result:
            total += wp.cw_mul(weight, linear(sky(view,ray)))
            break
        s = surface(world, cfg, hit, ray, view.time)
        if depth == 0:
            distance = hit.t + view.near * wp.length(screen)
            fade = wp.exp(-view.fog * distance)
            total += (1.-fade)*linear(view.horizon)
            if cfg.air > 0. and cfg.lamps.shape[0] > 0:
                total += scatter(world,view,cfg,ray,distance,seed)
            weight *= fade
        limit = view.far
        color = light(world,view,cfg,s,ray,seed)
        if depth == 0 and cfg.rays > 0 and wp.dot(s.diffuse,s.diffuse) > .0001:
            color += indirect(world,view,cfg,s,seed)
        else:
            color += wp.cw_mul(s.diffuse,ambient(view,s.n))
        total += wp.cw_mul(weight, color) * s.opacity
        nv = saturate(-wp.dot(s.n,ray))
        f = fresnel(s.f0,nv)
        reflected = ray + 2.*nv*s.n
        if s.opacity < 1.:
            weight *= 1.-s.opacity
        elif s.transmission > .001:
            # Snell, n=1.5. Tint only inside the solid. Preserve TIR rays.
            eta = wp.where(inside, 1.5, 1./1.5)
            k = 1.-eta*eta*(1.-nv*nv)
            if inside:
                metres = hit.t
                if s.thickness > 0.:
                    metres = wp.min(metres, s.thickness/wp.max(.01,nv))
                weight = wp.cw_mul(weight, transmission(s.albedo,metres))
            if k <= 0.:
                ray = reflected
            else:
                total += wp.cw_mul(weight, wp.cw_mul(f, linear(sky(view,reflected)))) * s.transmission
                weight = wp.cw_mul(weight, wp.vec3(1.)-f) * s.transmission
                ray = wp.normalize(eta*ray+(eta*nv-wp.sqrt(k))*s.n)
                inside = not inside
        else:
            weight = wp.cw_mul(weight, f) * (1.-s.rough*s.rough)
            ray = wp.normalize(reflected + s.rough*s.rough*disk(reflected,seed))
            if wp.dot(s.n,ray) <= 0.:
                ray = reflected
        if wp.dot(weight,weight) < .0002:
            break
        if depth == cfg.depth:
            total += wp.cw_mul(weight, linear(sky(view,ray)))
            break
        start = offset(s.p, s.face, ray)
    return total


@wp.kernel(enable_backward=False)
def accumulate(world: World, view: View, cfg: Film, image: wp.array2d(dtype=wp.vec3)):
    y, x = wp.tid()
    rgb = wp.vec3(0.)
    phase = 19.*noise_hash(wp.vec3(float(x),float(y),.7))
    for j in range(cfg.samples):
        shift = sample_offset(j,cfg.samples)+cfg.jitter
        u = 2.*(float(x)+shift[0])/float(image.shape[1])-1.
        v = 1.-2.*(float(y)+shift[1])/float(image.shape[0])
        screen = view.forward + u*view.right + v*view.up
        seed = phase + float(cfg.subframe*cfg.samples+j)
        rgb += trace(world,view,cfg,screen,seed)
    if cfg.subframe > 0:
        rgb += image[y,x]
    image[y,x] = rgb


@wp.func
def mapped(x: float, aces: int):
    y = 1.-wp.exp(-wp.max(0.,x))
    if aces != 0:
        y = saturate((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14))
    if y <= .0031308:
        return 12.92*y
    return 1.055*wp.pow(y,1./2.4)-.055


@wp.kernel(enable_backward=False)
def finish(image: wp.array2d(dtype=wp.vec3), scale: float, bloom: float, detail: float, denoise: float,
           aces: int, hdr: int, dither: float, output: wp.array2d(dtype=wp.vec3)):
    y,x = wp.tid()
    rgb = scale*image[y,x]
    mean = wp.vec3(0.)
    smooth = wp.vec3(0.)
    norm = float(0.)
    halo = wp.vec3(0.)
    lum = wp.vec3(.2126,.7152,.0722)
    for i in range(9):
        dx = i%3-1
        dy = i//3-1
        for j in range(3):
            stride = 1 << (j*2)
            a = wp.clamp(x+dx*stride,0,image.shape[1]-1)
            b = wp.clamp(y+dy*stride,0,image.shape[0]-1)
            tap = image[b,a]*scale
            if j == 0:
                mean += tap/9.
                radius = .04+.28*wp.dot(rgb,lum)
                w = wp.exp(-wp.dot(tap-rgb,tap-rgb)/(radius*radius))
                smooth += w*tap
                norm += w
            halo += wp.smoothstep(.65, 1.65, wp.dot(tap,lum)) * tap / 27.
    rgb = wp.lerp(rgb,smooth/norm,denoise) + detail*(rgb-mean)/(1.+6.*wp.length(rgb-mean)) + bloom*halo
    for k in range(3):
        rgb[k] = wp.max(0.,rgb[k])
        if hdr == 0:
            rgb[k] = mapped(rgb[k],aces)
    if hdr == 0:
        # Zero-mean triangular dither at one destination code step. Fixed
        # screen coordinates stop quiet gradients from crawling over time.
        noise = noise_hash(wp.vec3(float(x),float(y),.93)) - noise_hash(wp.vec3(float(x),float(y),4.37))
        rgb += wp.vec3(noise * dither)
    output[y,x] = rgb


wp.set_module_options({"max_unroll": 1})
