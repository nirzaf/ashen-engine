"""First Light. The observatory wakes above a flooded mountain pass."""
from math import pi, cos, sin

from ashen_core import lathe

DURATION = 6
PILLAR = lathe([(.55,-.25),(.55,.11),(.44,.14),(.43,.23),(.32,.26),(.26,.28),
                (.17,.86),(.25,.88),(.25,.92),(.12,.94),(.12,.99),(.04,1.13)], 8)
GLOW = lathe([(.25,.87),(.27,.88),(.26,.90),(.2,.92)], 8)
FINIAL = lathe([(.048,1.09),(.077,1.13),(.018,1.2)], 8)

def build(s, t):
    u = (1-cos(pi*s.u))*.5
    p = (0, 0, 3.38)
    s.camera((-5.2+7*u, -16.2+5.3*u, .83+2.25*u), (0, 0, 2.91+.43*u), 35-1*u)
    s.light((-.65,.74,.18), 3.3, (1,.62,.32), ambient=.24, fog=.022,
            horizon=(.73,.42,.31), zenith=(.006,.04,.12), stars=1, clouds=.34)
    s.water(tag=1)
    for i in range(3):
        s.add("terrain","#1b263c",(0,10+i*18,-.35),(27+14*i,31,11+5*i),
              seed=31+i,tag=2,shadow=False)
    # Bronze armillary with independently precessing hoops.
    for i in range(5):
        r = 2.58-.21*i
        tilt = 90+sin(i*1.2)*u*55
        turn = (1-u)*66*cos(i*1.8)+12*sin(t+i)
        rot = (tilt, 0, turn)
        s.add("ring","#cb8442",p,r,rot,tube=.034 if i==0 else .02,metallic=1,tag=3)
        s.add("ring","#ff9735",p,r-.078,rot,tube=.004,emission=3,tag=4)
    for i in range(72):
        a = (i*5 + t*5)*pi/180
        radius = 2.81 if i%6==0 else 2.74
        x,z = radius*cos(a),radius*sin(a)
        s.add("box","#ffc97c",(x,0,z+p[2]),(.12 if i%6==0 else .034,.14,.22 if i%6==0 else .09),
              (0,90-a*180/pi,0),metallic=.85,tag=3 if i%6 else 4)
    s.add("sphere","#112543",p,1.23-.48*u,tag=5,name="lens")
    s.add("sparks","#ffc166",(0,0,.08),(4,2,7),count=920,emission=3,shadow=False,tag=4)
    for side in (-1,1):
        for i in range(8):
            x,y = side*(3.9+.28*i),2-i*2.0
            h = 2.3+.67*cos(i*2)
            for mesh,tag in ((PILLAR,3),(GLOW,4),(FINIAL,4)):
                s.add(mesh,"#473938",(x,y,-.19),(1,1,h),tag=tag,grain=.87)

COMMON = """
float strata(float3 p) {
    return coreGrain(p)*.54 + coreGrain(p*2.1)*.26 + coreGrain(p*4.3)*.13 + coreGrain(p*9.1)*.07;
}
"""

SKY = """
float h = max(ray.z,0.f);
float3 dawn = float3(1,.39,.12);
float sunD = length(ray - normalize(float3(-.38,1,.115)));
float3 baseSky = mix(float3(.96,.49,.29),float3(.045,.16,.27),smoothstep(0.f,.31f,h));
baseSky = mix(baseSky, float3(.008,.031,.108), smoothstep(.24f,.48f,h));
sky = baseSky*.64 + sky*.36 + dawn*(.51*exp(-sunD*5.)+.6*exp(-sunD*30.));
sky += float3(1,.85,.54)*(1.-smoothstep(.019,.021,sunD));
float2 q = (ray.xz-float2(.379,.269))/.132;
float d = length(q);
float3 planet = normalize(float3(q,sqrt(max(0.f,1.-d*d))));
float bands = strata(planet*float3(1.,9.,1.)+t*.025);
float3 moon = float3(.055,.115,.21)+pow(saturate(dot(planet,normalize(float3(-1,-.3,-.48)))),.6)
             * mix(float3(.49,.22,.10),float3(1,.79,.52),bands);
sky = mix(sky,moon,.79*(1.-smoothstep(.99,1.,d))*step(0.,ray.y));
sky += float3(.7,.63,.46)*exp(-abs(d-1.)*46.)*.42*step(0.,ray.y);
"""

SURFACE = """
float3 gold = float3(1.,.52,.15);
float3 centre = float3(0,0,3.38);
float r = length(p-centre);
float opening = smoothstep(.7,5.,t);
if (tag==1.) {
    float noise = strata(float3(p.x*.63,p.y*4.+t*.46,t*.21));
    rgb = rgb*float3(.77,.91,1.) + (noise-.5)*.12;
    rgb += float3(.13,.72,.94)*.22*exp(-abs(p.x)*.8)*(noise+.1);
} else if (tag==2.) {
    float fog = 1.-exp(-length(eyeVector)*.042);
    float value = saturate(dot(n,normalize(float3(-.6,-.4,.38))));
    float3 rock = float3(.021,.048,.084)+value*float3(.22,.10,.048)*strata(p*1.7);
    rgb = mix(rock,float3(.64,.37,.31)*exp(-p.z*.062),fog*fog);
    float strataEdge = strata(float3(p.xy*1.8,p.z*8.));
    rgb *= .8+.32*strataEdge+.14*value;
    rgb += float3(.095,.125,.17)*exp(-p.z*1.8);
} else if (tag==3.) {
    float3 refl = reflect(-v,n);
    float sheen = pow(saturate(1.-abs(refl.z-.32)),18.);
    float edge = pow(1.-saturate(dot(n,v)),3.);
    float k = strata(p*21.);
    rgb = rgb*.56 + (.65*sheen+.22*edge)*gold*(.7+k);
    if (abs(p.x)>3.2) rgb += gold*(.18*edge+.19*pow(k,3.)+.065*abs(sin(23.*p.z)));
    rgb += (.11+.65*opening)*float3(.05,.75,.98)*saturate(dot(n,normalize(centre-p)))*exp(-r*.26);
} else if (tag==4.) {
    rgb = float3(1,.72,.34)+float3(0,.14,.16)*sin(8.*p.z+t*2.);
} else if (tag==5.) {
    float edge = 1.-saturate(dot(n,v));
    float3 q = n*2.+float3(0,t*.16,0);
    float noise = strata(q+strata(q*2.2)*1.4);
    float vein = pow(saturate(1.-abs(noise-.49)*8.),4.);
    float3 blue = float3(.12,.84,1.);
    rgb = float3(.003,.02,.07)+blue*(.25*noise+opening*(.6*noise+vein)+pow(edge,2.)*1.46);
    rgb += float3(.9,.89,.63)*pow(edge,8.);
}
"""

POST = """
float2 wh = view.viewportAndFlags.xy;
float4 cp = view.camera * float4(0,0,3.38,1);
float2 q = (uv-.5-cp.xy/cp.w*float2(.5,-.5))*float2(wh.x/wh.y,1);
float reveal = smoothstep(1.,5.8,t);
float glint = exp(-abs(q.y)*320.)*exp(-abs(q.x)*4.);
color += float3(.13,.71,1.)*(glint*.37+exp(-length(q)*6.)*.21)*reveal;
float3 bloom = 0;
for (int i=0; i<20; ++i) {
    float angle = 2.39996*float(i);
    int2 delta = int2(float2(cos(angle),sin(angle))*wh.y*.024*pow((i+.5)/20.,1.6));
    float3 c = image.read(uint2(clamp(int2(xy)+delta,int2(0),int2(wh)-1))).rgb;
    bloom += c*smoothstep(.76,1.,max(c.r,c.b));
}
color += bloom*.029;
float3 shine = float3(0);
#if defined(ASHEN_PQ) && ASHEN_PQ
shine = .8*(1.-exp(-max(color-1.,float3(0))));    // an HDR film goes on past white
#endif
color = pow(saturate(color)+shine,float3(1.07,1.04,.98))*(1.-.74*dot(uv-.5,uv-.5));
color += (studioHash(float3(float2(xy),t))-.5)*.021;
"""

def score(t):
    """Stereo glass bells, bowed fifths and an expanding bass pulse."""
    import numpy as np
    from numpy import exp, sin, maximum
    tau = 2*pi
    def side(k):
        wash = sum(sin(tau*f*(1+k*.001)*t + .42*sin(tau*.35*t+i)) / (1+i*.43)
                   for i,f in enumerate((73.416,110,146.83,220,277.18,329.63)))
        music = .145*wash*(.42+.54*sin(pi*t/6))
        for i,(on,f) in enumerate(((0,440),(.93,659.25),(1.91,830.61),(2.8,1174.66),(3.4,554.37),(4.06,880))):
            a = maximum(0,t-on-.012*((-1)**i*k+1))
            bell = sin(tau*f*a) + .34*sin(tau*f*2.005*a) + .14*sin(tau*f*3.98*a)
            music += .089*bell*(1-exp(-22*a))*exp(-1.13*a)
        a = maximum(0,t-2.72)
        music += .33*sin(tau*(36.71*a+1.2*(1-exp(-13*a))))*exp(-1.35*a)
        return np.tanh(music*1.4)*np.clip(t*3,0,1)*np.clip((6-t)*1.3,0,1)
    return np.column_stack([side(-1),side(1)])
