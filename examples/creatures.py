"""Two animals that do not exist, each a few rows: one furred, one scaled. Try ./run.sh shot examples/creatures.py preview"""
DURATION = 4


def pair(name,path,**fields):
    return {name+k:dict(fields,path=[[s*x,*p] for x,*p in path]) for k,s in (("_l",1),("_r",-1))}


def animal(trunk,neck,head,tail,eye,ear,fore,hind,nose,mouth,**row):
    """Paths are [x,y,z,radius,depth] in metres, facing -Y. A head is its skull: eyes, nose and mouth cut into it."""
    return dict(row,segments=dict(trunk=trunk,neck=neck,head=dict(level=1,path=head),tail=tail,
        nose=dict(path=nose,color="#2a1c1e",coat=False,wet=.7,nostril=1),mouth=dict(path=mouth,mouth=True,color="#3a201c"),
        **pair("eye",eye[0],eye=eye[1]),**pair("ear",ear[0],**ear[1]),
        **pair("fore",fore[0],**fore[1]),**pair("hind",hind[0],**hind[1])))


# A small dusk fox: silver-blue fur, a huge brush, cream chest, dark socks and ears.
MOONFOX = animal(
    color="#56647e",belly="#d9d3c4",kg=7,coat=dict(length=3),
    marks=[dict(color="#1b1c2a",on=["fore","hind"],below=.13,soft=.6),dict(color="#e9e4d8",on=["tail"],near=[0,.62,.45,.14]),
           dict(color="#c9d2e4",spots=2.2,share=.22,on=["trunk"],face=[0,0,1])],
    trunk=[[0,.2,.3,.02],[0,.15,.31,.07,.08],[0,.04,.3,.064,.074],[0,-.08,.31,.074,.095],[0,-.15,.3,.03,.05]],
    neck=[[0,-.09,.33,.066,.076],[0,-.15,.39,.05,.056],[0,-.19,.43,.042]],
    head=[[0,-.17,.45,.022],[0,-.215,.458,.064,.056],[0,-.26,.44,.045,.038],[0,-.335,.42,.018,.016]],
    tail=dict(swing=[9,0,22],lag=.35,coat=dict(length=8,tuft=.6,curl=.15),path=[[0,.19,.33,.03],[0,.33,.36,.05],[0,.48,.4,.062],[0,.63,.46,.04],[0,.7,.53,.008]]),
    eye=([[.026,-.248,.462,.011],[.039,-.28,.461,.011]],"#d8a12c"),
    ear=([[.036,-.21,.49,.028,.015],[.056,-.21,.54,.035,.011],[.074,-.212,.595,.024,.008],[.088,-.212,.63,.003]],dict(cup=.7,open=[.2,-1,0],color="#2b2e42")),
    nose=[[0,-.33,.424,.011,.009],[0,-.342,.425,.012,.01],[0,-.347,.423,.005]],
    mouth=[[0,-.27,.402,.031,.002],[0,-.315,.404,.019,.002],[0,-.34,.408,.004,.002]],
    fore=([[.052,-.095,.29,.036,.05],[.056,-.07,.17,.022,.03],[.052,-.105,.05,.015],[.052,-.115,.018,.016]],dict(foot="toes",swell=[.1,.05,0])),
    hind=([[.05,.14,.3,.046,.068],[.066,.08,.18,.032,.042],[.062,.19,.09,.016],[.06,.16,.018,.016]],dict(foot="toes",swell=[.1,-.05,-.1])))

# A marsh drake: overlapping green scales, a yellow belly, dark bands and a row of red plates down its back.
DRAKE = animal(
    color="#3f6b46",belly="#d3b45a",kg=60,coat=dict(like="scales",length=3,vane=3),
    marks=[dict(color="#16301f",stripes=16,share=.34,on=["trunk","tail"],face=[0,0,1],soft=.6),dict(color="#b06a32",near=[0,-.7,.8,.1],soft=.8)],
    trunk=[[0,.36,.45,.04],[0,.27,.46,.14,.15],[0,.06,.45,.15,.16],[0,-.16,.47,.15,.18],[0,-.3,.47,.06,.09]],
    neck=[[0,-.2,.5,.115,.13],[0,-.34,.64,.075,.085],[0,-.4,.78,.06],[0,-.47,.84,.055]],
    head=[[0,-.43,.85,.03],[0,-.5,.87,.09,.075],[0,-.59,.84,.063,.05],[0,-.72,.8,.032,.026]],
    tail=dict(swing=[5,0,18],lag=.45,path=[[0,.3,.46,.12],[0,.55,.38,.085],[0,.82,.27,.05],[0,1.08,.19,.028],[0,1.3,.22,.006]]),
    eye=([[.045,-.54,.895,.021],[.069,-.575,.892,.021]],"#e2b01e"),
    ear=([[.05,-.46,.91,.03,.012],[.09,-.38,.97,.02,.008],[.11,-.29,1.0,.003]],dict(cup=.5,open=[.6,-1,0],color="#6e4a2c",coat=False,horn=True)),
    nose=[[0,-.7,.812,.022,.014],[0,-.728,.81,.022,.014],[0,-.742,.804,.008]],
    mouth=[[0,-.53,.792,.058,.003],[0,-.64,.782,.038,.003],[0,-.735,.782,.008,.003]],
    fore=([[.12,-.19,.44,.07,.1],[.17,-.14,.25,.042,.055],[.16,-.22,.07,.028],[.162,-.245,.028,.03]],dict(foot="claw",swell=[.15,.05,0])),
    hind=([[.12,.22,.45,.09,.13],[.18,.12,.27,.055,.07],[.165,.3,.12,.03],[.17,.24,.03,.032]],dict(foot="claw",swell=[.15,-.05,-.1])))
for i,y in enumerate((-.14,-.03,.08,.19,.3,.42,.54)):
    z = .6 if y<.32 else .6-(y-.3)*.55
    DRAKE["segments"][f"plate{i}"] = dict(path=[[0,y,z-.05,.008,.04],[0,y+.035,z+.035,.006,.022],[0,y+.075,z+.065,.001]],color="#7a3b24",coat=False,join=False,wet=.3,level=0,horn=True)


def build(s,t):
    s.floor("#59604a",made="stone")
    s.light(direction=(.6,-.55,.55),color=(1,.93,.84),power=3.4,ambient=.62,horizon=(.62,.68,.74),zenith=(.25,.38,.6))
    s.person(rig=MOONFOX,do=["wait"],name="fox",pos=(-.75,0,0),heading=62)
    s.person(rig=DRAKE,do=["wait"],name="drake",pos=(.55,.1,0),heading=-55)
    s.camera((0,-3.6,1.15),(.02,0,.5),32)
