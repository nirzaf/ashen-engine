"""A red deer and a camel written from nothing, in the words every animal uses: joints with radius and depth, what
shows under the skin at each joint, forms drawn on it, hooves or pads. Try ./run.sh shot examples/herd.py preview"""
DURATION = 2


def pair(name,path,**fields):
    return {name+k:dict(fields,path=[[s*x,*p] for x,*p in path]) for k,s in (("_l",1),("_r",-1))}


def antler(name,path):
    return pair(name,path,color="#5e4429",coat=False,join=False,horn=True,level=1,wet=.1)


HOOVES = dict(like="hoof",toes=2,width=1.35)
STAG = dict(color="#8b5833",belly="#c3a47c",kg=160,coat=dict(length=1.8),
    marks=[dict(color="#e6d8bd",near=[0,.55,.95,.15],soft=.5),dict(color="#4a2f1f",on=["fore","hind"],below=.42,soft=.8),
           dict(color="#3a2619",near=[0,-.93,1.34,.1],soft=.9),dict(color="#d9c7a6",near=[0,-.9,1.29,.06],soft=.6)],
    form=[dict(path=[[.06,-.76,1.515],[.062,-.81,1.49]],radius=.024,rise=.007),dict(path=[[.045,-.83,1.44],[.028,-.92,1.37]],radius=.022,rise=-.006),
          dict(path=[[.058,-.73,1.43]],radius=.055,rise=.008,flat=.5),dict(path=[[.034,-.822,1.452],[.046,-.838,1.438]],radius=.008,rise=-.003,color="#6a4630")],
    segments=dict(
        trunk=dict(path=[[0,.53,.95,.04],[0,.46,.96,.13,.16],[0,.3,.95,.17,.19],[0,.08,.92,.15,.18],[0,-.12,.885,.165,.22],
                         [0,-.3,.9,.16,.235],[0,-.43,.93,.12,.2],[0,-.51,.95,.06,.11]],under=dict(chest=dict(at=6,size=.8))),
        neck=dict(path=[[0,-.36,.98,.095,.165],[0,-.52,1.15,.062,.108],[0,-.62,1.31,.048,.074],[0,-.7,1.43,.046,.06]],coat=dict(length=4,fringe=1.4)),
        head=dict(level=1,square=.4,path=[[0,-.66,1.47,.03],[0,-.735,1.468,.062,.072],[0,-.81,1.428,.05,.068],[0,-.89,1.372,.035,.047],[0,-.93,1.348,.029,.035]]),
        muzzle=dict(join=True,square=.5,color="#6b4a34",path=[[0,-.86,1.38,.038,.048],[0,-.928,1.343,.033,.037]]),
        nose=dict(color="#1f1715",coat=False,wet=.55,nostril=1,square=.45,path=[[0,-.925,1.35,.03,.025],[0,-.952,1.348,.032,.027],[0,-.968,1.348,.024,.019]]),
        mouth=dict(mouth=True,color="#3a2418",path=[[0,-.86,1.318,.037,.001],[0,-.915,1.311,.028,.001],[0,-.952,1.316,.004,.001]]),
        tail=dict(color="#d9c9a8",swing=[14,0,10],lag=.2,coat=dict(length=6,tuft=.4),path=[[0,.51,1.01,.035],[0,.565,.95,.032],[0,.585,.86,.01]]),
        **pair("eye",[[.042,-.775,1.485,.022],[.064,-.797,1.483,.018]],eye="#26140a"),
        **pair("ear",[[.048,-.705,1.515,.025,.018],[.11,-.685,1.566,.038,.014],[.162,-.67,1.607,.003]],cup=.8,open=[.2,-1,0],inner="#96705a",swing=[6,0,9],lag=.2),
        **antler("beam",[[.032,-.728,1.515,.03],[.036,-.722,1.545,.019],[.075,-.69,1.66,.016],[.17,-.615,1.79,.014],[.225,-.64,1.94,.011],[.2,-.71,2.07,.004]]),
        **antler("brow",[[.042,-.728,1.565,.012],[.07,-.85,1.62,.008],[.075,-.885,1.7,.003]]),
        **antler("bez",[[.1,-.67,1.7,.011],[.16,-.76,1.75,.007],[.175,-.78,1.84,.003]]),
        **antler("crown",[[.205,-.63,1.87,.01],[.215,-.53,1.96,.007],[.2,-.5,2.05,.003]]),
        **pair("fore",[[.082,-.36,.93,.066,.12],[.107,-.325,.665,.043,.07],[.105,-.35,.385,.022,.029],[.105,-.345,.14,.018,.022],[.105,-.39,.06,.024]],
                      foot=HOOVES,swell=[.1,.03,-.14,0],under=dict(muscle=1,elbow=1,knee=2,cord=2,fetlock=3)),
        **pair("hind",[[.085,.36,.96,.075,.16],[.118,.25,.67,.052,.095],[.115,.455,.41,.022,.034],[.11,.435,.14,.018,.024],[.11,.395,.06,.024]],
                      foot=HOOVES,swell=[.14,.04,-.14,0],under=dict(muscle=dict(at=1,turn=130),stifle=1,hock=2,cord=2,fetlock=3))))

PADS = dict(like="toes",toes=2,width=2,length=1.5,pad=.85,nail=.3,color="#8a6c4c")
# A camel paces: the two legs of one side swing nearly together.
CAMEL = dict(color="#b68d5c",belly="#cfae80",kg=520,coat=dict(length=2.4,curl=.5,tuft=.7),gait=dict(like="walk",offset=.1),
    marks=[dict(color="#8d6a43",near=[0,.05,2.05,.28],soft=.8),dict(color="#8a6a4a",near=[0,-1.75,2.03,.07],soft=.9)],
    form=[dict(path=[[.085,-1.4,2.245],[.1,-1.47,2.235]],radius=.042,rise=.028),dict(path=[[.06,-1.52,2.09],[.045,-1.62,2.045]],radius=.04,rise=-.012),
          # slit nostrils high on the muzzle, and a split upper lip
          dict(path=[[.026,-1.748,2.052],[.048,-1.725,2.072],[.052,-1.685,2.074]],radius=.015,rise=-.012,color="#241710"),
          dict(path=[[.02,-1.745,2.075],[.058,-1.71,2.092]],radius=.018,rise=.008),
          dict(path=[[0,-1.765,2.03],[0,-1.755,1.998]],radius=.009,rise=-.006,color="#6a4c36"),
          # the hard pads a camel kneels on
          dict(on="fore",path=[[1.93,0,1],[2.07,0,1]],radius=1,rise=.14,flat=.5,color="#8b6c4e",hair=.3)],
    segments=dict(
        trunk=dict(path=[[0,.72,1.45,.05],[0,.64,1.5,.2,.25],[0,.42,1.53,.25,.3],[0,.16,1.56,.26,.32],[0,-.12,1.55,.28,.38],
                         [0,-.42,1.51,.28,.42],[0,-.61,1.5,.21,.33],[0,-.74,1.5,.08,.16]],under=dict(chest=6)),
        hump=dict(join=True,coat=dict(length=6,curl=.6),path=[[0,.42,1.72,.08,.08],[0,.14,1.96,.19,.19],[0,-.1,2.0,.17,.16],[0,-.34,1.83,.07,.07]]),
        neck=dict(path=[[0,-.6,1.45,.13,.23],[0,-.95,1.31,.09,.15],[0,-1.17,1.45,.075,.115],[0,-1.23,1.74,.065,.09],[0,-1.26,2.0,.064,.085],[0,-1.33,2.13,.064,.078]],
                  coat=dict(length=6,fringe=2,curl=.5)),
        head=dict(level=1,square=.35,path=[[0,-1.29,2.17,.045],[0,-1.39,2.175,.1,.105],[0,-1.51,2.12,.066,.082],[0,-1.62,2.07,.05,.06],[0,-1.69,2.045,.045,.05]]),
        muzzle=dict(join=True,square=.3,color="#a98660",coat=dict(length=.7),path=[[0,-1.6,2.065,.062,.062],[0,-1.715,2.025,.06,.055]]),
        lip=dict(join=True,color="#a98660",coat=dict(length=.5),path=[[0,-1.69,2.035,.05,.04],[0,-1.755,2.005,.042,.036],[0,-1.768,1.975,.025,.02]]),
        mouth=dict(mouth=True,color="#5a3e2c",path=[[0,-1.6,1.995,.052,.002],[0,-1.69,1.985,.042,.002],[0,-1.75,1.995,.006,.002]]),
        tail=dict(swing=[6,0,14],lag=.3,path=[[0,.7,1.55,.045],[0,.79,1.4,.026],[0,.81,1.1,.017],[0,.81,.93,.012]]),
        brush=dict(color="#4e3824",swing=[6,0,14],lag=.34,join=False,coat=dict(length=18,tuft=.6,count=1400,width=.12,lie=[0,0,-1]),path=[[0,.81,1.0,.018],[0,.81,.9,.012]]),
        **pair("eye",[[.07,-1.425,2.2,.028],[.1,-1.452,2.198,.022]],eye="#1d100a"),
        **pair("ear",[[.07,-1.33,2.245,.026,.018],[.11,-1.305,2.3,.032,.015],[.125,-1.295,2.34,.008,.006]],cup=.85,open=[.3,-1,0],swing=[5,0,8],lag=.2),
        **pair("fore",[[.135,-.5,1.45,.1,.19],[.2,-.47,1.04,.066,.1],[.19,-.52,.57,.034,.046],[.187,-.5,.21,.032,.038],[.187,-.55,.075,.046]],
                      foot=PADS,swell=[.14,.05,-.12,0],under=dict(muscle=1,elbow=1,knee=dict(at=2,size=1.25),cord=2,fetlock=3)),
        **pair("hind",[[.11,.55,1.5,.095,.22],[.2,.39,1.05,.072,.13],[.2,.66,.62,.032,.052],[.19,.625,.21,.03,.038],[.19,.575,.075,.044]],
                      foot=PADS,swell=[.14,.05,-.12,0],under=dict(muscle=dict(at=1,turn=130),stifle=1,hock=2,cord=2,fetlock=3))))


def build(s,t):
    s.floor("#77694f",made="sand")
    s.light(time=16.5)
    s.person(rig=STAG,do=["wait"],name="stag",pos=(-.85,0,0),heading=68)
    s.person(rig=CAMEL,do=["wait"],name="camel",pos=(1.1,.5,0),heading=-62)
    s.camera((0,-6.4,1.7),(.1,0,1.15),32)
