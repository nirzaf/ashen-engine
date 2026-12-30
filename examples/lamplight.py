"""A shadow passes through the light of a shop window."""
DURATION = 3

def build(s,t):
    s.camera((.6-.35*t,-3.7,1.25),(0,0,.92),38)
    s.light(time=19,exposure=0)
    s.floor("#655e58",made="stone")
    s.box("#a18a7c",(0,1,0),(10,.2,4),made="plaster")
    s.lamp((-1.5,-.72,1.85),"#ff9144",5,radius=.2,show=True)
    s.lamp((1.42,.7,.4),"#62bfff",1.6,.14,to=(1.42,.7,2.4),show=True)
    s.person((-1.8,0,0),motion="walk",heading=90,color="#396978")
