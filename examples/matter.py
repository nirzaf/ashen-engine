"""Three stones cut from the same bed."""
DURATION = 3

def build(s,t):
    s.light((-.68,-.51,.58),3.1,color=(1,.84,.64),ambient=.38,fog=0)
    s.camera((.28*s.u-.14,-1.56,.59),(0,0,.29),32)
    s.lamp((-.18,-.62,.94),"#fff2d8",.24,radius=.12,show=True)
    s.box("#28231f",(0,0,-.1),(8,8,.1))
    for i,wish in enumerate(("darker and polished","redder and more cracked","mossy and old")):
        s.sphere(pos=((i-1)*.49,0,.245),scale=.241,made=dict(like="granite",wish=wish))
