"""Three hundred paper lights over a wet crossing."""
DURATION = 2

def build(s,t):
    s.camera((1,-11+t,1.3),(-1,5,3),52)
    s.light("moonlit")
    s.city(size=140,height=18,seed=5,wet=True,traffic=0,people=0)
    for k,ink in enumerate(("#ff5626","#ffb84a","#44d8fa")):
        places = [(i*.91-5, -7+j*1.55, 3.55+.053*(i-5.5)**2)
                  for j in range(25) for i in range(12) if (i//4+j//7)%3==k]
        s.swarm("sphere",places,scale=(.122,.122,.16),color=ink,emission=4)
    s.crowd(19,path=[(-4,-6),(4,12)],width=6,seed=8)
