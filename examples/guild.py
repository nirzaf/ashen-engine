DURATION = 4

def build(s,t):
    s.camera((-12+1.47*t,1.42-1.13*s.u,1.63),(-3+1.47*t,0,2.42),51)
    s.light(sun=(169,25),fog=.008)
    s.floor("#887654",made="earth",size=280)
    rail = dict(profile=[[.86,0],[.88,.08],[.91,.08],[.95,.21],[1,.21]])
    homes = [dict(like="timber",storeys=n,parts=["window",door,"beam","column","brace",rail,
                  dict(like="shutter",chance=.56),dict(like="line",storey=1,side=0,chance=.22)],
                  trim="#604333",cap="#744c35",door=leaf,lay=[.17,.23],setbacks={"1":1.055})
             for n,door,leaf in [(2,"door","#39736e"),(3,"studded","#875031"),(2,"door","#89342a")]]
    s.city(size=57,seed=19,traffic=0,people=0,town=dict(style=homes,years=24,grown=.48,spacing=8,
           width=2.5,kerb=.64,winding=1.5,colors=["#edbc86","#f9dead","#dec3a0"]))
