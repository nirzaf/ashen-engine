"""Two walks on the salt shore. Change the number of leg pairs or the weight of the shell."""
DURATION = 6
shell = dict(back=[[0,.32,.29,.03],[0,.13,.35,.16],[0,-.09,.38,.19],[0,-.29,.33,.08]],
             crest=dict(color="#d49355",path=[[0,.19,.45,.03],[0,0,.52,.065],[0,-.17,.51,.04]]))
for d in (-1,1):
    shell["horn"+str(d)] = dict(swing=[5,0,4],color="#d49355",path=[[d*.09,-.19,.445,.02],[d*.18,-.28,.56,.012],[d*.22,-.39,.58,.005]])
    shell["eye"+str(d)] = dict(color="#27202b",path=[[d*.08,-.24,.38,.035],[d*.08,-.28,.39,.028]])
    for i,y in enumerate([-.17,0,.17]):
        shell[f"scale{d}_{i}"] = dict(color="#427478",path=[[d*.06,y,.476,.031],[d*.139,y,.409,.043],[d*.15,y,.34,.012]])
        shell[f"leg{d}_{i}"] = dict(foot=True,path=[[d*.11,y,.32,.045],[d*.28,y,.39,.036],[d*.32,y,.025,.025]])

def build(s,t):
    s.floor("#685749",made="stone")
    s.light(direction=(.63,.4,.32),color=(1,.72,.48),power=4,ambient=.51,horizon=(.14,.21,.24))
    s.person((-.48,0,0),rig="dog",do=[dict(like="walk",travel=3,by=6)],name="hound")
    s.person((.52,0,0),rig=dict(segments=shell),do=[dict(travel=3,by=6)],name="shell")
    s.camera((1.91-.59*t,-3.21-.5*t,.67),(0,-.12-.5*t,.37),21)
