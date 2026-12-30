DURATION = 6

def build(s,t):
    y = -1.16*t
    s.orbit(4.08,-112+8*t,6,(0,y,.93),30)
    s.light(direction=(.86,-.35,.38),power=4,color=(1,.77,.57),ambient=.44,horizon=(.27,.34,.42))
    s.floor("#796252",grain=.6)
    s.crowd(places=[[-.45,0],[.45,0]],together=2,do="walk",who=[
        dict(like=7,color="#ab5635",trousers="#293846",wear=["jeans",dict(like="shirt",made=dict(weave=1.3,stiff=.28,weight=1.1))]),
        dict(like=4,color="#235061",hair="bob",wear=["jeans",dict(length=73,ease=2,collar=4,buttons=6,opening=.6,made="wool")])])
