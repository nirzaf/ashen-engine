DURATION = 4


def build(s, t):
    s.camera((-1.2 + t * .42, -13.2 + t * .48, 2.75), (0, 2.0, 1.0), 44)
    s.world("storm", hour=19.8, wind=(2.4, -3.6))
    s.box(made="rock", pos=(0, -15.5, -1.65), scale=(44, 26, 2.0), rot=(-11, 0, 0))
    s.add("sphere", pos=(-3.9, 1.9, .15), scale=(2.4, 1.9, 1.85), rot=(12, 22, 18), made="rock")
    s.add("sphere", pos=(-2.4, 2.5, -.1), scale=(1.5, 1.3, 1.15), rot=(-8, 14, 42), made="rock")
    s.add("sphere", pos=(3.7, 2.6, .25), scale=(2.7, 2.1, 2.25), rot=(-9, -18, -14), made="rock")
    s.water("shore", waves=1.15, chop=.85)
    buoy = s.add("cylinder", "#b83a24", (.4, -2.2, 0), (.34, .34, .9), roughness=.45)
    s.float(buoy)
    s.volume("campfire", (-3.5, 1.9, 1.82), size=.85)
    s.weather("storm")
