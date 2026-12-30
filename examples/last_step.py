"""A brass key hits the pavement behind a runner. Render with --footsteps --impacts."""
DURATION = 1.2

def build(s, t):
    u = s.u*s.u*(3-2*s.u)
    s.camera((.34-.28*u, -.77+.57*u, .2+.03*u), (0, 0, .29*(1-u)**2), 34)
    s.light((-.75, .5, .24), 4, ambient=.34, fog=.08, horizon=(1,.54,.27), clouds=.12)
    s.floor("#384453", roughness=.32, grain=.85)
    s.person((-.95, .38, 0), heading=90, motion="run", color="#982d19")
    s.add("key", "#ffb853", (-.16, 0, .72), rot=(0, 0, 24), metallic=.9, roughness=.23,
          drop={"support":"floor", "at":.08, "velocity":[.42, 0, 0]})
