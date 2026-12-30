"""A street where every house has its own builder, year and money. Try variation=0 for one builder, or 1 for no two alike."""
DURATION = 6


def build(s, t):
    s.light(time=10.5, clouds=.3)
    s.camera((-1.5, -34+.8*t, 1.7), (2.6, -12+.8*t, 5.2), 58)
    # One house is told what became of it: seventy years old and never any money. Next door somebody just built anew.
    past = {"arcade-4": {"years": 70, "wealth": .1}, "arcade+4": {"years": 1, "wealth": 4}, "arcade-3": {"style": "shrine"}}
    s.city(town={"like": "neon", "variation": .8}, seed=8, blocks=past)
