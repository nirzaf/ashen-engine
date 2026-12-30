"""A narrow street of bars at ten in the evening. Try hour=5 for the same street asleep, or bustle=2 for a festival."""
DURATION = 6


def build(s, t):
    s.world(hour=22, wet=1, haze=.2)
    s.camera((-1.2, -30+.6*t, 1.6), (-3.2, -18+.6*t, 1.5), 42)
    noodles = {"like": "lunch", "name": "NOODLES", "hours": [11, 2], "people": 5, "linger": 4}
    s.city(town={"like": "neon", "rooms": [["bar", "tea", noodles, "books"], ["flat", "hotel"], "flat"]}, seed=8, bustle=1)
