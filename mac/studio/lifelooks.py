"""Optional looks for lifelike pictures, asked for through the environment. The OpenGL renderer draws them. Without them
every picture stays as it was."""
import math
import os
import sys

LOOKS = {"ASHEN_PEACH_FUZZ": (0.0, .2),     # optical thickness of the down of a face; 0 is off
         "ASHEN_SOFT_FILTER": (.35, 1.0)}   # sigma of a bell-shaped pixel filter, in pixels; 0 keeps the square one. A
                                            # narrower bell moves the looks closer together than the square does: rougher edges
told = set()                                # values that were said to be wrong


def looks():
    """The looks asked for, as {name: number}. A look that is off is left out, and so is one whose value cannot be used,
    which is said once: a switch somebody mistyped must not stop a film."""
    asked = {}
    for name, (low, high) in LOOKS.items():
        text = os.environ.get(name, "").strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if value == 0:
            continue
        if low <= value <= high:
            asked[name] = value
        elif (name, text) not in told:
            told.add((name, text))
            print(f"{name}={text[:40]} is left off. It takes 0, which is off, or a number from {low:g} to {high:g}", file=sys.stderr)
    return asked
