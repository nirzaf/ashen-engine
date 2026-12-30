"""One clock for what lands in a shot: the motion ends and its sound begins on the same frame."""
from .schema import Problem


class Timeline:
    """What lands, by name: its frame, and the rest of a sound cue, by default an impact.
    LANDS = Timeline(60, {"stone": {"frame": 81, "gain": 1.5}, "coin": {"frame": 90, "kind": "tick"}})
    LANDS.time("stone") gives seconds for the motion and SOUNDTRACK = {"cues": LANDS.cues()} the sounds. A draft at another
    frame rate keeps the same seconds."""

    def __init__(self, fps, events):
        for name, e in events.items():
            if type(e.get("frame")) is not int or e["frame"] < 0: raise Problem(f"timeline.{name}.frame", "Give the frame it lands on, a whole number from 0")
        self.fps, self.events = fps, events

    def time(self, name):
        if name not in self.events: raise Problem("timeline", f"Nothing here is called {name}. It has {', '.join(self.events)}")
        return self.events[name]["frame"]/self.fps

    def cues(self):
        return [{"kind": "impact", **{k: v for k, v in e.items() if k != "frame"}, "at": self.time(name)} for name, e in self.events.items()]
