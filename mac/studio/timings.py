"""Optional interval timings for one Studio render. Workers return numbers with
the frame they drew. The receiver measures delivery in movie order, including
any time spent waiting for the next picture. No extra waits or GPU queries."""
from bisect import bisect_left
from functools import partial
from math import ceil
from time import monotonic

from ashen_core import Renderer
from .render import Drawing


class TimedRenderer(Renderer):
    geometry = 0.
    placements = 0

    def _place(self, *args, **kwargs):
        start = monotonic()
        try:
            return super()._place(*args, **kwargs)
        finally:
            self.geometry += monotonic()-start
            self.placements += 1


class TimedDrawing(Drawing):
    scene = 0.

    def __reduce__(self):
        # Use the same deferred setup and survey on helpers as ordinary Drawing.
        constructor, args, state = super().__reduce__()
        return partial(TimedDrawing, **constructor.keywords), args, state

    def pose_at(self, time):
        start = monotonic()
        try:
            return super().pose_at(time)
        finally:
            self.scene += monotonic()-start

    def start(self, t):
        # Several frames can be in flight. Freeze the counters before another
        # frame starts, rather than reading them when these pixels arrive.
        scene = self.scene
        geometry = self.renderer.geometry if self.renderer else 0.
        placed = self.renderer.placements if self.renderer else 0
        start = monotonic()
        collect = super().start(t)
        prepare = monotonic()-start
        costs = self.scene-scene, self.renderer.geometry-geometry, self.renderer.placements-placed, prepare

        def finish():
            begin = monotonic()
            answer = collect()
            return answer, (*costs, monotonic()-begin)
        return finish

    def take(self, item, answer):
        pixels, costs = answer
        self.delivered += 1
        for i, cost in enumerate(costs):
            self.costs[i] += cost
        if self.delivered == self.bounds[len(self.walls)]:
            self.walls.append(monotonic())
            self.totals.append(self.costs)
            self.costs = [0.0, 0.0, 0, 0.0, 0.0]
        return super().take(item, pixels)

    def begin(self):
        self.bounds = windows(self.plan["frames"], self.plan["fps"], self.cuts)
        self.delivered = 0
        self.costs = [0.0, 0.0, 0, 0.0, 0.0]
        self.totals = []
        self.walls = [monotonic()]

    def finish(self, machine):
        done = monotonic()
        fps = self.plan["fps"]
        bounds, walls = self.bounds, self.walls
        busy = coverage(machine.spans, walls)
        intervals = []
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            elapsed = walls[i+1]-walls[i]
            scene, geometry, count, prepare, collect = self.totals[i]
            intervals.append(dict(
                first_frame=a, frames=b-a, start_s=round(a/fps,6), end_s=round(b/fps,6),
                delivery_s=round(elapsed,6), delivery_ms_per_frame=round(1000*elapsed/(b-a),3),
                gpu_busy_s=round(busy[i],6) if machine.spans else None,
                scene_s=round(scene,6), geometry_s=round(geometry,6), placements=count,
                other_submit_s=round(max(0.,prepare-scene-geometry),6), collect_s=round(collect,6)))
        slowest = max(intervals, key=lambda row: row["delivery_ms_per_frame"])
        self.report["timings"] = dict(
            summary=dict(slowest=slowest, writer_wall_s=round(done-walls[0],6),
                         writer_tail_s=round(done-walls[-1],6)),
            intervals=intervals,
            measurement=[
                "Frames start at zero. Intervals exclude end_s and split at cuts.",
                "Delivery tracks ordered frame handoff, including startup in the first window and any writer backpressure.",
                "GPU busy time counts overlapping queues once in each delivery window. It can include work on future frames. Null means no GPU timestamps.",
                "Scene pose, geometry placement, other submission and pixel collection are summed worker wall seconds. Workers overlap each other and the GPU.",
                "Placements include both ends of a moving exposure. Geometry includes host preparation and any uploads inside placement.",
                "The writer streams while drawing. Its tail includes final delivery and shutdown. Sound is outside these timings."
            ])


def windows(count, fps, cuts):
    """Roughly one second per interval, merging on long films and respecting cuts."""
    step = max(fps, ceil(count/120))
    # Compare the same i/fps clock as the drawing job. Multiplying the
    # cut by fps can round an exact frame up to a fraction past its edge.
    edges = sorted({0, count, *(bisect_left(range(count), t, key=lambda i: i/fps) for t in cuts)})
    ends = [0]
    for a, b in zip(edges, edges[1:]):
        # Balance the windows to avoid a short tail skewing the comparison.
        n = max(1, round((b-a)/step))
        ends.extend(a+round((b-a)*j/n) for j in range(1, n+1))
    return ends


def coverage(spans, walls):
    """Intersect the union of GPU timestamps with consecutive wall windows."""
    busy = [0.]*(len(walls)-1)
    i, covered = 0, walls[0]
    for start, end in sorted(spans):
        start = max(start, covered)
        if end <= start: continue
        covered = end
        while start < end:
            if i == len(busy): return busy
            if start >= walls[i+1]:
                i += 1
                continue
            edge = min(end, walls[i+1])
            busy[i] += edge-start
            start = edge
    return busy
