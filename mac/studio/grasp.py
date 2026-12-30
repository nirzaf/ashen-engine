"""Prop-led hand constraints. All targets are sampled at the current shutter time."""
from dataclasses import dataclass

import numpy as np

from .locomotion import ease


@dataclass
class Hold:
    prop: str
    phase: str
    world: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    point: np.ndarray
    reach: float
    curl: float


def targets(entries, time, transform, position, rotation, scale):
    """Convert current prop anchors into person-local metres before the gait transform."""
    result = {}
    for spec in entries:
        progress = 1+min(time-spec["start"],spec["end"]-time)/spec.get("blend",.55)
        if progress<=0:
            continue
        offset,matrix = transform(spec["prop"])
        axes = matrix/np.linalg.norm(matrix,axis=0)
        basis = rotation.T @ axes
        for label in ("left","right"):
            if label in spec:
                world = offset+matrix@spec[label]
                center = (rotation.T @ (world-position))/scale
                phase = "reach" if time<spec["start"] else "release" if time>spec["end"] else "hold"
                result[label] = Hold(spec["prop"],phase,world,center,basis,np.asarray(spec[label],float),
                                     ease(progress/.74),ease((progress-.74)/.26))
    return result


def summarize(report, name, grasps, time):
    """Keep one record per hand and prop, excluding the opening and closing arcs."""
    for side,grasp in grasps.items():
        if grasp["phase"]!="hold":
            continue
        key = f"{name}.{side}.{grasp['prop']}"
        summary = report.setdefault("grasp_summary",{}).setdefault(
            key,dict(samples=0,missed=0,max_error_m=0.,worst_at=round(time,6)))
        if pads:=grasp.get("pads_mm"):
            summary["gap_mm"] = max(summary.get("gap_mm",0),max(pads))
            summary["depth_mm"] = max(summary.get("depth_mm",0),-min(pads))
        summary["samples"] += 1
        summary["missed"] += int(not grasp["held"])
        if grasp["error_m"]>summary["max_error_m"]:
            summary.update(max_error_m=grasp["error_m"],worst_at=round(time,6))
