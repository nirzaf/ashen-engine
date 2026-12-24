"""Optional soundtrack for trusted Python shots. The picture is copied as it is."""
import numpy as np

import media

RATE = 48000


def scored(score, seconds):
    """What a shot's score(t) plays, checked, in float32 stereo blocks of up to one second."""
    total = round(seconds*RATE)
    for start in range(0, total, RATE):
        time = np.arange(start, min(start+RATE, total))/RATE
        signal = np.asarray(score(time))
        if signal.shape == time.shape:
            signal = np.column_stack([signal, signal])
        if signal.shape != (len(time), 2) or not np.isfinite(signal).all():
            raise ValueError("score(t) should return one mono or stereo sample per time")
        yield np.clip(signal, -1, 1).astype(np.float32)


def soundtrack(score, source, dest, duration):
    media.join([source], dest, sound=scored(score, duration))
