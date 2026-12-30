"""The few filters sound needs. scipy.signal has them too, but loads all of statistics and optimization with them, which takes
longer than a short piece of music. Its compiled loop lies in a file of its own and is loaded alone."""
from functools import cache
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from threading import Lock

import numpy as np
import scipy


loading = Lock()


def loop():
    with loading: return loaded()                         # half loaded it answers without its loop, and several threads want it at once


@cache
def loaded():
    file = next(p for s in EXTENSION_SUFFIXES if (p := Path(scipy.__file__).parent/"signal"/f"_sosfilt{s}").is_file())
    loader = ExtensionFileLoader("scipy.signal._sosfilt", str(file))
    module = module_from_spec(spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module._sosfilt


def run(sections, x):
    """Second-order sections, one after another, along the first axis."""
    y = np.array(x.T.reshape(-1, len(x)), float, order="C")
    loop()(sections, y, np.zeros((len(y), len(sections), 2)))
    return y.reshape(x.T.shape).T


@cache
def passes(lo, hi, rate):
    """A Butterworth filter that lets lo to hi hertz through, 12 dB an octave on both sides."""
    a, b = 4*np.tan(np.pi*(2*np.array([lo, hi])/rate)/2)
    p = -np.exp(1j*np.pi*np.array([-1, 1])/4)*((b-a)/2)
    root = np.sqrt(p**2-np.sqrt(a*b)**2)
    p = np.concatenate((p+root, p-root))
    gain = (b-a)**2*np.real(16/np.prod(4-p))
    p = (4+p)/(4-p)
    p, q = sorted(p[p.imag > 0], key=abs)                  # each stands for itself and its mirror. The sharper one comes last
    return np.array([[gain, 2*gain, gain, 1, -2*p.real, abs(p)**2], [1, -2, 1, 1, -2*q.real, abs(q)**2]])


def band(x, lo, hi, rate):
    return run(passes(lo, hi, rate), x)


def fell(x, share):
    """What rings on after each value, of which `share` is left a sample later."""
    return run(np.array([[1., 0, 0, 1, -share, 0]]), x)


def folded(x, y):
    """The convolution of two long signals."""
    from scipy.fft import irfftn, next_fast_len, rfftn
    n = len(x)+len(y)-1
    size = [next_fast_len(n, True)]
    return irfftn(rfftn(x, size)*rfftn(y, size), size)[:n]
