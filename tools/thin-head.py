"""Regenerate the distant meshes and skin shader from the existing face shapes."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"mac"))
from studio import head
from studio.make_head import publish

with np.load(Path(head.__file__).with_suffix(".npz")) as archive:
    publish(dict(archive))
