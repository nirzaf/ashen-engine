"""Use the same Linux encoder without altering Warp's isolated Studio imports."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("warp_encode", Path(__file__).resolve().parents[1] / "linux/encode.py")
_encode = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_encode)

CODECS = _encode.CODECS
available_codecs = _encode.available_codecs
encoding_plan = _encode.encoding_plan
stream = _encode.stream
