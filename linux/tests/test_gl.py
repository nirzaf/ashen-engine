"""The OpenGL context settings in linux/gl.py."""
import os
import unittest
from unittest.mock import patch

import gl


class Choice(unittest.TestCase):
    def test_x11(self):
        with patch.dict(os.environ, ASHEN_GL_BACKEND="x11"), patch.object(gl, "_original") as original:
            gl.create_standalone_context(require=410)
        original.assert_called_once_with(require=410)


if __name__ == "__main__":
    unittest.main()
