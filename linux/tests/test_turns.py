"""Turns shared out over a limb once must give the same bones to the last bit."""
import unittest
from unittest import mock

import numpy as np


def skeleton():
    """A trunk that carries an arm."""
    from studio.bones import Limb, Skeleton
    joints = np.array([[0, 0, 0], [0, 0, 1.], [.1, 0, 1.7], [.1, .1, 2]])
    limbs = [Limb("trunk", {}, joints, [.2, .2, .2, .1]), Limb("arm", {"on": "trunk"}, joints[1:]+[.4, 0, 0], [.1, .08, .05])]
    return Skeleton().string(limbs, 2.)


class Turns(unittest.TestCase):
    def test_a_turn_spread_over_a_limb_is_worked_out_once(self):
        """The same turn gives the same shares, to the last bit. Another turn or another limb never gets them."""
        from scipy.spatial.transform import Rotation
        from studio import bones
        body = skeleton()
        bend, more = (Rotation.from_euler("xyz", a, degrees=True).as_matrix() for a in ([11, -7, 3], [11, -7, 3.000001]))

        def plain(pose):
            return [Rotation.from_rotvec(Rotation.from_matrix(pose[k]).as_rotvec()/n).as_matrix() for k, n in (("trunk.*", 3), ("arm.*", 2))]

        with mock.patch.object(bones, "Rotation", wraps=Rotation) as used:
            first = body.turns({"trunk.*": bend, "arm.*": bend})
            once = used.from_matrix.call_count
            again = body.turns({"trunk.*": bend.copy(), "arm.*": bend.tolist()})
            self.assertEqual(used.from_matrix.call_count, once)
            other = body.turns({"trunk.*": more, "arm.*": bend})
            self.assertEqual(used.from_matrix.call_count, once+1)
        for a, b in zip(first, again):
            self.assertEqual(a.tobytes(), b.tobytes())
        self.assertNotEqual(other[0].tobytes(), first[0].tobytes())
        for pose, got in (({"trunk.*": bend, "arm.*": bend}, first), ({"trunk.*": more, "arm.*": bend}, other)):
            trunk, arm = plain(pose)
            self.assertEqual(got[0][0].tobytes(), (np.eye(3) @ trunk).tobytes())
            self.assertEqual(got[0][body.start[1]].tobytes(), (got[0][body.held(1)] @ arm).tobytes())


if __name__ == "__main__":
    unittest.main()
