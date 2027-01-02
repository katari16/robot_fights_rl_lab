"""CAD contact shells must enclose their source and preserve G1 dynamics."""

import unittest

import numpy as np

from fighter.cad import shell
from fighter.model import build_spec


class CadTests(unittest.TestCase):
    def test_corrected_shells_preserve_controller_coordinates_and_inertias(self):
        original = build_spec("boxing").compile()
        corrected = build_spec("boxing_agile").compile()
        self.assertEqual((corrected.nq, corrected.nv, corrected.nu), (72, 70, 58))
        for field in (
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_iquat",
            "jnt_axis",
            "jnt_range",
            "dof_armature",
        ):
            np.testing.assert_array_equal(
                getattr(original, field), getattr(corrected, field), err_msg=field
            )
        for player in range(2):
            old = corrected.geom(f"g1_{player}/torso_collision")
            new = corrected.geom(f"g1_{player}/torso_collision_cad")
            self.assertEqual(int(old.contype[0]), 0)
            self.assertEqual(int(new.contype[0]), 2 << player)
            self.assertEqual(int(new.condim[0]), 3)
        # Explicit torques: no second implicit position/damping controller.
        np.testing.assert_array_equal(corrected.actuator_gainprm[:, 0], 1)
        np.testing.assert_array_equal(corrected.actuator_biasprm, 0)

    def test_leg_contacts_use_mode15_shells_on_both_robots(self):
        model = build_spec("boxing_agile").compile()
        for side in ("left", "right"):
            for name, link in (
                ("hip_yaw_link", "hip_yaw_link"),
                ("shin", "knee_link"),
                ("foot", "ankle_roll_link"),
            ):
                _, _, audit = shell(f"{side}_{link}.STL")
                self.assertLessEqual(audit["max_cad_halfspace_violation_m"], 0)
                self.assertLessEqual(audit["max_sampled_support_excess_m"], 0.005)
                for player in range(2):
                    prefix = f"g1_{player}/{side}_"
                    geom = model.geom(prefix + name + "_collision_cad")
                    self.assertEqual(int(geom.bodyid[0]), model.body(prefix + link).id)
                    self.assertEqual(int(geom.contype[0]), 2 << player)
                    self.assertTrue(int(geom.conaffinity[0]) & (4 >> player))
                    self.assertEqual(
                        int(model.geom(prefix + "shin_collision").contype[0]), 0
                    )

    def test_torso_and_pelvis_shells_enclose_the_cad(self):
        for filename in ("pelvis_ver0529.STL", "torso_link_rev_1_0.STL"):
            vertices, _, audit = shell(filename)
            self.assertLessEqual(len(vertices), 508)
            self.assertLessEqual(audit["max_cad_halfspace_violation_m"], 0)
            self.assertLessEqual(audit["max_sampled_support_excess_m"], 0.005)


if __name__ == "__main__":
    unittest.main()
