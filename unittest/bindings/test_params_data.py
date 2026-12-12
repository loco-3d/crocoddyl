###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import copy
import unittest

import numpy as np
import pinocchio

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

SCALAR_CASES = ((crocoddyl, np.float64), (crocoddyl_float32, np.float32))


class ParamsDataTest(unittest.TestCase):
    def test_vector_assignment_copy_and_resize(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                data = module.ParamsDataAbstract(2, 3)
                self.assertEqual((data.np_action, data.np_dynamics), (2, 3))
                p = np.arange(1, 6, dtype=dtype)
                data.p = p
                data.active = False

                for clone in (copy.copy, copy.deepcopy):
                    copied = clone(data)
                    np.testing.assert_array_equal(copied.p, p)
                    self.assertEqual(copied.p.dtype, dtype)
                    self.assertFalse(copied.active)
                    copied.p = np.zeros(5, dtype=dtype)
                    np.testing.assert_array_equal(data.p, p)

                data.resize(4, 2)
                self.assertEqual((data.np_action, data.np_dynamics), (4, 2))
                self.assertEqual(data.p.shape, (6,))
                self.assertFalse(data.active)

    def test_action_and_dynamics_data_constructors(self):
        for module, _ in SCALAR_CASES:
            for data_type, layout in (
                (module.ActionModelParamsDataAbstract, (3, 0)),
                (module.DynamicsParamsDataAbstract, (0, 3)),
            ):
                with self.subTest(module=module.__name__, data=data_type.__name__):
                    self.assertEqual(data_type().np, 0)
                    data = data_type(3)
                    self.assertIsInstance(data, module.ParamsDataAbstract)
                    self.assertEqual((data.np_action, data.np_dynamics), layout)

    def test_copy_of_multibody_collector_shares_payloads(self):
        state = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
        actuation = crocoddyl.ActuationModelMultibody(state)
        actuation_data = actuation.createData()
        joint_data = crocoddyl.JointDataAbstract(state, actuation, actuation.nu)
        params = crocoddyl.ParamsDataAbstract(2, 3)
        pinocchio_data = state.pinocchio.createData()
        collector = crocoddyl.DataCollectorJointActMultibodyParams(
            pinocchio_data, actuation_data, joint_data, params
        )

        copied = copy.copy(collector)
        self.assertIs(copied.params, params)
        self.assertIs(copied.actuation, actuation_data)
        self.assertIs(copied.joint, joint_data)
        p = np.arange(5.0)
        copied.params.p = p
        np.testing.assert_array_equal(params.p, p)
        copied.pinocchio.M[0, 0] = 42.0
        self.assertEqual(pinocchio_data.M[0, 0], 42.0)


if __name__ == "__main__":
    unittest.main()
