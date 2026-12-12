###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import unittest

import numpy as np

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

SCALAR_CASES = ((crocoddyl, np.float64), (crocoddyl_float32, np.float32))


class ParamsTest(unittest.TestCase):
    def test_base_constructor_and_bounds(self):
        state = crocoddyl.StateVector(4)
        self.assertEqual(crocoddyl.ParamsAbstract(state).np, 0)
        model = crocoddyl.ParamsAbstract(state, 3)
        lower = np.array([-3.0, -2.0, -1.0])
        model.lb = lower
        np.testing.assert_array_equal(model.lb, lower)
        with self.assertRaises(crocoddyl.Exception):
            model.lb = np.zeros(4)
        self.assertTrue(model.checkData(model.createData()))

    def test_base_override_and_fallback(self):
        class Probe(crocoddyl.ParamsAbstract):
            def createData(self):
                data = super().createData()
                data.active = False
                return data

            def update(self, data, p):
                data.p = p

        model = Probe(crocoddyl.StateVector(4), 3)
        data = model.createData()
        self.assertFalse(data.active)
        p = np.array([0.1, 0.2, 0.3])
        model.update(data, p)

        crocoddyl.ParamsAbstract.update(model, data, np.zeros(3))
        np.testing.assert_array_equal(data.p, p)
        self.assertTrue(crocoddyl.ParamsAbstract.createData(model).active)

    def test_action_parameter_sensitivity_override(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):

                class Probe(module.ActionModelParamsAbstract):
                    def createData(
                        self, data_type=module.ActionModelParamsDataAbstract
                    ):
                        data = data_type(self.np)
                        data.active = False
                        return data

                    def computeParamSensitivity(
                        self, data, params, x, u, scalar_dtype=dtype
                    ):
                        return np.full((self.state.ndx, self.np), 4, dtype=scalar_dtype)

                state = module.StateVector(4)
                model = Probe(state, 3)
                params = model.createData()
                self.assertIsInstance(params, module.ActionModelParamsDataAbstract)
                self.assertFalse(params.active)
                self.assertTrue(
                    module.ActionModelParamsAbstract.createData(model).active
                )

                action_data = module.ActionModelLQR(4, 2).createData()
                x, u = np.zeros(4, dtype=dtype), np.zeros(2, dtype=dtype)
                dx_dp = module.ActionModelParamsAbstract.computeParamSensitivity(
                    model, action_data, params, x, u
                )
                self.assertEqual(dx_dp.dtype, dtype)
                np.testing.assert_array_equal(dx_dp, np.full((4, 3), 4, dtype=dtype))
                bare = module.ActionModelParamsAbstract(state, 3)
                with self.assertRaises(RuntimeError):
                    bare.computeParamSensitivity(action_data, bare.createData(), x, u)

    def test_dynamics_parameter_regressor_override(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):

                class Probe(module.DynamicsParamsAbstract):
                    def createData(self, data_type=module.DynamicsParamsDataAbstract):
                        data = data_type(self.np)
                        data.active = False
                        return data

                    def computeJointTorqueRegressor(
                        self, data, params, x, u, scalar_dtype=dtype
                    ):
                        data.dP_dp = np.full((1, self.np), 5, dtype=scalar_dtype)
                        return np.full((self.state.nv, self.np), 2, dtype=scalar_dtype)

                state = module.StateVector(4)
                model = Probe(state, 3)
                params = model.createData()
                self.assertIsInstance(params, module.DynamicsParamsDataAbstract)
                self.assertFalse(params.active)
                self.assertTrue(module.DynamicsParamsAbstract.createData(model).active)

                dynamics = module.DynamicsModelAbstract(
                    state, crocoddyl.DynamicsType.ContinuousControl, 3, 2
                )
                data = dynamics.createData()
                x, u = np.zeros(4, dtype=dtype), np.zeros(2, dtype=dtype)
                dtau_dp = module.DynamicsParamsAbstract.computeJointTorqueRegressor(
                    model, data, params, x, u
                )
                self.assertEqual(dtau_dp.dtype, dtype)
                np.testing.assert_array_equal(
                    dtau_dp, np.full((state.nv, 3), 2, dtype=dtype)
                )
                np.testing.assert_array_equal(data.dP_dp, 5)
                bare = module.DynamicsParamsAbstract(state, 3)
                with self.assertRaises(RuntimeError):
                    bare.computeJointTorqueRegressor(data, bare.createData(), x, u)


if __name__ == "__main__":
    unittest.main()
