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

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

SCALAR_CASES = ((crocoddyl, np.float64), (crocoddyl_float32, np.float32))


def make_action_params(module, dtype, state, np_, scale):
    class ActionParams(module.ActionModelParamsAbstract):
        def __init__(self):
            super().__init__(state, np_)
            self.scale = dtype(scale)
            self.update_calls = 0

        def update(self, data, p):
            self.update_calls += 1
            data.p = np.asarray(p, dtype=dtype)

        def computeParamSensitivity(self, data, params, x, u):
            del data, params, x, u
            columns = self.scale + np.arange(self.np, dtype=dtype)
            return np.tile(columns, (self.state.ndx, 1))

    return ActionParams()


def make_dynamics_params(module, dtype, state, np_, scale):
    class DynamicsParams(module.DynamicsParamsAbstract):
        def __init__(self):
            super().__init__(state, np_)
            self.scale = dtype(scale)
            self.update_calls = 0

        def update(self, data, p):
            self.update_calls += 1
            data.p = np.asarray(p, dtype=dtype)

        def computeJointTorqueRegressor(self, data, params, x, u):
            del data, params, x, u
            columns = self.scale + np.arange(self.np, dtype=dtype)
            return np.tile(columns, (self.state.nv, 1))

    return DynamicsParams()


class ParameterManagerTest(unittest.TestCase):
    def test_parameter_maps_and_python_dispatch(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                state = module.StateVector(4)
                manager = module.ParameterManager(state)
                alpha = make_action_params(module, dtype, state, 2, 10)
                zeta = make_action_params(module, dtype, state, 1, 30)
                beta = make_dynamics_params(module, dtype, state, 2, 40)
                idle = make_dynamics_params(module, dtype, state, 1, 70)
                manager.addParam("zeta", zeta)
                manager.addParam("beta", beta)
                manager.addParam("alpha", alpha)
                manager.addParam("idle", idle, False)
                self.assertEqual(
                    list(manager.action_params.todict()), ["alpha", "zeta"]
                )
                self.assertEqual(
                    list(manager.dynamics_params.todict()), ["beta", "idle"]
                )
                self.assertEqual(set(manager.active_set), {"alpha", "zeta", "beta"})
                self.assertEqual(set(manager.inactive_set), {"idle"})

                item = manager.action_params["alpha"]
                self.assertIs(item.param, alpha)
                with self.assertRaises(AttributeError):
                    item.active = False

                data = module.ParameterDataManager(manager)
                self.assertIsInstance(data, module.DataCollectorParams)
                p = np.arange(1, 6, dtype=dtype)
                manager.update(data, p)
                np.testing.assert_array_equal(data.params.p, p)
                np.testing.assert_array_equal(data.action_params["alpha"].p, p[:2])
                np.testing.assert_array_equal(data.dynamics_params["beta"].p, p[3:])
                self.assertEqual(
                    (alpha.update_calls, beta.update_calls, idle.update_calls),
                    (1, 1, 0),
                )

                x, u = np.zeros(4, dtype=dtype), np.zeros(2, dtype=dtype)
                action_data = module.ActionModelLQR(4, 2).createData()
                dynamics = module.DynamicsModelAbstract(
                    state, crocoddyl.DynamicsType.ContinuousControl, 0, 2
                )
                dx_dp = manager.calcDiff_action(data, action_data, x, u)
                dtau_dp = manager.calcDiff_dynamics(data, dynamics.createData(), x, u)
                self.assertEqual(dx_dp.dtype, dtype)
                self.assertEqual(dtau_dp.dtype, dtype)
                np.testing.assert_array_equal(
                    dx_dp, np.tile([10, 11, 30], (state.ndx, 1))
                )
                np.testing.assert_array_equal(dtau_dp, np.tile([40, 41], (state.nv, 1)))

    def test_manager_and_data_copy_ownership(self):
        state = crocoddyl.StateVector(4)
        manager = crocoddyl.ParameterManager(state)
        model = make_action_params(crocoddyl, np.float64, state, 1, 10)
        manager.addParam("action", model)
        data = manager.createData()
        copied_manager = copy.deepcopy(manager)
        copied_item = copied_manager.action_params["action"]
        self.assertIs(copied_item.param, model)
        copied_manager.changeParamStatus("action", False)
        self.assertFalse(copied_item.active)
        self.assertTrue(manager.action_params["action"].active)

        copied_data = copy.deepcopy(data)
        copied_data.params.p = np.array([7.0])
        copied_data.action_params["action"].p = np.array([8.0])
        np.testing.assert_array_equal(data.params.p, [7.0])
        np.testing.assert_array_equal(data.action_params["action"].p, [8.0])

    def test_resize_after_status_change(self):
        state = crocoddyl.StateVector(4)
        manager = crocoddyl.ParameterManager(state)
        manager.addParam(
            "action", make_action_params(crocoddyl, np.float64, state, 1, 10)
        )
        data = manager.createData()

        manager.changeParamStatus("action", False)
        with self.assertRaises(crocoddyl.Exception):
            manager.update(data, np.empty(0))
        data.resize(manager)
        manager.update(data, np.empty(0))
        self.assertEqual(data.params.np, 0)

    def test_manager_arguments_in_model_bindings(self):
        for module, _ in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                state = module.StateVector(4)
                manager = module.ParameterManager(state)
                action = module.ActionModelAbstract(state, 2)
                data = action.createData()
                action.set_params(data, manager)
                action.set_params(data, None)
                action.updateWarmstart(data)

                dynamics = module.DynamicsModelAbstract(
                    state, crocoddyl.DynamicsType.ContinuousControl, 0, 2
                )
                data = dynamics.createData()
                for params in (manager, None):
                    with self.assertRaises(crocoddyl.Exception):
                        dynamics.set_params(data, params)

    def test_manager_cast_type(self):
        manager = crocoddyl.ParameterManager(crocoddyl.StateVector(4))
        self.assertIsInstance(
            manager.cast(crocoddyl.DType.Float32), crocoddyl_float32.ParameterManager
        )


if __name__ == "__main__":
    unittest.main()
