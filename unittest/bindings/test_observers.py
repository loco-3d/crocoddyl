###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import copy
import gc
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from test_utils import assert_constraint_dimensions, sample_manipulator_cases

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


class ObserverBindingsTest(unittest.TestCase):
    def setUp(self):
        self.cases = sample_manipulator_cases()
        self.body_name = self.cases[0][2].pinocchio.names[1]

    @staticmethod
    def make_continuous(module, dtype, state, np_=0):
        actuation = module.ActuationModelMultibody(state)
        implicit = module.ImplicitConstraintModelMultiple(state, actuation.nu)
        dynamics = module.DynamicsModelConstrainedForward(
            state, actuation, implicit, np_
        )
        nu = state.ndx + dynamics.nu
        costs = module.CostModelSum(state, nu, np_)
        state_residual = module.ResidualModelState(state, nu)
        costs.addCost("state", module.CostModelResidual(state, state_residual), 0.4)
        constraints = module.ConstraintModelManager(state, nu, np_)
        control = module.ResidualModelControl(state, nu)
        constraints.addConstraint(
            "running",
            module.ConstraintModelResidual(
                state,
                control,
                np.full(nu, -0.5, dtype=dtype),
                np.full(nu, 0.8, dtype=dtype),
                False,
            ),
        )
        constraints.addConstraint(
            "terminal", module.ConstraintModelResidual(state, state_residual, True)
        )
        return dynamics, costs, constraints

    @staticmethod
    def make_inertial_manager(module, state, body_name):
        manager = module.ParameterManager(state)
        inertial = module.MultibodyInertialParams(
            state,
            module.LogCholeskyParametrization(),
            [body_name],
        )
        manager.addParam("inertia", inertial)
        return manager

    def test_abstract_wrapper_dispatch_and_fallback(self):
        for module, dtype, state, _ in self.cases:
            with self.subTest(module=module.__name__):

                class Observer(module.ObserverModelAbstract):
                    def __init__(self, bound_state=state, bound_dtype=dtype):
                        super().__init__(bound_state, 2, 3, 0, 0, 0, 0, 0, 0)
                        self.calls = []
                        self.dtype = bound_dtype

                    def calc(self, data, x, u=None):
                        self.calls.append(("calc", u is None))
                        data.xnext = x

                    def calcDiff(self, data, x, u=None):
                        self.calls.append(("calcDiff", u is None))

                    def update_p(self, data, p):
                        self.calls.append(("update_p", p.size))

                    def set_params(self, data, params):
                        self.calls.append(("set_params", params.np))
                        super().set_params(data, params)

                    def updateWarmstart(self, data):
                        self.calls.append(("updateWarmstart",))

                    def update_tau(self, tau):
                        self.calls.append(("update_tau", tau.copy()))
                        super().update_tau(tau)

                    def quasiStatic(self, data, x, maxiter=100, tol=1e-9):
                        self.calls.append(("quasiStatic", maxiter, tol))
                        return np.full(self.nu, 0.25, dtype=self.dtype)

                    def createData(self):
                        self.calls.append(("createData",))
                        return super().createData()

                model = Observer()
                data = model.createData()
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.linspace(-0.2, 0.3, model.nu, dtype=dtype)
                tau = np.array([0.2, -0.4], dtype=dtype)
                problem = module.ObservationProblem(x, [tau], [model], model)
                problem.calc([x, x], [u])
                problem.calcDiff([x, x], [u])
                model.update_p(data, np.empty(0, dtype=dtype))
                manager = module.ParameterManager(state)
                model.set_params(data, manager)
                model.updateWarmstart(data)
                quasi = model.quasiStatic(data, x, 17, 1e-7)
                np.testing.assert_array_equal(
                    quasi, np.full(model.nu, 0.25, dtype=dtype)
                )
                np.testing.assert_array_equal(model.tau_meas, tau)
                self.assertIn(("calc", False), model.calls)
                self.assertIn(("calc", True), model.calls)
                self.assertIn(("calcDiff", False), model.calls)
                self.assertIn(("calcDiff", True), model.calls)
                self.assertIn(("set_params", 0), model.calls)
                self.assertIn(("updateWarmstart",), model.calls)
                self.assertIn(("quasiStatic", 17, 1e-7), model.calls)
                self.assertIsInstance(data, module.ObserverDataAbstract)

                class FallbackObserver(module.ObserverModelAbstract):
                    def __init__(self, bound_state=state):
                        super().__init__(bound_state, 0, 0)

                    def calc(self, data, x, u=None):
                        data.xnext = x

                    def calcDiff(self, data, x, u=None):
                        pass

                    def update_p(self, data, p):
                        pass

                fallback = FallbackObserver()
                fallback_data = fallback.createData()
                fallback.set_params(fallback_data, manager)
                fallback.updateWarmstart(fallback_data)
                self.assertEqual(fallback.quasiStatic(fallback_data, x).size, 0)
                with self.assertRaises(crocoddyl.Exception):
                    module.ObserverDataAbstract(None)

    def make_parameterized_euler(self, module, dtype, state):
        manager = self.make_inertial_manager(module, state, self.body_name)
        dynamics, costs, constraints = self.make_continuous(
            module, dtype, state, manager.np
        )
        return module.IntegratedObserverModelEuler(
            dynamics, costs, constraints, 0.02
        ), manager

    def test_euler_parameter_data_and_constraint_bindings(self):
        for module, dtype, state, cast_dtype in self.cases:
            with self.subTest(module=module.__name__):
                model, manager = self.make_parameterized_euler(module, dtype, state)
                data = model.createData(manager.createData())
                model.set_params(data, manager)
                p = np.linspace(0.1, 0.2, manager.np, dtype=dtype)
                tau = np.linspace(-0.2, 0.25, model.ntau, dtype=dtype)
                model.update_p(data, p)
                model.update_tau(tau)
                x = np.asarray(state.zero(), dtype=dtype)
                w = np.zeros(model.nu, dtype=dtype)
                model.calc(data, x, w)
                model.calcDiff(data, x, w)

                self.assertIs(model.params, manager)
                self.assertIsInstance(data, module.IntegratedObserverDataEuler)
                np.testing.assert_array_equal(data.dynamics.multibody.params.p, p)
                np.testing.assert_array_equal(model.tau_meas, tau)
                self.assertEqual(data.Fp.shape, (state.ndx, manager.np))
                self.assertEqual(data.Ep.shape, (manager.np,))
                self.assertEqual(model.cast(cast_dtype).np, manager.np)
                with self.assertRaises(TypeError):
                    copy.copy(data)
                self.assertIsNot(copy.copy(model), model)

                constraints = model.constraints
                np.testing.assert_array_equal(
                    model.g_lb, np.full(model.nu, -0.5, dtype=dtype)
                )
                constraints.changeConstraintStatus("running", False)
                model.calc(data, x, w)
                self.assertEqual(data.g.size, 0)
                model.calc(data, x)
                model.calcDiff(data, x)
                self.assertEqual(data.h.shape, (constraints.nh_T,))

    def test_numdiff_parameter_data_and_cast(self):
        for module, dtype, state, cast_dtype in self.cases:
            with self.subTest(module=module.__name__):
                euler, manager = self.make_parameterized_euler(module, dtype, state)
                numerical = module.ObserverModelNumDiff(euler, manager)
                p = np.linspace(0.1, 0.2, manager.np, dtype=dtype)
                tau = np.linspace(-0.2, 0.25, euler.ntau, dtype=dtype)
                numerical.update_tau(tau)
                data = numerical.createData(manager.createData())
                numerical.update_p(data, p)
                x = np.asarray(state.zero(), dtype=dtype)
                w = np.linspace(-0.1, 0.15, numerical.nu, dtype=dtype)
                numerical.calc(data, x, w)
                numerical.calcDiff(data, x, w)
                self.assertIsInstance(data, module.ObserverDataNumDiff)
                self.assertIsNotNone(data.params_data)
                self.assertEqual(len(data.data_p), manager.np)

                second = numerical.createData(manager.createData())
                numerical.update_p(second, p)
                numerical.calc(second, x, -w)
                second_xnext = second.xnext.copy()
                numerical.calc(data, x, w)
                np.testing.assert_array_equal(second.xnext, second_xnext)
                numerical.calc(data, x)
                numerical.calcDiff(data, x)
                self.assertEqual(data.Hp.shape, (numerical.nh_T, manager.np))
                with self.assertRaises(TypeError):
                    copy.copy(data)
                self.assertIsNot(copy.copy(numerical), numerical)

                casted = numerical.cast(cast_dtype)
                target = (
                    crocoddyl_float32
                    if cast_dtype == crocoddyl.DType.Float32
                    else crocoddyl
                )
                self.assertEqual(casted.np, manager.np)
                self.assertIsInstance(casted.createData(), target.ObserverDataNumDiff)
                np.testing.assert_allclose(casted.tau_meas, tau)

                with self.assertRaises(crocoddyl.Exception):
                    module.ObserverModelNumDiff(euler, None, False)
                with self.assertRaises(crocoddyl.Exception):
                    module.ObserverModelNumDiff(None)
                with self.assertRaises(crocoddyl.Exception):
                    module.ObserverDataNumDiff(None)

    def test_rk_stage_bindings(self):
        for module, dtype, state, cast_dtype in self.cases:
            with self.subTest(module=module.__name__):
                dynamics, costs, constraints = self.make_continuous(
                    module, dtype, state
                )
                rk4 = module.IntegratedObserverModelRK(
                    dynamics, costs, constraints, 0.02, crocoddyl.RKType.four
                )
                rk2 = module.IntegratedObserverModelRK(
                    dynamics, costs, constraints, 0.02, crocoddyl.RKType.two
                )
                data = rk4.createData()
                x = np.asarray(state.zero(), dtype=dtype)
                w = np.zeros(rk4.nu, dtype=dtype)
                rk4.calc(data, x, w)
                rk4.calcDiff(data, x, w)
                self.assertEqual((rk4.rktype, rk4.ni), (crocoddyl.RKType.four, 4))
                self.assertEqual(rk4.cast(cast_dtype).rktype, rk4.rktype)
                self.assertIsInstance(data.dynamics, module.DynamicsDataAbstract)
                self.assertIsInstance(data.costs, module.CostDataSum)
                self.assertEqual(len(data.dynamics_stage), 4)
                self.assertEqual(len(data.costs_stage), 4)
                rk4.calc(data, x)
                rk4.calcDiff(data, x)
                with self.assertRaises(TypeError):
                    copy.copy(data)
                self.assertIsNot(copy.copy(rk4), rk4)
                with self.assertRaises(crocoddyl.Exception):
                    rk4.calc(rk2.createData(), x, w)

    def test_discretized_observer_parameter_bindings(self):
        for module, dtype, state, cast_dtype in self.cases:
            with self.subTest(module=module.__name__):
                manager = self.make_inertial_manager(module, state, self.body_name)
                implicit = module.ImplicitConstraintModelMultiple(state, 0)
                dynamics = module.DynamicsModelImpulseForward(
                    state, implicit, manager.np
                )
                costs = module.CostModelSum(state, state.ndx, manager.np)
                constraints = module.ConstraintModelManager(
                    state, state.ndx, manager.np
                )
                parameter_residual = module.ResidualModelParameters(
                    state, np.zeros(manager.np, dtype=dtype), state.ndx
                )
                costs.addCost(
                    "parameters",
                    module.CostModelResidual(state, parameter_residual),
                    0.3,
                )
                constraints.addConstraint(
                    "parameters",
                    module.ConstraintModelResidual(state, parameter_residual, False),
                )
                state_residual = module.ResidualModelState(state, state.ndx)
                constraints.addConstraint(
                    "running",
                    module.ConstraintModelResidual(
                        state,
                        state_residual,
                        np.full(state.ndx, -0.7, dtype=dtype),
                        np.ones(state.ndx, dtype=dtype),
                        False,
                    ),
                )
                model = module.DiscretizedObserverModel(dynamics, costs, 0, constraints)
                data = model.createData(manager.createData())
                model.set_params(data, manager)
                p = np.linspace(0.1, 0.2, manager.np, dtype=dtype)
                model.update_p(data, p)
                x = np.asarray(state.zero(), dtype=dtype)
                w = np.zeros(model.nu, dtype=dtype)
                model.calc(data, x, w)
                model.calcDiff(data, x, w)
                self.assertIsInstance(data, module.DiscretizedObserverData)
                self.assertIs(model.params, manager)
                np.testing.assert_allclose(data.Lp, dtype(0.3) * p)
                np.testing.assert_array_equal(data.Hp, np.eye(manager.np, dtype=dtype))

                numerical = module.ObserverModelNumDiff(model, manager)
                assert_constraint_dimensions(numerical, model)
                np.testing.assert_array_equal(numerical.g_lb, model.g_lb)
                np.testing.assert_array_equal(numerical.g_ub, model.g_ub)
                casted = model.cast(cast_dtype)
                target = (
                    crocoddyl_float32
                    if cast_dtype == crocoddyl.DType.Float32
                    else crocoddyl
                )
                self.assertIsInstance(casted, target.DiscretizedObserverModel)
                self.assertIsNotNone(casted.params)
                with self.assertRaises(TypeError):
                    copy.copy(data)
                self.assertIsInstance(copy.copy(model), module.DiscretizedObserverModel)
                with self.assertRaises(crocoddyl.Exception):
                    module.DiscretizedObserverModel(None, costs, 0)
                with self.assertRaises(crocoddyl.Exception):
                    module.DiscretizedObserverData(None)
                with self.assertRaises(crocoddyl.Exception):
                    model.calc(data, x, np.zeros(state.ndx + 1, dtype=dtype))
                with self.assertRaises(crocoddyl.Exception):
                    module.DiscretizedObserverModel(dynamics, costs, 1, constraints)

    def test_generic_discrete_dynamics_dispatch(self):
        for module, dtype, _, _ in self.cases:
            with self.subTest(module=module.__name__):
                state = module.StateVector(4)

                class DiscreteDynamics(module.DynamicsModelAbstract):
                    def __init__(self, bound_state=state, bound_dtype=dtype):
                        super().__init__(
                            bound_state, crocoddyl.DynamicsType.DiscreteTime, 0, 2
                        )
                        self.calc_terminal = []
                        self.diff_terminal = []
                        self.ndx = bound_state.ndx
                        self.dtype = bound_dtype

                    def calc(self, data, x, u=None):
                        self.calc_terminal.append(u is None)
                        data.vdot = x

                    def calcDiff_xu(self, data, x, u=None):
                        self.diff_terminal.append(u is None)
                        data.Fx = np.eye(self.ndx, dtype=self.dtype)
                        data.Fu = np.zeros((self.ndx, 2), dtype=self.dtype)

                dynamics = DiscreteDynamics()
                costs = module.CostModelSum(state, state.ndx)
                model = module.DiscretizedObserverModel(dynamics, costs, 2)
                data = model.createData()
                x = np.linspace(-0.2, 0.3, state.nx, dtype=dtype)
                w = np.linspace(-0.1, 0.1, state.ndx, dtype=dtype)
                model.calc(data, x, w)
                model.calcDiff(data, x, w)
                model.calc(data, x)
                model.calcDiff(data, x)
                self.assertEqual(dynamics.calc_terminal, [False, True])
                self.assertEqual(dynamics.diff_terminal, [False, True])
                self.assertTrue(
                    np.all(
                        model.quasiStatic(data, np.zeros(state.nx, dtype=dtype))
                        == dtype(0)
                    )
                )

    def test_nested_data_python_lifetime(self):
        for module, _, _, _ in self.cases:
            module_name = module.__name__
            with self.subTest(module=module_name):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--check-nested-data-lifetime",
                        module_name,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


def check_nested_data_lifetime(module_name):
    module, dtype, state, _ = next(
        case for case in sample_manipulator_cases() if case[0].__name__ == module_name
    )
    dynamics, costs, constraints = ObserverBindingsTest.make_continuous(
        module, dtype, state
    )
    x = np.asarray(state.zero(), dtype=dtype)
    u = np.zeros(costs.nu, dtype=dtype)

    euler = module.IntegratedObserverModelEuler(dynamics, costs, constraints, 0.01)
    euler_data = euler.createData()
    euler.calc(euler_data, x, u)
    retained_costs = euler_data.costs
    retained_constraints = euler_data.constraints
    del euler_data
    gc.collect()
    costs.calc(retained_costs, x, u)
    constraints.calc(retained_constraints, x, u)

    rk = module.IntegratedObserverModelRK(
        dynamics,
        costs,
        constraints,
        0.01,
        crocoddyl.RKType.two,
    )
    rk_data = rk.createData()
    rk.calc(rk_data, x, u)
    retained_stage_cost = rk_data.costs_stage[0]
    del rk_data
    gc.collect()
    costs.calc(retained_stage_cost, x, u)
    assert np.isfinite(retained_stage_cost.cost)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check-nested-data-lifetime"]:
        check_nested_data_lifetime(sys.argv[2])
    else:
        unittest.main()
