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
from test_utils import (
    PINOCCHIO_FLOAT32_AVAILABLE,
    assert_constraint_dimensions,
    sample_manipulator_cases,
)

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


class ActionIntegrationBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = sample_manipulator_cases()

    @staticmethod
    def make_continuous(module, dtype, state):
        actuation = module.ActuationModelMultibody(state)
        implicit = module.ImplicitConstraintModelMultiple(state, actuation.nu)
        dynamics = module.DynamicsModelConstrainedForward(state, actuation, implicit)
        costs = module.CostModelSum(state, actuation.nu)
        control = module.ResidualModelControl(state, actuation.nu)
        costs.addCost("control", module.CostModelResidual(state, control), 0.7)
        constraints = module.ConstraintModelManager(state, actuation.nu)
        constraints.addConstraint(
            "running",
            module.ConstraintModelResidual(
                state,
                control,
                np.full(control.nr, -0.4, dtype=dtype),
                np.full(control.nr, 0.6, dtype=dtype),
                False,
            ),
        )
        terminal = module.ResidualModelState(state, actuation.nu)
        constraints.addConstraint(
            "terminal", module.ConstraintModelResidual(state, terminal, True)
        )
        return dynamics, costs, constraints

    def test_euler_data_and_constraint_bindings(self):
        for module, dtype, state, _ in self.cases:
            with self.subTest(module=module.__name__):
                dynamics, costs, constraints = self.make_continuous(
                    module, dtype, state
                )
                euler = module.IntegratedActionModelEuler(dynamics, costs, constraints)
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.zeros(euler.nu, dtype=dtype)
                problem = module.ShootingProblem(x, [euler], euler)
                for model in (euler, problem.runningModels[0], problem.terminalModel):
                    assert_constraint_dimensions(model, constraints)

                data = euler.createData()
                self.assertIs(euler.dynamics, dynamics)
                self.assertIs(euler.costs, costs)
                self.assertIs(euler.constraints, constraints)
                self.assertIsInstance(data, module.IntegratedActionDataEuler)
                self.assertIsInstance(data.dynamics, module.DynamicsDataAbstract)
                self.assertIsInstance(data.costs, module.CostDataSum)
                self.assertIsInstance(data.constraints, module.ConstraintDataManager)
                self.assertIsInstance(
                    data.control, module.ControlParametrizationDataAbstract
                )
                self.assertIsNone(data.params)
                euler.calc(data, x, u)
                self.assertEqual(data.g.shape, (constraints.ng,))
                euler.calc(data, x)
                euler.calcDiff(data, x)
                self.assertEqual(data.h.shape, (constraints.nh_T,))
                with self.assertRaises(crocoddyl.Exception):
                    euler.calc(data, x, np.zeros(euler.nu + 1, dtype=dtype))

    def test_euler_time_parameter_updates_and_copy(self):
        for module, dtype, state, cast_dtype in self.cases:
            with self.subTest(module=module.__name__):
                dynamics, costs, constraints = self.make_continuous(
                    module, dtype, state
                )
                time = module.IntegratorTime(0.02, True)
                euler = module.IntegratedActionModelEuler(
                    dynamics, costs, constraints, None, time
                )
                self.assertIs(euler.integrator_time, time)
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.linspace(-0.15, 0.2, euler.nu, dtype=dtype)
                data = euler.createData()
                euler.calc(data, x, u)
                euler.calcDiff(data, x, u)

                time.timeStep = 0.037
                self.assertAlmostEqual(euler.dt, 0.037, places=5)
                if PINOCCHIO_FLOAT32_AVAILABLE:
                    target = crocoddyl_float32 if dtype == np.float64 else crocoddyl
                    casted = euler.cast(cast_dtype)
                    self.assertIsInstance(casted, target.IntegratedActionModelEuler)
                    self.assertAlmostEqual(casted.dt, 0.037, places=5)

                manager = module.ParameterManager(state)
                manager.addParam("time", module.IntegratorTimeoptParams(state, time))
                euler.set_params(data, manager)
                self.assertIs(euler.params, manager)
                self.assertIsNotNone(euler.createData(manager.createData()).params)
                euler.update_p(data, np.array([np.log(0.025)], dtype=dtype))
                euler.calc(data, x, u)
                euler.calcDiff(data, x, u)
                self.assertAlmostEqual(euler.dt, 0.025, places=5)
                self.assertEqual(data.Fp.shape, (state.ndx,))
                self.assertIsNotNone(data.params)
                self.assertIs(copy.copy(euler).integrator_time, time)
                copied = copy.copy(data)
                copied.Fx = np.zeros_like(data.Fx)
                self.assertFalse(np.array_equal(copied.Fx, data.Fx))

    def test_rk_stage_data_and_terminal_calls(self):
        for module, dtype, state, _ in self.cases:
            with self.subTest(module=module.__name__):
                dynamics, costs, constraints = self.make_continuous(
                    module, dtype, state
                )
                rk4 = module.IntegratedActionModelRK(
                    dynamics, costs, constraints, None, None, crocoddyl.RKType.four
                )
                rk2 = module.IntegratedActionModelRK(
                    dynamics, costs, constraints, None, None, crocoddyl.RKType.two
                )
                data = rk4.createData()
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.zeros(rk4.nu, dtype=dtype)
                rk4.calc(data, x, u)
                rk4.calcDiff(data, x, u)
                self.assertEqual(rk4.ni, 4)
                self.assertEqual(len(data.dynamics), 4)
                self.assertEqual(len(data.costs), 4)
                self.assertEqual(len(data.control), 4)
                self.assertIsInstance(data.constraints, module.ConstraintDataManager)
                rk4.calc(data, x)
                rk4.calcDiff(data, x)
                other_data = rk2.createData()
                with self.assertRaises(crocoddyl.Exception):
                    rk4.calc(other_data, x, u)
                with self.assertRaises(crocoddyl.Exception):
                    rk4.calcDiff(other_data, x, u)

    def test_discretized_action_and_invalid_constructors(self):
        for module, dtype, state, _ in self.cases:
            with self.subTest(module=module.__name__):
                implicit = module.ImplicitConstraintModelMultiple(state, 0)
                dynamics = module.DynamicsModelImpulseForward(state, implicit)
                costs = module.CostModelSum(state, 0)
                constraints = module.ConstraintModelManager(state, 0)
                model = module.DiscretizedActionModel(dynamics, costs, constraints)
                data = model.createData()
                self.assertIsInstance(data, module.DiscretizedActionData)
                self.assertIs(model.dynamics, dynamics)
                self.assertIs(model.costs, costs)
                self.assertIs(model.constraints, constraints)
                x = np.asarray(state.zero(), dtype=dtype)
                model.calc(data, x, np.empty(0, dtype=dtype))
                model.calcDiff(data, x, np.empty(0, dtype=dtype))
                model.calc(data, x)
                model.calcDiff(data, x)
                self.assertIsInstance(copy.copy(model), module.DiscretizedActionModel)

                continuous, continuous_costs, _ = self.make_continuous(
                    module, dtype, state
                )
                with self.assertRaises(crocoddyl.Exception):
                    module.IntegratedActionModelEuler(dynamics, costs)
                with self.assertRaises(crocoddyl.Exception):
                    module.DiscretizedActionModel(continuous, continuous_costs)
                with self.assertRaises(crocoddyl.Exception):
                    module.IntegratedActionModelEuler(None, continuous_costs)
                with self.assertRaises(crocoddyl.Exception):
                    module.DiscretizedActionModel(None, costs)
                for data_type in (
                    module.IntegratedActionDataAbstract,
                    module.IntegratedActionDataEuler,
                    module.IntegratedActionDataRK,
                    module.DiscretizedActionData,
                ):
                    with self.assertRaises(crocoddyl.Exception):
                        data_type(None)

    def test_python_terminal_override_receives_no_control(self):
        for module, dtype, state, _ in self.cases:
            with self.subTest(module=module.__name__):

                class IntegratedDynamics(module.IntegratedActionModelAbstract):
                    def __init__(self, dynamics, costs, constraints):
                        super().__init__(dynamics, costs, constraints)
                        self.calls = []

                    def calc(self, data, x, u=None):
                        self.calls.append(("calc", u is None))
                        data.xnext = x

                    def calcDiff(self, data, x, u=None):
                        self.calls.append(("calcDiff", u is None))

                model = IntegratedDynamics(*self.make_continuous(module, dtype, state))
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.zeros(model.nu, dtype=dtype)
                problem = module.ShootingProblem(x, [model], model)
                problem.calc([x, x], [u])
                problem.calcDiff([x, x], [u])
                self.assertEqual(
                    model.calls,
                    [
                        ("calc", False),
                        ("calc", True),
                        ("calcDiff", False),
                        ("calcDiff", True),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
