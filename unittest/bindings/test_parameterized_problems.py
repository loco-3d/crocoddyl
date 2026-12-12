###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026-2026, Heriot-Watt University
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

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

SCALAR_CASES = ((crocoddyl, np.float64), (crocoddyl_float32, np.float32))


def make_dynamics_params(module, dtype, state, np_):
    class DynamicsParams(module.DynamicsParamsAbstract):
        def __init__(self):
            super().__init__(state, np_)
            self.update_calls = 0
            self.current_p = np.zeros(np_, dtype=dtype)

        def update(self, data, p):
            self.update_calls += 1
            self.current_p = np.array(p, dtype=dtype)
            data.p = self.current_p

        def computeJointTorqueRegressor(self, data, params, x, u):
            del data, params, x, u
            return np.zeros((state.nv, np_), dtype=dtype)

    item = DynamicsParams()
    manager = module.ParameterManager(state)
    manager.addParam("dynamics", item)
    return manager, item


def make_observer(module, dtype, state, np_, params_item):
    class DiscreteDynamics(module.DynamicsModelAbstract):
        def __init__(self):
            super().__init__(state, crocoddyl.DynamicsType.DiscreteTime, np_, 1)

        def calc(self, data, x, u=None):
            value = np.array(x, dtype=dtype, copy=True)
            value[0] += self.tau_meas[0]
            for j in range(np_):
                value += (j + 1) * params_item.current_p[j]
            data.vdot = value

        def calcDiff_xu(self, data, x, u=None):
            data.Fx = np.eye(state.ndx, dtype=dtype)
            data.Fu = np.zeros(data.Fu.shape, dtype=dtype)

        def calcDiff_p(self, data, x, u):
            data.Fp = np.tile(np.arange(1, np_ + 1, dtype=dtype), (state.ndx, 1))

        def set_params(self, data, manager):
            if manager.np != np_:
                raise ValueError("inconsistent parameter dimension")

        def update_p(self, data, p):
            if len(p) != np_:
                raise ValueError("inconsistent parameter dimension")

    dynamics = DiscreteDynamics()
    costs = module.CostModelSum(state, state.ndx, np_)
    costs.addCost(
        "control",
        module.CostModelResidual(state, module.ResidualModelControl(state, state.ndx)),
        1.0,
    )
    return module.DiscretizedObserverModel(dynamics, costs, 1), dynamics


class ParameterizedProblemsTest(unittest.TestCase):
    def test_shooting_phase_views(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                first = module.ActionModelLQR(4, 2, 1, 0, 0)
                second = module.ActionModelLQR(4, 1, 2, 0, 0)
                terminal = module.ActionModelLQR(4, 0, 2, 0, 0)
                params0 = module.ParameterManager(first.state)
                params0.addParam("lqr", module.LQRParams(first.state, 1))
                params1 = module.ParameterManager(second.state)
                params1.addParam("lqr", module.LQRParams(second.state, 2))
                constraints = module.ConstraintModelManager(second.state, 1, 2)
                residual = module.ResidualModelParameters(
                    second.state, np.zeros(2, dtype=dtype), 1
                )
                constraints.addConstraint(
                    "parameters", module.ConstraintModelResidual(second.state, residual)
                )
                phase0 = module.ParameterPhaseModel(params0)
                phase1 = module.ParameterPhaseModel(params1, constraints)
                problem = module.ShootingProblem(
                    x0=np.zeros(4, dtype=dtype),
                    modelPhases=[[first, first], [second]],
                    terminalModel=terminal,
                    paramsModel=[phase0, phase1],
                )

                self.assertEqual(list(problem.phase_idxs), [0, 2])
                self.assertEqual(list(problem.phase_edxs), [2, 3])
                self.assertEqual(len(problem.getRunningPhaseModels(0)), 2)
                self.assertIs(problem.getRunningPhaseModels(1)[0], second)
                problem.getRunningPhaseDatas(1)[0].cost = 2.0
                self.assertEqual(problem.runningDatas[2].cost, 2.0)
                self.assertIs(problem.paramsModel[1], phase1)
                self.assertTrue(problem.hasParamsConstraints)

                p = np.array([-0.2, 0.4], dtype=dtype)
                problem.update_p(p, 1)
                us = [
                    np.zeros(model.nu, dtype=dtype) for model in problem.runningModels
                ]
                xs = problem.rollout(us)
                cost = problem.calc(xs, us)
                self.assertTrue(np.isfinite(cost))
                self.assertEqual(problem.calcDiff(xs, us), cost)
                phase_data = problem.paramsData[1]
                phase1.calc(phase_data, xs[2], us[2])
                np.testing.assert_array_equal(phase_data.params.params.p, p)
                np.testing.assert_array_equal(phase_data.constraints.h, p)

    def test_parameterized_shooting_rejects_mutation(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                model = module.ActionModelLQR(4, 2, 1, 0, 0)
                replacement = module.ActionModelLQR(4, 2, 1, 0, 0)
                manager = module.ParameterManager(model.state)
                manager.addParam("lqr", module.LQRParams(model.state, 1))
                phase = module.ParameterPhaseModel(manager)
                problem = module.ShootingProblem(
                    np.zeros(4, dtype=dtype), [model], model, phase
                )
                data = problem.runningDatas[0]
                replacement_data = replacement.createData()

                with self.assertRaisesRegex(
                    crocoddyl.Exception, "must be reconstructed"
                ):
                    problem.circularAppend(replacement)
                with self.assertRaisesRegex(
                    crocoddyl.Exception, "must be reconstructed"
                ):
                    module.ShootingProblem.updateNode(
                        problem, 0, replacement, replacement_data
                    )
                with self.assertRaisesRegex(
                    crocoddyl.Exception, "must be reconstructed"
                ):
                    problem.terminalModel = replacement

                self.assertEqual(problem.T, 1)
                self.assertIs(problem.runningModels[0], model)
                self.assertIs(problem.terminalModel, model)
                data.cost = 7.0
                self.assertEqual(problem.runningDatas[0].cost, 7.0)

    def test_unparameterized_shooting_mutation(self):
        model = crocoddyl.ActionModelLQR(4, 2)
        replacement = crocoddyl.ActionModelLQR(4, 2)
        problem = crocoddyl.ShootingProblem(np.zeros(4), [model, model], model)
        replacement_data = replacement.createData()

        problem.circularAppend(replacement, replacement_data)
        self.assertIs(problem.runningModels[-1], replacement)
        replacement_data.cost = 1.0
        self.assertEqual(problem.runningDatas[-1].cost, 1.0)
        problem.updateModel(0, replacement)
        self.assertIs(problem.runningModels[0], replacement)
        problem.runningModels = [model, model]
        self.assertTrue(all(current is model for current in problem.runningModels))
        problem.terminalModel = replacement
        self.assertIs(problem.terminalModel, replacement)

    def test_observation_without_parameters(self):
        state = crocoddyl.StateVector(4)
        observer, _ = make_observer(crocoddyl, np.float64, state, 0, None)
        problem = crocoddyl.ObservationProblem(
            x0=state.zero(),
            tauMeas=[np.array([0.4])],
            runningModels=[observer],
            terminalModel=observer,
        )
        self.assertEqual(problem.n_phases, 0)
        self.assertEqual(len(problem.paramsModel), 0)

    def test_observation_phase_and_measured_torque_bindings(self):
        for module, dtype in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                state = module.StateVector(4)
                params0, item0 = make_dynamics_params(module, dtype, state, 1)
                params1, item1 = make_dynamics_params(module, dtype, state, 2)
                first, _ = make_observer(module, dtype, state, 1, item0)
                second, _ = make_observer(module, dtype, state, 2, item1)
                terminal, _ = make_observer(module, dtype, state, 2, item1)
                tau = [np.array([0.1], dtype=dtype), np.array([0.2], dtype=dtype)]
                problem = module.ObservationProblem(
                    x0=np.zeros(4, dtype=dtype),
                    tauMeas=tau,
                    modelPhases=[[first], [second]],
                    terminalModel=terminal,
                    paramsModel=[
                        module.ParameterPhaseModel(params0),
                        module.ParameterPhaseModel(params1),
                    ],
                )
                # Evaluation invokes Python dynamics overrides.
                problem.nthreads = 1

                self.assertIsInstance(problem, module.ProblemAbstract)
                self.assertIs(problem.getRunningPhaseModels(1)[0], second)
                problem.getRunningPhaseDatas(1)[0].cost = 1.0
                self.assertEqual(problem.runningDatas[1].cost, 1.0)
                with self.assertRaises(AttributeError):
                    problem.terminalModel = second

                p = np.array([-0.2, 0.4], dtype=dtype)
                updates = item1.update_calls
                problem.update_p(p, 1)
                self.assertEqual(item1.update_calls, updates + 1)
                ws = [np.full(state.ndx, 0.1, dtype=dtype) for _ in tau]
                xs = problem.rollout(ws)
                problem.calc(xs, ws)
                problem.calcDiff(xs, ws)
                np.testing.assert_array_equal(problem.runningDatas[1].Fp[:, 1], 2)

                np.testing.assert_array_equal(second.tau_meas, tau[1])
                problem.update_tau(1, tau[0])
                np.testing.assert_array_equal(second.tau_meas, tau[0])
                problem.update_us(tau)
                np.testing.assert_array_equal(second.tau_meas, tau[1])

    def test_copied_shooting_problem_data_lifetime(self):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--check-shooting-lifetime",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def check_shooting_lifetime():
    for module, dtype in SCALAR_CASES:
        model = module.ActionModelLQR(4, 2, 1, 0, 0)
        manager = module.ParameterManager(model.state)
        manager.addParam("lqr", module.LQRParams(model.state, 1))
        problem = module.ShootingProblem(
            np.zeros(4, dtype=dtype),
            [model],
            model,
            module.ParameterPhaseModel(manager),
        )
        params_data = problem.paramsData[0]
        running_data = problem.runningDatas[0]
        retained_model = problem.runningModels[0]
        copied = copy.copy(problem)
        del problem, model, manager
        gc.collect()

        p = np.array([0.3], dtype=dtype)
        copied.update_p(p)
        retained_model.calc(
            running_data, np.zeros(4, dtype=dtype), np.zeros(2, dtype=dtype)
        )
        np.testing.assert_array_equal(params_data.params.params.p, p)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-shooting-lifetime"]:
        check_shooting_lifetime()
    else:
        unittest.main()
