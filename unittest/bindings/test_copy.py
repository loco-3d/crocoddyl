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


class CopyBindingsTest(unittest.TestCase):
    def test_copyable_model_types(self):
        state = crocoddyl.StateVector(2)
        residual = crocoddyl.ResidualModelState(state)
        multibody = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
        actuation = crocoddyl.ActuationModelMultibody(multibody)
        constraints = crocoddyl.ImplicitConstraintModelMultiple(multibody, actuation.nu)
        dynamics = crocoddyl.DynamicsModelConstrainedForward(
            multibody, actuation, constraints
        )
        costs = crocoddyl.CostModelSum(multibody, actuation.nu)
        models = (
            state,
            multibody,
            crocoddyl.ActionModelUnicycle(),
            crocoddyl.IntegratedActionModelEuler(dynamics, costs),
            dynamics,
            actuation,
            crocoddyl.JointDynamicsModelIdentity(1, 1, 1),
            crocoddyl.ActivationModelQuad(2),
            residual,
            crocoddyl.CostModelResidual(state, residual),
            crocoddyl.ConstraintModelResidual(state, residual),
            crocoddyl.ControlParametrizationModelPolyOne(2),
            crocoddyl.FrictionCone(),
            crocoddyl.CallbackVerbose(),
        )
        for model in models:
            for clone in (copy.copy, copy.deepcopy):
                with self.subTest(model=type(model).__name__, clone=clone.__name__):
                    copied = clone(model)
                    self.assertIs(type(copied), type(model))
                    self.assertIsNot(copied, model)

    def test_action_data_copies_own_their_arrays(self):
        model = crocoddyl.ActionModelUnicycle()
        data = model.createData()
        state = np.array([0.2, -0.3, 0.4])
        data.xnext = state
        for clone in (copy.copy, copy.deepcopy):
            with self.subTest(clone=clone.__name__):
                copied = clone(data)
                self.assertIs(type(copied), type(data))
                np.testing.assert_array_equal(copied.xnext, state)
                copied.xnext = np.zeros_like(state)
                np.testing.assert_array_equal(data.xnext, state)

    def test_problem_copy_shares_running_data(self):
        model = crocoddyl.ActionModelLQR(2, 2)
        problem = crocoddyl.ShootingProblem(model.state.zero(), [model], model)
        copied = copy.copy(problem)
        self.assertIs(copied.runningModels[0], model)
        copied.runningDatas[0].cost = 2.0
        self.assertEqual(problem.runningDatas[0].cost, 2.0)

    def test_solver_copy_shares_problem(self):
        model = crocoddyl.ActionModelLQR(2, 2)
        problem = crocoddyl.ShootingProblem(model.state.zero(), [model], model)
        solver = crocoddyl.SolverFDDP(problem)
        copied = copy.deepcopy(solver)
        self.assertIsNot(copied, solver)
        self.assertIs(copied.problem, problem)


if __name__ == "__main__":
    unittest.main()
