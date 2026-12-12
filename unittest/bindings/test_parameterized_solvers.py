###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026-2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import unittest

import numpy as np
from test_parameterized_problems import make_dynamics_params, make_observer

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


class ParameterizedSolversTest(unittest.TestCase):
    def make_problem(self, module, dtype):
        phase0 = module.ActionModelLQR(4, 2, 1, 0, 1)
        phase1 = module.ActionModelLQR(4, 1, 2, 0, 1)
        terminal = module.ActionModelLQR(4, 0, 2, 0, 0)
        H0 = np.zeros((1, 7), dtype=dtype)
        H0[0, 4] = 1
        H0[0, 6] = 0.4
        phase0.H = H0
        H1 = np.zeros((1, 7), dtype=dtype)
        H1[0, 4] = 1
        H1[0, 5:] = (-0.25, 0.3)
        phase1.H = H1
        params0 = module.ParameterManager(phase0.state)
        params1 = module.ParameterManager(phase1.state)
        params0.addParam("lqr", module.LQRParams(phase0.state, 1))
        params1.addParam("lqr", module.LQRParams(phase1.state, 2))
        params0.addParam("inactive", module.LQRParams(phase0.state, 2), active=False)
        params1.addParam("inactive", module.LQRParams(phase1.state, 1), active=False)
        phase_params0 = module.ParameterPhaseModel(params0)
        phase_params1 = module.ParameterPhaseModel(params1)
        problem = module.ShootingProblem(
            np.zeros(4, dtype=dtype),
            [[phase0, phase0], [phase1, phase1]],
            terminal,
            [phase_params0, phase_params1],
        )
        us = [
            np.full(2, 0.1, dtype=dtype),
            np.full(2, -0.05, dtype=dtype),
            np.full(1, 0.2, dtype=dtype),
            np.full(1, -0.1, dtype=dtype),
        ]
        return problem, problem.rollout(us), us

    def check_parameterized_solvers(self, module, dtype):
        problem, xs, us = self.make_problem(module, dtype)
        init_ps = [np.array([0.2], dtype=dtype), np.array([-0.3, 0.4], dtype=dtype)]
        cast_dtype = (
            crocoddyl.DType.Float32 if module is crocoddyl else crocoddyl.DType.Float64
        )

        class Callback(module.CallbackAbstract):
            def __init__(self):
                super().__init__()
                self.solver = None

            def __call__(self, solver):
                self.solver = solver

        solvers = (
            module.SolverFDDP(problem),
            module.SolverIntro(
                problem,
                crocoddyl.DynamicsSolverType.FeasShoot,
                crocoddyl.EqualitySolverType.QrNull,
            ),
        )
        for solver in solvers:
            with self.subTest(solver=type(solver).__name__):
                self.assertFalse(solver.solve(xs, us, init_ps, 0, True))
                self.assertEqual(len(solver.ps), 2)
                for phase, expected in enumerate(init_ps):
                    np.testing.assert_array_equal(solver.ps[phase], expected)

                solver.computeDirection(True)
                self.assertEqual(
                    [value.shape for value in solver.Vp], [(1,), (1,), (2,), (2,), (2,)]
                )
                # EigenPy can expose one-row or one-column matrices as vectors.
                self.assertEqual([value.size for value in solver.Qpu], [2, 2, 2, 2])
                with self.assertRaisesRegex(Exception, "cannot be cast"):
                    solver.cast(cast_dtype)

                callback = Callback()
                solver.setCallbacks([callback])
                solver.solve(xs, us, init_ps, 1, True, 1e-6)
                self.assertIsInstance(callback.solver, type(solver))
                self.assertIs(callback.solver.problem, problem)
                self.assertEqual(
                    [value.shape for value in callback.solver.ps], [(1,), (2,)]
                )

        standard_model = module.ActionModelLQR(4, 2)
        standard_problem = module.ShootingProblem(
            np.zeros(4, dtype=dtype),
            [standard_model],
            module.ActionModelLQR(4, 0),
        )
        for solver_type in (module.SolverFDDP, module.SolverIntro):
            standard = solver_type(standard_problem)
            self.assertFalse(standard.solve([], [], maxiter=0))
            self.assertEqual(standard.cast(cast_dtype).problem.T, 1)
            with self.assertRaisesRegex(Exception, "problem is null"):
                solver_type(None)

    def check_observation_problem(self, module, dtype):
        state = module.StateVector(4)
        params, item = make_dynamics_params(module, dtype, state, 1)
        observer0, _ = make_observer(module, dtype, state, 1, item)
        observer1, _ = make_observer(module, dtype, state, 1, item)
        terminal, _ = make_observer(module, dtype, state, 1, item)
        tau = [np.array([0.1], dtype=dtype), np.array([0.2], dtype=dtype)]
        problem = module.ObservationProblem(
            np.zeros(4, dtype=dtype),
            tau,
            [observer0, observer1],
            terminal,
            module.ParameterPhaseModel(params),
        )
        # This problem calls Python dynamics overrides from the solver.
        problem.nthreads = 1
        process_noise = [
            np.linspace(0.1, 0.4, 4, dtype=dtype),
            np.linspace(-0.4, -0.1, 4, dtype=dtype),
        ]
        xs = problem.rollout(process_noise)
        solver = module.SolverFDDP(problem)
        init_ps = [np.array([0.35], dtype=dtype)]
        solver.solve(xs, process_noise, init_ps, 0, True)
        solver.computeDirection(True)
        self.assertEqual(solver.ps[0].shape, (1,))
        self.assertTrue(np.all(np.isfinite(solver.dps[0])))

    def test_float64(self):
        self.check_parameterized_solvers(crocoddyl, np.float64)
        self.check_observation_problem(crocoddyl, np.float64)

    def test_float32(self):
        self.check_parameterized_solvers(crocoddyl_float32, np.float32)
        self.check_observation_problem(crocoddyl_float32, np.float32)


if __name__ == "__main__":
    unittest.main()
