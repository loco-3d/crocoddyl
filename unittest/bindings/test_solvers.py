import unittest
from random import randint

import numpy as np
from factory import SolverFDDP

import crocoddyl


class UnicycleFDDPTest(unittest.TestCase):
    def setUp(self):
        self.T = randint(1, 21)
        model = crocoddyl.ActionModelUnicycle()
        state = model.state
        self.xs = []
        self.us = []
        self.xs.append(state.rand())
        rng = np.random.default_rng()
        for _ in range(self.T):
            self.xs.append(state.rand())
            self.us.append(rng.random(model.nu))
        problem = crocoddyl.ShootingProblem(self.xs[0], [model] * self.T, model)
        reference_problem = crocoddyl.ShootingProblem(
            self.xs[0], [model] * self.T, model
        )
        self.solver = crocoddyl.SolverFDDP(problem)
        self.solver_der = SolverFDDP(reference_problem)

    def test_number_of_nodes(self):
        # Check the number of nodes
        self.assertEqual(
            self.T, self.solver.problem.T, "Wrong number of nodes in SOLVER"
        )
        self.assertEqual(
            self.T, self.solver_der.problem.T, "Wrong number of nodes in SOLVER_DER"
        )

    def test_solve(self):
        # Run maximum 10 iterations in order to boost test analysis
        self.solver.solve([], [], maxiter=10)
        self.solver_der.solve([], [], maxiter=10)
        for x1, x2 in zip(self.solver.xs, self.solver_der.xs):
            self.assertTrue(np.allclose(x1, x2, atol=1e-9), "xs doesn't match.")
        for u1, u2 in zip(self.solver.us, self.solver_der.us):
            self.assertTrue(np.allclose(u1, u2, atol=1e-9), "us doesn't match.")
        for k1, k2 in zip(self.solver.k, self.solver_der.k):
            self.assertTrue(np.allclose(k1, k2, atol=1e-9), "k doesn't match.")

    def test_legacy_positional_solve(self):
        self.assertFalse(self.solver.solve(self.xs, self.us, 0, False, 0.1))
        self.assertFalse(self.solver_der.solve(self.xs, self.us, 0, False, 0.1))

    def test_compute_search_direction(self):
        # Compute the direction
        self.solver.setCandidate([], [], False)
        self.solver_der.setCandidate([], [], False)
        self.solver.computeDirection()
        self.solver_der.computeDirection()
        # Check the LQ model of the Hamiltonian
        for qx1, qx2 in zip(self.solver.Qx, self.solver_der.Qx):
            self.assertTrue(np.allclose(qx1, qx2, atol=1e-9), "Qx doesn't match.")
        for qu1, qu2 in zip(self.solver.Qu, self.solver_der.Qu):
            self.assertTrue(np.allclose(qu1, qu2, atol=1e-9), "Qu doesn't match.")
        for qxx1, qxx2 in zip(self.solver.Qxx, self.solver_der.Qxx):
            self.assertTrue(np.allclose(qxx1, qxx2, atol=1e-9), "Qxx doesn't match.")
        for qxu1, qxu2 in zip(self.solver.Qxu, self.solver_der.Qxu):
            self.assertTrue(np.allclose(qxu1, qxu2, atol=1e-9), "Quu doesn't match.")
        for quu1, quu2 in zip(self.solver.Quu, self.solver_der.Quu):
            self.assertTrue(np.allclose(quu1, quu2, atol=1e-9), "Quu doesn't match.")
        for vx1, vx2 in zip(self.solver.Vx, self.solver_der.Vx):
            self.assertTrue(np.allclose(vx1, vx2, atol=1e-9), "Vx doesn't match.")
        for vxx1, vxx2 in zip(self.solver.Vxx, self.solver_der.Vxx):
            self.assertTrue(np.allclose(vxx1, vxx2, atol=1e-9), "Vxx doesn't match.")

    def test_try_step(self):
        # Try a full step and check the improvement in the cost
        self.solver.setCandidate([], [], False)
        self.solver_der.setCandidate([], [], False)
        self.solver.computeDirection()
        self.solver_der.computeDirection()
        cost = self.solver.tryStep()
        costDer = self.solver_der.tryStep()
        self.assertAlmostEqual(cost, costDer, 9, "Wrong cost value for full step")
        # Try a half step and check the improvement in the cost
        cost = self.solver.tryStep(0.5)
        costDer = self.solver_der.tryStep(0.5)
        self.assertAlmostEqual(cost, costDer, 9, "Wrong cost value for half step")

    def test_stopping_criteria(self):
        # Run 2 iteration in order to boost test analysis
        self.solver.solve([], [], maxiter=2)
        self.solver_der.solve([], [], maxiter=2)
        # Compute and check the stopping criteria
        stop = self.solver.stoppingCriteria()
        stopDer = self.solver_der.stoppingCriteria()
        self.assertAlmostEqual(stop, stopDer, 9, "Wrong stopping value")

    def test_expected_improvement(self):
        # Run 2 iteration in order to boost test analysis
        self.solver.solve([], [], maxiter=2)
        self.solver_der.solve([], [], maxiter=2)
        expImp = self.solver.expectedImprovement()
        expImpDer = self.solver_der.expectedImprovement()
        self.assertTrue(
            np.allclose(expImp, expImpDer, atol=1e-9),
            "Expected improvement doesn't match.",
        )


if __name__ == "__main__":
    unittest.main()
