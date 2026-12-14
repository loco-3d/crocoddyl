###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026-2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import pickle
import tempfile
import unittest

import numpy as np

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


class SolverProbe:
    def __init__(self, dtype):
        self.xs = [np.zeros(2, dtype=dtype), np.ones(2, dtype=dtype)]
        self.us = [np.zeros(1, dtype=dtype)]
        self.fs = [np.zeros(2, dtype=dtype)]
        self.ps = [
            np.array([0.2, -0.3], dtype=dtype),
            np.array([0.4], dtype=dtype),
        ]
        self.Vpp_phase = [
            np.eye(2, dtype=dtype),
            2 * np.eye(1, dtype=dtype),
        ]
        self.iter = 0
        self.cost = 1.5
        self.preg = 1e-6
        self.dreg = 2e-6
        self.stepLength = 0.5
        self.ffeas = 3e-4
        self.hfeas = 4e-4

    def stoppingCriteria(self):
        return 5e-5

    def expectedImprovement(self):
        return np.array([0.0, -0.25])


class IdentityParametrization:
    @staticmethod
    def fromParametrization(data, psi, p):
        psi[:] = p

    @staticmethod
    def updateParametrizationDerivative(data, dpsi_dp, p, psi):
        dpsi_dp[:, :] = np.eye(10)


class PlotSolverProbe:
    def __init__(self, log):
        self.xs = [np.zeros(2), np.ones(2)]
        self.us = [np.zeros(1), np.zeros(0)]
        self.ps = log.ps[-1]
        self.Vpp_phase = log.Vpp_phase[-1]
        self._callbacks = [log]

    def getCallbacks(self):
        return self._callbacks


class CallbackAndPlottingTest(unittest.TestCase):
    def test_parameter_history_owns_every_phase(self):
        solver = SolverProbe(np.float64)
        logger = crocoddyl.CallbackLogger()
        p = [value.copy() for value in solver.ps]
        precision = [value.copy() for value in solver.Vpp_phase]
        logger(solver)

        for value in (*solver.ps, *solver.Vpp_phase):
            value.flat[0] += 1.0
        solver.iter = 1
        logger(solver)
        self.assertEqual([len(entry) for entry in logger.ps], [2, 2])
        self.assertEqual([len(entry) for entry in logger.Vpp_phase], [2, 2])
        for original, actual in zip(p, logger.ps[0]):
            np.testing.assert_array_equal(actual, original)
        for original, actual in zip(precision, logger.Vpp_phase[0]):
            np.testing.assert_array_equal(actual, original)

        del solver.ps, solver.Vpp_phase
        logger(solver)
        self.assertEqual(len(logger.ps), 2)
        self.assertEqual(len(logger.Vpp_phase), 2)

    def test_parameter_history_from_scalar_solvers(self):
        for module, dtype in (
            (crocoddyl, np.float64),
            (crocoddyl_float32, np.float32),
        ):
            with self.subTest(module=module.__name__):
                running = module.ActionModelLQR(1, 1, 1, 0, 0, True)
                terminal = module.ActionModelLQR(1, 0, 1, 0, 0, True)
                manager = module.ParameterManager(running.state)
                manager.addParam("lqr", module.LQRParams(running.state, 1))
                params_model = module.ParameterPhaseModel(manager)
                problem = module.ShootingProblem(
                    np.zeros(1, dtype=dtype), [running], terminal, params_model
                )
                us = [np.zeros(1, dtype=dtype)]
                solver = module.SolverFDDP(problem)
                logger = module.CallbackLogger()
                solver.setCallbacks([logger])
                solver.solve(
                    problem.rollout(us),
                    us,
                    [np.array([0.2], dtype=dtype)],
                    1,
                    True,
                )

                self.assertEqual(len(logger.ps), 1)
                self.assertEqual(len(logger.Vpp_phase), 1)
                self.assertEqual(logger.ps[0][0].dtype, dtype)
                self.assertEqual(logger.Vpp_phase[0][0].dtype, dtype)

    def make_covariance_case(self):
        inertial = np.array([2.0, 0.2, -0.4, 0.6, 1.0, 0.1, 1.1, 0.2, 0.3, 1.2])
        log = crocoddyl.CallbackLogger()
        log.ps = [
            [np.r_[0.5, -0.5, inertial], np.array([0.2])],
            [np.r_[0.4, -0.4, inertial + 0.1], np.array([0.3])],
        ]
        log.Vpp_phase = [[4 * np.eye(12), np.eye(1)], [5 * np.eye(12), np.eye(1)]]
        log.pregs = [0.0, 0.0]
        log.xs = [np.zeros(2), np.ones(2)]
        log.costs = [2.0, 1.0]
        log.dregs = [0.0, 0.0]
        log.grads = [1.0, 0.5]
        log.stops = [0.2, 0.1]
        log.steps = [0.5, 1.0]
        return PlotSolverProbe(log), inertial

    def test_covariance_uses_complete_iteration_history(self):
        solver, inertial = self.make_covariance_case()
        initial = np.r_[0.7, -0.7, inertial + 0.2]
        covariance = crocoddyl.computeInertialCovariances(
            solver,
            IdentityParametrization(),
            None,
            1,
            initial_p=initial,
            parameter_slice=slice(2, 12),
        )
        self.assertEqual(covariance["x0"], -1)
        self.assertEqual(covariance["parameters_re"].shape, (10, 3))
        np.testing.assert_allclose(covariance["parameters_re"][0], [2.2, 2.0, 2.1])
        np.testing.assert_allclose(
            covariance["parameters_re"][1], [0.4 / 2.2, 0.2 / 2.0, 0.3 / 2.1]
        )
        self.assertTrue(np.isnan(covariance["parameters_std"][:, 0]).all())
        self.assertTrue(np.isfinite(covariance["parameters_std"][:, 1:]).all())

    def test_headless_estimation_and_friction_plots(self):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as error:
            self.skipTest(str(error))

        self.addCleanup(plt.close, "all")
        plt.close("all")
        solver, inertial = self.make_covariance_case()
        parametrization = IdentityParametrization()
        covariance = crocoddyl.computeInertialCovariances(
            solver, parametrization, None, 1, parameter_slice=slice(2, 12)
        )
        control_solver = type("ControlSolver", (), {"xs": solver.xs})()
        crocoddyl.plotInertialEstimationWithCovariance(
            solver,
            control_solver,
            crocoddyl.StateVector(2),
            parametrization,
            None,
            inertial,
            1,
            covariance,
            show=False,
        )
        self.assertTrue(set(range(1, 7)).issubset(plt.get_fignums()))

        friction_type = crocoddyl.JointFrictionType.COULOMB_FIXED_SMOOTHING
        crocoddyl.plotFrictionParam(
            np.log([[0.4], [0.5]]),
            friction_type,
            nominal=np.log([0.3]),
            fixed_smoothing=np.log([2.0]),
            figIndex=7,
            joint_name=["joint 1", "joint 2"],
            parametrized=True,
            show=False,
        )
        axes = plt.figure(7).axes
        self.assertEqual([axis.get_title() for axis in axes], ["joint 1", "joint 2"])
        for axis in axes:
            self.assertEqual(len(axis.lines), 2)
            for line in axis.lines:
                self.assertTrue(np.isfinite(line.get_ydata()).all())

        with self.assertRaisesRegex(ValueError, "fixed_smoothing"):
            crocoddyl.plotFrictionParam(
                np.zeros((1, 1)),
                friction_type,
                fixed_smoothing=np.zeros((1, 2)),
                show=False,
            )

    def test_saved_log_contains_parameter_history(self):
        solver = SolverProbe(np.float64)
        logger = crocoddyl.CallbackLogger()
        logger(solver)
        with tempfile.NamedTemporaryFile() as output:
            crocoddyl.saveLogfile(output.name, logger)
            output.seek(0)
            data = pickle.load(output)
        self.assertEqual(len(data["ps"][0]), 2)
        self.assertEqual(len(data["Vpp_phase"][0]), 2)


if __name__ == "__main__":
    unittest.main()
