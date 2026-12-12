###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import unittest

import numpy as np
import pinocchio

try:
    import pinocchio.float32

    PINOCCHIO_FLOAT32_AVAILABLE = True
except ModuleNotFoundError:
    PINOCCHIO_FLOAT32_AVAILABLE = False

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


def make_joint_probe(module, dtype, joint_id=3):
    class JointProbe(module.JointDynamicsModelAbstract):
        def __init__(self):
            super().__init__(joint_id, 1, 1, 1)
            self._parametrization = np.array([dtype(0.4)], dtype=dtype)
            self.create_calls = 0
            self.update_calls = 0
            self.regressor_calls = 0

        def calc(self, data, q, v, u):
            data.friction = np.array([dtype(0.25)], dtype=dtype)
            data.tau = np.asarray(u, dtype=dtype) - data.friction

        def calcDiff(self, data, q, v, u):
            data.dtau_dq = np.zeros((1, 1), dtype=dtype)
            data.dtau_dv = np.array([[-dtype(0.5)]], dtype=dtype)
            data.dtau_du = np.eye(1, dtype=dtype)
            data.Mtau = np.eye(1, dtype=dtype)

        def commands(self, data, q, v, tau):
            data.u = np.asarray(tau, dtype=dtype) + dtype(0.25)

        def get_np(self):
            return 1

        def set_parameters(self, p):
            self._parametrization = np.asarray(p, dtype=dtype).copy()

        def get_parameters(self):
            return self._parametrization.copy()

        def get_parametrization(self):
            return self._parametrization.copy()

        def updateParametrizationDerivative(self, dgamma_dp):
            self.update_calls += 1
            return np.array([[dtype(2.0)]], dtype=dtype)

        def computeJointTorqueRegressor(self, joint_dtau_dp, q, v, u):
            self.regressor_calls += 1
            return np.array([[np.asarray(u, dtype=dtype)[0]]], dtype=dtype)

        def createData(self):
            self.create_calls += 1
            return module.JointDynamicsDataAbstract(self)

    return JointProbe()


class MultibodyActuationBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state64 = crocoddyl.StateMultibody(
            pinocchio.buildSampleModelHumanoidRandom()
        )
        cls.state32 = (
            cls.state64.cast(crocoddyl.DType.Float32)
            if PINOCCHIO_FLOAT32_AVAILABLE
            else None
        )
        pin_model = cls.state64.pinocchio
        cls.root_id = pin_model.getJointId("root_joint")
        cls.first_id = cls.root_id + 1
        first_joint = pin_model.joints[cls.first_id]
        cls.first_nq = first_joint.nq
        cls.first_nv = first_joint.nv
        cls.first_idx_v = first_joint.idx_v
        poses = (
            pinocchio.SE3(np.eye(3), np.array([0.15, 0.0, 0.0])),
            pinocchio.SE3(np.eye(3), np.array([0.0, 0.15, 0.0])),
            pinocchio.SE3(np.eye(3), np.array([-0.15, 0.0, 0.0])),
            pinocchio.SE3(np.eye(3), np.array([0.0, -0.15, 0.0])),
        )
        signs = (
            crocoddyl.ThrusterType.CCW,
            crocoddyl.ThrusterType.CW,
            crocoddyl.ThrusterType.CCW,
            crocoddyl.ThrusterType.CW,
        )
        cls.thrusters64 = [
            crocoddyl.Thruster(pose, 0.1 + 0.01 * i, signs[i], 0.1, 5.0)
            for i, pose in enumerate(poses)
        ]
        cls.thrusters32 = (
            [thruster.cast(crocoddyl.DType.Float32) for thruster in cls.thrusters64]
            if PINOCCHIO_FLOAT32_AVAILABLE
            else None
        )

    def scalar_cases(self):
        yield crocoddyl, np.float64, self.state64, self.thrusters64
        if PINOCCHIO_FLOAT32_AVAILABLE:
            yield crocoddyl_float32, np.float32, self.state32, self.thrusters32

    def test_python_joint_dispatch_from_multibody(self):
        for module, dtype, state, _ in self.scalar_cases():
            with self.subTest(module=module.__name__):
                joint = make_joint_probe(module, dtype, self.first_id)
                actuation = module.ActuationModelMultibody(state, [joint])
                data = actuation.createData()
                self.assertEqual(joint.create_calls, 1)

                x = np.asarray(state.zero(), dtype=dtype)
                u = np.array([0.7], dtype=dtype)
                actuation.calc(data, x, u)
                actuation.calcDiff(data, x, u)
                joint_data = data.joint[self.first_id][0]
                np.testing.assert_allclose(joint_data.tau, [0.45])
                np.testing.assert_allclose(joint_data.dtau_dv, [[-0.5]])
                desired_tau = np.full(state.nv, 0.3, dtype=dtype)
                actuation.commands(data, x, desired_tau)
                np.testing.assert_allclose(joint_data.u, [0.55])

                params = module.ActuationMultibodyParams(actuation)
                params_data = params.createData()
                self.assertIsInstance(params_data, module.ActuationMultibodyParamsData)
                p = np.array([0.6], dtype=dtype)
                params.update(params_data, p)
                self.assertEqual(joint.update_calls, 1)
                np.testing.assert_array_equal(joint.parameters, p)

                regressor = np.zeros((state.nv, 1), dtype=dtype)
                actuation.computeJointTorqueRegressor(regressor, x, u)
                self.assertEqual(joint.regressor_calls, 1)
                np.testing.assert_allclose(regressor[self.first_idx_v, 0], 0.7)

                base_data = module.JointDynamicsModelAbstract.createData(joint)
                self.assertIsInstance(base_data, module.JointDynamicsDataAbstract)
                self.assertEqual(joint.create_calls, 1)
                module.JointDynamicsModelAbstract.updateParametrizationDerivative(
                    joint, np.zeros((0, 0), dtype=dtype)
                )
                self.assertEqual(joint.update_calls, 1)

                abstract = module.JointDynamicsModelAbstract(self.first_id, 1, 1, 1)
                with self.assertRaises(RuntimeError):
                    abstract.calc(abstract.createData(), u, u, u)

    def test_fixed_smoothing_constructor(self):
        for module, dtype, _, _ in self.scalar_cases():
            with self.subTest(module=module.__name__):
                fixed = np.array([0.2], dtype=dtype)
                model = module.JointDynamicsModelFriction(
                    self.first_id,
                    self.first_nq,
                    np.array([0.1], dtype=dtype),
                    crocoddyl.JointFrictionType.COULOMB_FIXED_SMOOTHING,
                    True,
                    fixed,
                )
                self.assertTrue(model.passive)
                self.assertEqual(model.nu, 0)
                np.testing.assert_array_equal(model.fixed_smoothing, fixed)

    def test_friction_writes_into_numpy_buffers(self):
        for module, dtype, _, _ in self.scalar_cases():
            with self.subTest(module=module.__name__):
                p = np.array([1.3, 2.0, 5.0, 0.2, 4.0, np.log(0.5)], dtype=dtype)
                model = module.JointDynamicsModelFriction(
                    self.first_id, 1, p, crocoddyl.JointFrictionType.FULL
                )
                q = np.array([0.1], dtype=dtype)
                v = np.array([0.37], dtype=dtype)
                u = np.array([0.61], dtype=dtype)
                regressor = np.full((1, 6), np.nan, dtype=dtype, order="C")
                model.computeJointTorqueRegressor(regressor, q, v, u)
                self.assertTrue(np.isfinite(regressor).all())
                np.testing.assert_allclose(
                    regressor[0, -1], np.exp(p[-1]) * v[0], rtol=2e-5
                )

                dgamma = np.full((6, 6), np.nan, dtype=dtype, order="C")
                model.updateParametrizationDerivative(dgamma)
                expected = np.eye(6, dtype=dtype)
                expected[-1, -1] = np.exp(p[-1])
                np.testing.assert_allclose(dgamma, expected, rtol=2e-5)

    def test_multibody_joint_data_and_strided_regressors(self):
        for module, dtype, state, thrusters in self.scalar_cases():
            with self.subTest(module=module.__name__):
                identity = module.JointDynamicsModelIdentity(
                    self.first_id, self.first_nq, self.first_nv
                )
                thruster = module.JointDynamicsModelThruster(thrusters)
                self.assertEqual(thruster.thrusters[0].min_thrust, dtype(0.1))
                actuation = module.ActuationModelMultibody(
                    state=state, joints=[thruster, identity]
                )
                data = actuation.createData()
                self.assertIsInstance(data, module.ActuationDataMultibody)
                groups = data.joint
                self.assertIsInstance(groups, module.StdVec_StdVec_JointDynamicsData)
                self.assertEqual(len(groups[self.root_id]), 1)
                joint = groups[self.first_id][0]
                del groups[self.first_id]
                self.assertEqual(len(data.joint), len(groups) + 1)

                x = np.asarray(state.zero(), dtype=dtype)
                u = np.linspace(0.1, 0.1 * actuation.nu, actuation.nu, dtype=dtype)
                actuation.calc(data, x, u)
                np.testing.assert_array_equal(joint.tau, u[4:])

                shape = (state.nv, actuation.np)
                expected = np.zeros(shape, dtype=dtype)
                expected[5] = u[:4] * [-1, 1, -1, 1]
                backing = np.full((state.nv, 2 * actuation.np), np.nan, dtype=dtype)
                for output in (
                    np.empty(shape, dtype=dtype, order="C"),
                    np.empty(shape, dtype=dtype, order="F"),
                    backing[:, ::2],
                ):
                    actuation.computeJointTorqueRegressor(output, x, u)
                    np.testing.assert_allclose(output, expected)
                self.assertTrue(np.isnan(backing[:, 1::2]).all())

                p = np.array([0.21, 0.31, 0.41, 0.51], dtype=dtype)
                gamma = np.full_like(p, np.nan)
                actuation.update_p(p, gamma)
                np.testing.assert_array_equal(gamma, p)
                with self.assertRaises(crocoddyl.Exception):
                    module.ActuationModelMultibody(state, [None])

    def test_thruster_cast_type(self):
        model = crocoddyl.JointDynamicsModelThruster(self.thrusters64)
        casted = model.cast(crocoddyl.DType.Float32)
        self.assertIsInstance(casted, crocoddyl_float32.JointDynamicsModelThruster)


if __name__ == "__main__":
    unittest.main()
