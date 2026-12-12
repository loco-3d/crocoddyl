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

try:
    import pinocchio.float32

    PINOCCHIO_FLOAT32_AVAILABLE = True
except ModuleNotFoundError:
    PINOCCHIO_FLOAT32_AVAILABLE = False

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32


class InertialParameterizationBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state64 = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
        cls.state32 = (
            cls.state64.cast(crocoddyl.DType.Float32)
            if PINOCCHIO_FLOAT32_AVAILABLE
            else None
        )

    def scalar_cases(self):
        cast_dtype = (
            crocoddyl.DType.Float32
            if PINOCCHIO_FLOAT32_AVAILABLE
            else crocoddyl.DType.Float64
        )
        cases = [(crocoddyl, np.float64, self.state64, cast_dtype)]
        if PINOCCHIO_FLOAT32_AVAILABLE:
            cases.append(
                (
                    crocoddyl_float32,
                    np.float32,
                    self.state32,
                    crocoddyl.DType.Float64,
                )
            )
        return cases

    def test_abstract_dispatch_fallback_and_copy(self):
        for module, dtype, _, _ in self.scalar_cases():
            with self.subTest(module=module.__name__):

                class Probe(module.InertialParametrizationAbstract):
                    def __init__(self, scalar_dtype=dtype):
                        super().__init__()
                        self.calls = 0
                        self.dtype = scalar_dtype

                    def fromParametrization(self, data, psi, p):
                        self.calls += 1
                        psi[:] = np.asarray(p, dtype=self.dtype) + self.dtype(1)

                    def toParametrization(self, p, psi):
                        self.calls += 1
                        p[:] = np.asarray(psi, dtype=self.dtype) - self.dtype(1)

                    def updateParametrizationDerivative(self, data, dpsi_dp, p, psi):
                        self.calls += 1
                        dpsi_dp[:, :] = np.eye(10, dtype=self.dtype)

                model = Probe()
                data = model.createData()
                self.assertIsInstance(data, module.InertialParametrizationDataAbstract)
                self.assertIsInstance(copy.copy(data), type(data))
                p = np.linspace(-0.2, 0.3, 10, dtype=dtype)
                psi = np.zeros(10, dtype=dtype)
                recovered = np.zeros(10, dtype=dtype)
                jacobian = np.zeros((10, 10), dtype=dtype)
                model.fromParametrization(data, psi, p)
                model.toParametrization(recovered, psi)
                model.updateParametrizationDerivative(data, jacobian, recovered, psi)
                np.testing.assert_allclose(
                    recovered,
                    p,
                    rtol=5e-6 if dtype == np.float32 else 1e-12,
                    atol=1e-7 if dtype == np.float32 else 0.0,
                )
                np.testing.assert_allclose(jacobian, np.eye(10, dtype=dtype))
                self.assertEqual(model.calls, 3)

                fallback = module.InertialParametrizationAbstract()
                self.assertIsInstance(
                    fallback.createData(),
                    module.InertialParametrizationDataAbstract,
                )
                with self.assertRaises(RuntimeError):
                    fallback.fromParametrization(data, psi, p)

    def test_parametrizations_write_into_numpy_outputs(self):
        for module, dtype, _, cast_dtype in self.scalar_cases():
            target_module = (
                crocoddyl_float32
                if cast_dtype == crocoddyl.DType.Float32
                else crocoddyl
            )
            for model_type in (
                module.LogCholeskyParametrization,
                module.ExpEigenValueParametrization,
            ):
                with self.subTest(module=module.__name__, model=model_type.__name__):
                    model = model_type()
                    data = model.createData()
                    p = np.linspace(-0.2, 0.3, 10, dtype=dtype)
                    psi = np.full(10, np.nan, dtype=dtype)
                    recovered = np.full(10, np.nan, dtype=dtype)
                    jacobian = np.full((10, 10), np.nan, dtype=dtype, order="C")
                    model.fromParametrization(data, psi, p)
                    model.toParametrization(recovered, psi)
                    model.updateParametrizationDerivative(data, jacobian, p, psi)
                    for output in (psi, recovered, jacobian):
                        self.assertTrue(np.isfinite(output).all())
                    self.assertIsInstance(
                        model.cast(cast_dtype),
                        getattr(target_module, model_type.__name__),
                    )

    def test_multibody_body_names_and_data_containers(self):
        for module, dtype, state, cast_dtype in self.scalar_cases():
            with self.subTest(module=module.__name__):
                pin_model = self.state64.pinocchio
                joint_name = pin_model.names[1]
                frame_name = next(
                    frame.name
                    for frame in pin_model.frames
                    if frame.parentJoint == 2 and frame.name != pin_model.names[2]
                )
                parametrization = module.LogCholeskyParametrization()
                model = module.MultibodyInertialParams(
                    state, parametrization, [joint_name, frame_name]
                )
                names = [joint_name, pin_model.names[2]]
                self.assertEqual(model.body_names.tolist(), names)
                data = model.createData()
                self.assertIsInstance(data, module.MultibodyInertialParamsData)
                self.assertEqual((data.np_action, data.np_dynamics), (0, 20))
                self.assertIsInstance(data.psi, module.StdVec_Vector10)
                self.assertIsInstance(data.dpsi_dp, module.StdVec_Matrix10)
                self.assertEqual(len(data.psi), 2)
                self.assertEqual(len(data.dpsi_dp), 2)
                self.assertEqual(data.psi[0].shape, (10,))
                self.assertEqual(data.dpsi_dp[0].shape, (10, 10))
                self.assertIsInstance(
                    data.parametrization, module.LogCholeskyParametrizationData
                )
                with self.assertRaises(AttributeError):
                    data.parametrization = parametrization.createData()
                with self.assertRaises(AttributeError):
                    model.body_names = []
                with self.assertRaises(AttributeError):
                    model.parametrization = parametrization

                collector = module.DataCollectorParams(data)
                value = np.ones(20, dtype=dtype)
                collector.params.p = value
                np.testing.assert_array_equal(data.p, value)
                p = np.asarray(model.zero(), dtype=dtype)
                p[0] += dtype(0.05)
                model.update(data, p)

                copied = copy.deepcopy(data)
                self.assertIsNot(copied.parametrization, data.parametrization)
                psi = module.StdVec_Vector10()
                jacobians = module.StdVec_Matrix10()
                for _ in names:
                    psi.append(np.full(10, 2, dtype=dtype))
                    jacobians.append(np.full((10, 10), 3, dtype=dtype))
                copied.psi = psi
                copied.dpsi_dp = jacobians
                np.testing.assert_array_equal(copied.psi[0], psi[0])
                np.testing.assert_array_equal(copied.dpsi_dp[0], jacobians[0])
                self.assertFalse(np.array_equal(copied.psi[0], data.psi[0]))
                self.assertFalse(np.array_equal(copied.dpsi_dp[0], data.dpsi_dp[0]))

                casted = model.cast(cast_dtype)
                target_module = (
                    crocoddyl_float32
                    if cast_dtype == crocoddyl.DType.Float32
                    else crocoddyl
                )
                self.assertIsInstance(casted, target_module.MultibodyInertialParams)
                self.assertEqual(casted.body_names.tolist(), names)

                model.changeBodyStatus(frame_name, False)
                self.assertEqual(model.body_names.tolist(), [joint_name])
                with self.assertRaises(crocoddyl.Exception):
                    model.update(data, model.zero())

    def test_parameter_manager_and_regressor_binding(self):
        for module, dtype, state, _ in self.scalar_cases():
            with self.subTest(module=module.__name__):
                body_name = self.state64.pinocchio.names[1]
                inertial = module.MultibodyInertialParams(
                    state,
                    module.ExpEigenValueParametrization(),
                    [body_name],
                )
                manager = module.ParameterManager(state)
                manager.addParam("inertial", inertial)
                manager_data = manager.createData()
                self.assertIsInstance(
                    manager_data.dynamics_params["inertial"],
                    module.MultibodyInertialParamsData,
                )
                p = np.asarray(manager.zero(), dtype=dtype)
                p[0] += dtype(0.05)
                manager.update(manager_data, p)
                self.assertTrue(np.array_equal(manager_data.params.p, p))

                actuation = module.ActuationModelMultibody(state)
                constraints = module.ImplicitConstraintModelMultiple(
                    state, actuation.nu
                )
                dynamics = module.DynamicsModelConstrainedForward(
                    state, actuation, constraints
                )
                data = dynamics.createData(manager_data)
                dynamics.set_params(data, manager)
                dynamics.update_p(data, p)
                x = np.asarray(state.rand(), dtype=dtype)
                u = np.linspace(-0.1, 0.2, dynamics.nu, dtype=dtype)
                dynamics.calc(data, x, u)
                dynamics.calcDiff(data, x, u)
                self.assertEqual(data.Fp.shape, (state.nv, 10))
                self.assertTrue(np.all(np.isfinite(data.Fp)))
                manager_data.params.p = p + dtype(0.01)
                self.assertTrue(
                    np.array_equal(data.multibody.params.p, p + dtype(0.01))
                )


if __name__ == "__main__":
    unittest.main()
