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


class ParameterEnergyResidualBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state64 = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
        parametrization = crocoddyl.LogCholeskyParametrization()
        workspace = parametrization.createData()
        seed = np.array([0.2, -0.1, 0.15, -0.2, 0.1, -0.25, 0.3, 0.05, -0.08, 0.12])
        physical = np.empty(10)
        parametrization.fromParametrization(workspace, physical, seed)
        cls.state64.pinocchio.inertias[1] = pinocchio.Inertia.FromDynamicParameters(
            physical
        )
        cls.body_name = cls.state64.pinocchio.names[1]
        cls.joint_nq = cls.state64.pinocchio.joints[1].nq
        cls.state32 = (
            cls.state64.cast(crocoddyl.DType.Float32)
            if PINOCCHIO_FLOAT32_AVAILABLE
            else None
        )

    def scalar_cases(self):
        yield crocoddyl, np.float64, self.state64
        if PINOCCHIO_FLOAT32_AVAILABLE:
            yield crocoddyl_float32, np.float32, self.state32

    def make_parameter_manager(self, module, dtype, state):
        friction = module.JointDynamicsModelFriction(
            1,
            self.joint_nq,
            np.log(np.array([0.3, 4.0], dtype=dtype)),
            crocoddyl.JointFrictionType.COULOMB,
        )
        actuation = module.ActuationModelMultibody(state, [friction])
        inertial = module.MultibodyInertialParams(
            state, module.LogCholeskyParametrization(), [self.body_name]
        )
        time = module.IntegratorTime(0.02, True)
        manager = module.ParameterManager(state)
        manager.addParam("time", module.IntegratorTimeoptParams(state, time))
        manager.addParam("actuation", module.ActuationMultibodyParams(actuation))
        manager.addParam("inertial", inertial)
        return actuation, manager

    def test_parameter_residuals_with_manager_data(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                actuation, manager = self.make_parameter_manager(module, dtype, state)
                data = manager.createData()
                p = np.asarray(manager.zero(), dtype=dtype)
                manager.update(data, p)
                x = np.asarray(state.zero(), dtype=dtype)
                nu = actuation.nu

                parameters = module.ResidualModelParameters(state, p - dtype(0.2), nu)
                parameter_data = parameters.createData(data)
                parameters.calc(parameter_data, x)
                np.testing.assert_allclose(parameter_data.r, dtype(0.2), atol=5e-7)

                gamma = data.dynamics_params["actuation"].gamma
                actuation_residual = module.ResidualModelActuationParameters(
                    state, gamma, nu, manager.np, "actuation"
                )
                actuation_data = actuation_residual.createData(data)
                self.assertIsInstance(
                    actuation_data, module.ResidualDataActuationParameters
                )
                self.assertEqual(actuation_data.np_offset, 1)

                psi = data.dynamics_params["inertial"].psi[0]
                inertial = module.ResidualModelInertialParameters(
                    state, psi, nu, manager.np, "inertial"
                )
                inertial_data = inertial.createData(data)
                self.assertIsInstance(
                    inertial_data, module.ResidualDataInertialParameters
                )
                self.assertEqual(inertial_data.np_offset, 3)

                mass = module.ResidualModelTotalMass(
                    state, 0.0, nu, manager.np, "inertial"
                )
                mass_data = mass.createData(data)
                self.assertIsInstance(mass_data, module.ResidualDataTotalMass)
                self.assertEqual(mass.param_name, "inertial")

    def test_linear_parameter_numpy_binding(self):
        state = crocoddyl.StateVector(2)
        matrix = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [0.0, 0.0, 1.0]])
        model = crocoddyl.ResidualModelLinearParameters(state, matrix, 2, 3)
        params = crocoddyl.ParamsDataAbstract(3, 0)
        params.p = np.array([0.1, 0.2, 0.3])
        collector = crocoddyl.DataCollectorParams(params)
        data = model.createData(collector)
        model.calc(data, state.zero(), np.zeros(2))
        model.calcDiff(data, state.zero(), np.zeros(2))
        np.testing.assert_allclose(data.r, matrix @ params.p)
        np.testing.assert_array_equal(data.Rp, matrix)
        self.assertEqual(model.param_name, "")

    def test_energy_and_power_with_dynamics_collector(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                actuation, manager = self.make_parameter_manager(module, dtype, state)
                implicit = module.ImplicitConstraintModelMultiple(state, actuation.nu)
                dynamics = module.DynamicsModelConstrainedForward(
                    state, actuation, implicit
                )
                manager_data = manager.createData()
                dynamics_data = dynamics.createData(manager_data)
                dynamics.set_params(dynamics_data, manager)
                dynamics.update_p(
                    dynamics_data, np.asarray(manager.zero(), dtype=dtype)
                )
                shared = dynamics_data.shared
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.full(actuation.nu, 0.2, dtype=dtype)

                for model_type in (
                    module.ResidualModelPotentialEnergy,
                    module.ResidualModelKineticEnergy,
                ):
                    model = model_type(state, actuation.nu, manager.np, 0.3, "inertial")
                    data = model.createData(shared)
                    model.calc(data, x, u)
                    model.calcDiff(data, x, u)
                    self.assertEqual(data.Rp.shape, (manager.np,))
                    model.reference = 0.7
                    self.assertAlmostEqual(model.reference, 0.7, places=5)

                power = module.ResidualModelPower(
                    state, actuation.nu, manager.np, 0.025, "inertial", "actuation"
                )
                self.assertEqual(power.inertial_param_name, "inertial")
                self.assertEqual(power.actuation_param_name, "actuation")
                data = power.createData(shared)
                data.r[:] = 1
                power.calc(data, x)
                power.calcDiff(data, x)
                np.testing.assert_array_equal(data.r, np.zeros(1, dtype=dtype))
                with self.assertRaises(TypeError):
                    module.ResidualModelPotentialEnergy(
                        state, actuation.nu, manager.np, 0.0, None
                    )


if __name__ == "__main__":
    unittest.main()
