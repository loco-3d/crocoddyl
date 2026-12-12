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


class MultibodyDynamicsBindingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state64 = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
        cls.state32 = (
            cls.state64.cast(crocoddyl.DType.Float32)
            if PINOCCHIO_FLOAT32_AVAILABLE
            else None
        )

    def scalar_cases(self):
        yield crocoddyl, np.float64, self.state64
        if PINOCCHIO_FLOAT32_AVAILABLE:
            yield crocoddyl_float32, np.float32, self.state32

    @staticmethod
    def make_constraints(module, state, dtype, nu):
        frame_id = len(state.pinocchio.frames) - 1
        contact = module.ContactModel(
            state,
            frame_id,
            state.pinocchio.frames[frame_id].placement,
            pinocchio.LOCAL_WORLD_ALIGNED,
            nu,
            np.array([0.1, 0.2], dtype=dtype),
            [True, True, True, False, False, False],
        )
        constraints = module.ImplicitConstraintModelMultiple(state, nu)
        constraints.addConstraint("contact", contact)
        return constraints

    @staticmethod
    def state_point(state, dtype):
        dx = np.linspace(-0.08, 0.12, state.ndx, dtype=dtype)
        return np.asarray(state.integrate(state.zero(), dx), dtype=dtype)

    def make_friction_actuation(self, module, state, dtype):
        joint_id = next(
            jid
            for jid in range(1, state.pinocchio.njoints)
            if state.pinocchio.joints[jid].nv == 1
        )
        friction = module.JointDynamicsModelFriction(
            joint_id,
            state.pinocchio.joints[joint_id].nq,
            np.log(np.array([0.15, 3.0, 0.2], dtype=dtype)),
            crocoddyl.JointFrictionType.COULOMB_VISCOUS,
        )
        return module.ActuationModelMultibody(state, [friction])

    def test_forward_data_and_terminal_overloads(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                actuation = module.ActuationModelMultibody(state)
                constraints = self.make_constraints(module, state, dtype, actuation.nu)
                model = module.DynamicsModelConstrainedForward(
                    state, actuation, constraints
                )
                data = model.createData()
                self.assertIsInstance(data, module.DynamicsDataConstrainedForward)
                self.assertIs(model.actuation, actuation)
                self.assertIs(model.constraints, constraints)
                with self.assertRaises(AttributeError):
                    data.shared = None

                x = self.state_point(state, dtype)
                u = np.linspace(-0.2, 0.3, model.nu, dtype=dtype)
                model.calc(data, x, u)
                model.calcDiff_xu(data, x, u)
                self.assertEqual(data.Fu.shape, (state.nv, model.nu))
                copied = copy.copy(data)
                original = data.Fu.copy()
                sentinel = np.full(data.Fu.shape, 4.0, dtype=dtype)
                data.Fu = sentinel

                model.calc(data, x)
                model.calcDiff_xu(data, x)
                np.testing.assert_array_equal(data.Fu, sentinel)
                np.testing.assert_array_equal(copied.Fu, original)

                if PINOCCHIO_FLOAT32_AVAILABLE:
                    target = crocoddyl_float32 if module is crocoddyl else crocoddyl
                    cast_dtype = (
                        crocoddyl.DType.Float32
                        if module is crocoddyl
                        else crocoddyl.DType.Float64
                    )
                    self.assertIsInstance(
                        model.cast(cast_dtype), target.DynamicsModelConstrainedForward
                    )

    def test_estimation_uses_measured_torque(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                actuation = module.ActuationModelMultibody(state)
                constraints = self.make_constraints(module, state, dtype, actuation.nu)
                model = module.DynamicsModelConstrainedForward(
                    state,
                    actuation,
                    constraints,
                    0,
                    crocoddyl.DynamicsType.ContinuousEstimation,
                )
                tau = np.linspace(-0.1, 0.2, actuation.nu, dtype=dtype)
                model.update_tau(tau)
                np.testing.assert_array_equal(model.tau_meas, tau)
                self.assertEqual(model.nu, 0)
                data = model.createData()
                x = self.state_point(state, dtype)
                u = np.empty(0, dtype=dtype)
                model.calc(data, x, u)
                model.calcDiff(data, x, u)
                self.assertEqual(data.Fu.shape, (state.nv, 0))

    def test_inverse_and_impulse_bindings(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                actuation = module.ActuationModelMultibody(state)
                x = self.state_point(state, dtype)
                constraints = self.make_constraints(module, state, dtype, state.nv + 3)
                inverse = module.DynamicsModelConstrainedInverse(
                    state, actuation, constraints
                )
                data = inverse.createData()
                self.assertIsInstance(data, module.DynamicsDataConstrainedInverse)
                u = np.zeros(inverse.nu, dtype=dtype)
                inverse.calc(data, x, u)
                inverse.calcDiff(data, x, u)
                self.assertEqual(data.h.shape, (3,))

                constraints = self.make_constraints(module, state, dtype, 0)
                impulse = module.DynamicsModelImpulseForward(
                    state, constraints, 0, 0.2, 0.1
                )
                impulse_data = impulse.createData()
                self.assertIsInstance(impulse_data, module.DynamicsDataImpulseForward)
                self.assertAlmostEqual(impulse.r_coeff, 0.2, places=6)
                self.assertAlmostEqual(impulse.JMinvJt_damping, 0.1, places=6)
                impulse.calc(impulse_data, x, np.empty(0, dtype=dtype))
                impulse.calc(impulse_data, x)
                impulse.calcDiff(impulse_data, x)
                self.assertEqual(impulse.nu, 0)

    def test_external_parameter_data_is_shared(self):
        for module, dtype, state in self.scalar_cases():
            actuation = self.make_friction_actuation(module, state, dtype)
            manager = module.ParameterManager(state)
            manager.addParam("actuation", module.ActuationMultibodyParams(actuation))
            p = np.asarray(manager.zero(), dtype=dtype) + dtype(0.05)
            forward_constraints = module.ImplicitConstraintModelMultiple(
                state, actuation.nu
            )
            inverse_constraints = module.ImplicitConstraintModelMultiple(
                state, state.nv
            )
            impulse_constraints = self.make_constraints(module, state, dtype, 0)
            models = (
                module.DynamicsModelConstrainedForward(
                    state, actuation, forward_constraints
                ),
                module.DynamicsModelConstrainedInverse(
                    state, actuation, inverse_constraints
                ),
                module.DynamicsModelImpulseForward(state, impulse_constraints),
            )
            for model in models:
                with self.subTest(module=module.__name__, model=type(model).__name__):
                    payload = manager.createData()
                    data = model.createData(payload)
                    model.set_params(data, manager)
                    model.update_p(data, p)
                    np.testing.assert_array_equal(payload.params.p, p)

                    updated = p + dtype(0.01)
                    payload.params.p = updated
                    np.testing.assert_array_equal(data.multibody.params.p, updated)


if __name__ == "__main__":
    unittest.main()
