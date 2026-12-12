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


def make_probe(module, state, dtype, nc, nu):
    class Probe(module.ImplicitConstraintModelAbstract):
        def __init__(self):
            super().__init__(state, pinocchio.LOCAL, nc, nu)
            self.calc_calls = 0
            self.diff_calls = 0
            self.force_calls = 0

        def calc(self, data, x):
            self.calc_calls += 1
            data.Jc = np.full((nc, state.nv), dtype(2), dtype=dtype)
            data.a0 = np.arange(nc, dtype=dtype) + dtype(1)

        def calcDiff(self, data, x):
            self.diff_calls += 1
            data.da0_dx = np.full((nc, state.ndx), dtype(3), dtype=dtype)
            data.dv0_dq = np.full((nc, state.nv), dtype(4), dtype=dtype)

        def updateForce(self, data, force):
            self.force_calls += 1
            vector = np.zeros(6, dtype=dtype)
            vector[: min(3, nc)] = force[: min(3, nc)]
            data.f = type(data.f)(vector)
            data.fext = type(data.fext)(vector)

    return Probe()


class ImplicitConstraintsBindingTest(unittest.TestCase):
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

    def scalar_cases(self):
        yield crocoddyl, np.float64, self.state64
        if PINOCCHIO_FLOAT32_AVAILABLE:
            yield crocoddyl_float32, np.float32, self.state32

    @staticmethod
    def make_contact(module, dtype, state, mask):
        return module.ContactModel(
            state,
            1,
            state.pinocchio.frames[1].placement,
            pinocchio.LOCAL,
            state.nv,
            np.zeros(2, dtype=dtype),
            mask,
        )

    def test_python_constraint_dispatch(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                probe = make_probe(module, state, dtype, 3, state.nv)
                pin_data = state.pinocchio.createData()
                manager = module.ImplicitConstraintModelMultiple(state)
                manager.addConstraint("probe", probe)
                data = manager.createData(pin_data)
                x = np.asarray(state.zero(), dtype=dtype)
                manager.calc(data, x)
                manager.calcDiff(data, x)
                manager.updateForce(data, np.arange(1, 4, dtype=dtype))

                self.assertEqual(
                    (probe.calc_calls, probe.diff_calls, probe.force_calls), (1, 1, 1)
                )
                np.testing.assert_array_equal(data.Jc, np.full((3, state.nv), 2))
                np.testing.assert_array_equal(data.da0_dx, np.full((3, state.ndx), 3))
                np.testing.assert_array_equal(data.dv0_dq, np.full((3, state.nv), 4))
                item = manager.constraints["probe"]
                self.assertIs(item.constraint, probe)
                with self.assertRaises(AttributeError):
                    item.active = False
                manager.changeConstraintStatus("probe", False)
                self.assertFalse(item.active)
                with self.assertRaises(crocoddyl.Exception):
                    manager.addConstraint("null", None)

    def test_contact_and_loop_mask_conversion(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                pin_data = state.pinocchio.createData()
                contact_mask = [True, True, True, False, False, False]
                contact = self.make_contact(module, dtype, state, contact_mask)
                self.assertEqual(contact.mask, contact_mask)
                self.assertEqual(contact.nc, 3)
                self.assertIsInstance(contact.createData(pin_data), module.ContactData)
                with self.assertRaises(crocoddyl.Exception):
                    self.make_contact(module, dtype, state, [True, False])

                loop_mask = (True, False, True, False, True, False)
                loop = module.KinematicLoopModel(
                    state,
                    1,
                    state.pinocchio.jointPlacements[1],
                    2,
                    state.pinocchio.jointPlacements[2],
                    pinocchio.LOCAL,
                    state.nv,
                    np.zeros(2, dtype=dtype),
                    loop_mask,
                )
                self.assertEqual(loop.mask, list(loop_mask))
                self.assertEqual(loop.nc, 3)
                loop_data = loop.createData(pin_data)
                self.assertIsInstance(loop_data, module.KinematicLoopData)
                self.assertIsInstance(copy.copy(loop_data), module.KinematicLoopData)
                if PINOCCHIO_FLOAT32_AVAILABLE:
                    cast_dtype = (
                        crocoddyl.DType.Float32
                        if module is crocoddyl
                        else crocoddyl.DType.Float64
                    )
                    self.assertEqual(loop.cast(cast_dtype).mask, list(loop_mask))

    def test_contact_force_with_implicit_collector(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                contact = self.make_contact(module, dtype, state, [True] * 6)
                manager = module.ImplicitConstraintModelMultiple(state)
                manager.addConstraint("contact", contact)
                pin_data = state.pinocchio.createData()
                manager_data = manager.createData(pin_data)
                forces = np.arange(1, 7, dtype=dtype)
                dfx = np.arange(6 * state.ndx, dtype=dtype).reshape(6, state.ndx)
                dfu = np.full((6, state.nv), 2, dtype=dtype)
                manager.updateForce(manager_data, forces)
                manager.updateForceDiff(manager_data, dfx, dfu)

                shared = module.DataCollectorImplicitConstraint(manager_data)
                zero_force = type(manager_data.constraints["contact"].f).Zero()
                residual = module.ResidualModelContactForce(state, 1, zero_force, 6)
                data = residual.createData(shared)
                x = np.asarray(state.zero(), dtype=dtype)
                u = np.zeros(state.nv, dtype=dtype)
                residual.calc(data, x, u)
                residual.calcDiff(data, x, u)
                np.testing.assert_array_equal(data.r, forces)
                np.testing.assert_array_equal(data.Rx, dfx)
                np.testing.assert_array_equal(data.Ru, dfu)

    def test_collector_and_manager_copy_ownership(self):
        for module, dtype, state in self.scalar_cases():
            with self.subTest(module=module.__name__):
                contact = self.make_contact(module, dtype, state, [True] * 6)
                manager = module.ImplicitConstraintModelMultiple(state)
                manager.addConstraint("contact", contact)
                pin_data = state.pinocchio.createData()
                data = manager.createData(pin_data)
                actuation_model = module.ActuationModelMultibody(state)
                actuation = actuation_model.createData()
                joint = module.JointDataAbstract(
                    state, actuation_model, actuation_model.nu
                )
                params = module.ParamsDataAbstract(1, 1)
                collector = (
                    module.DataCollectorJointActMultibodyInImplicitConstraintParams(
                        pin_data, actuation, joint, data, params
                    )
                )
                copied_collector = copy.copy(collector)
                self.assertIs(copied_collector.constraints, data)
                self.assertIs(copied_collector.actuation, actuation)
                self.assertIs(copied_collector.joint, joint)
                self.assertIs(copied_collector.params, params)

                copied_manager = copy.copy(manager)
                copied_manager.changeConstraintStatus("contact", False)
                self.assertFalse(copied_manager.constraints["contact"].active)
                self.assertTrue(manager.constraints["contact"].active)
                self.assertIs(copied_manager.constraints["contact"].constraint, contact)

                copied_data = copy.copy(data)
                marker = np.full((6, state.nv), 7, dtype=dtype)
                data.constraints["contact"].Jc = marker
                np.testing.assert_array_equal(
                    copied_data.constraints["contact"].Jc, marker
                )


if __name__ == "__main__":
    unittest.main()
