###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

import copy
import importlib
import unittest

import numpy as np
import pinocchio

try:
    importlib.import_module("pinocchio.float32")

    PINOCCHIO_FLOAT32_AVAILABLE = True
except ModuleNotFoundError:
    PINOCCHIO_FLOAT32_AVAILABLE = False

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

SCALAR_CASES = ((crocoddyl, np.float64), (crocoddyl_float32, np.float32))


class TimeParameterizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())

    def test_integrator_time_properties_and_copy(self):
        for module, _ in SCALAR_CASES:
            with self.subTest(module=module.__name__):
                time = module.IntegratorTime(0.02, True)
                self.assertTrue(time.timeopt)
                time.timeStep = 0.2
                self.assertAlmostEqual(time.timeStep2, 0.04, places=6)
                with self.assertRaises(AttributeError):
                    time.timeStep2 = 1.0

                copied = copy.copy(time)
                copied.timeStep = 0.3
                self.assertAlmostEqual(time.timeStep, 0.2, places=6)
                self.assertAlmostEqual(copied.timeStep2, 0.09, places=6)

    def test_integrator_time_cast_type(self):
        time = crocoddyl.IntegratorTime(0.3, True)
        self.assertIsInstance(
            time.cast(crocoddyl.DType.Float32), crocoddyl_float32.IntegratorTime
        )

    def test_time_parameter_payload_and_shared_time(self):
        cases = [(crocoddyl, np.float64, self.state)]
        if PINOCCHIO_FLOAT32_AVAILABLE:
            cases.append(
                (
                    crocoddyl_float32,
                    np.float32,
                    self.state.cast(crocoddyl.DType.Float32),
                )
            )
        for module, dtype, state in cases:
            with self.subTest(module=module.__name__):
                time = module.IntegratorTime(0.02, True)
                model = module.IntegratorTimeoptParams(state, time)
                self.assertIs(model.integrator_time, time)
                manager = module.ParameterManager(state)
                manager.addParam("time", model)
                payload = manager.createData()
                data = payload.action_params["time"]
                self.assertIsInstance(data, module.IntegratorTimeoptParamsData)

                p = np.array([np.log(0.03)], dtype=dtype)
                manager.update(payload, p)
                np.testing.assert_array_equal(data.p, p)
                self.assertAlmostEqual(time.timeStep, 0.03, places=5)
                self.assertAlmostEqual(data.dt, 0.03, places=5)
                self.assertAlmostEqual(data.dt_dp, 0.03, places=5)
                data.dt_dp = 0.04
                self.assertAlmostEqual(
                    payload.action_params["time"].dt_dp, 0.04, places=5
                )

    @unittest.skipUnless(
        PINOCCHIO_FLOAT32_AVAILABLE, "pinocchio.float32 is not available"
    )
    def test_time_parameter_cast_type(self):
        model = crocoddyl.IntegratorTimeoptParams(
            self.state, crocoddyl.IntegratorTime(0.02, True)
        )
        casted = model.cast(crocoddyl.DType.Float32)
        self.assertIsInstance(casted, crocoddyl_float32.IntegratorTimeoptParams)
        self.assertIsNot(casted.integrator_time, model.integrator_time)


if __name__ == "__main__":
    unittest.main()
