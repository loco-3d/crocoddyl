###############################################################################
# BSD 3-Clause License
#
# Copyright (C) 2026, Heriot-Watt University
# Copyright note valid unless otherwise stated in individual files.
# All rights reserved.
###############################################################################

from importlib import import_module

import numpy as np
import pinocchio

import crocoddyl
import crocoddyl.float32 as crocoddyl_float32

try:
    import_module("pinocchio.float32")
except ModuleNotFoundError:
    PINOCCHIO_FLOAT32_AVAILABLE = False
else:
    PINOCCHIO_FLOAT32_AVAILABLE = True


def sample_manipulator_cases():
    """Return states, scalar types, and cast destinations for the sample arm."""
    state = crocoddyl.StateMultibody(pinocchio.buildSampleModelManipulator())
    if not PINOCCHIO_FLOAT32_AVAILABLE:
        return [(crocoddyl, np.float64, state, crocoddyl.DType.Float64)]
    return [
        (crocoddyl, np.float64, state, crocoddyl.DType.Float32),
        (
            crocoddyl_float32,
            np.float32,
            state.cast(crocoddyl.DType.Float32),
            crocoddyl.DType.Float64,
        ),
    ]


def assert_constraint_dimensions(model, reference):
    for name in ("ng", "nh", "ng_T", "nh_T"):
        expected = getattr(reference, name)
        getter = f"get_{name}"
        np.testing.assert_equal(getattr(model, name), expected, err_msg=name)
        np.testing.assert_equal(getattr(model, getter)(), expected, err_msg=getter)
