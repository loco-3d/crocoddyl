import importlib
import os
import sys

import numpy as np
import pinocchio

import crocoddyl


def import_control_example(module_name):
    control_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "control")
    if control_dir not in sys.path:
        sys.path.insert(0, control_dir)

    argv = sys.argv[:]
    plot_env = os.environ.pop("CROCODDYL_PLOT", None)
    estimation_import_env = os.environ.get("CROCODDYL_ESTIMATION_IMPORT")
    os.environ["CROCODDYL_ESTIMATION_IMPORT"] = "1"
    sys.argv = [arg for arg in sys.argv if arg != "plot"]
    sys.stdout.flush()
    sys.stderr.flush()
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)
        try:
            return importlib.import_module(module_name)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)
            sys.argv = argv
            if plot_env is not None:
                os.environ["CROCODDYL_PLOT"] = plot_env
            if estimation_import_env is None:
                os.environ.pop("CROCODDYL_ESTIMATION_IMPORT", None)
            else:
                os.environ["CROCODDYL_ESTIMATION_IMPORT"] = estimation_import_env


def create_friction_actuation(state, friction_parameters, friction_type):
    model = state.pinocchio
    root_joint_id = (
        model.getJointId("root_joint") if model.existJointName("root_joint") else 0
    )
    friction_joint_ids = []
    joint_dynamics = []
    for jid in range(1, model.njoints):
        if jid == root_joint_id:
            continue
        joint = model.joints[jid]
        if jid > root_joint_id and joint.nv == 1:
            friction_joint_ids.append(jid)
            joint_dynamics.append(
                crocoddyl.JointDynamicsModelFriction(
                    jid, joint.nq, friction_parameters, friction_type
                )
            )
        else:
            joint_dynamics.append(
                crocoddyl.JointDynamicsModelIdentity(jid, joint.nq, joint.nv)
            )
    return crocoddyl.ActuationModelMultibody(state, joint_dynamics), friction_joint_ids


def create_inertial_parameter_vectors(
    model, parametrization, body_names, initial_scale
):
    groundtruth = np.empty(10 * len(body_names))
    initial = np.empty_like(groundtruth)
    for i, name in enumerate(body_names):
        psi = model.inertias[model.getJointId(name)].toDynamicParameters()
        s = slice(i * 10, (i + 1) * 10)
        parametrization.toParametrization(groundtruth[s], psi)
        parametrization.toParametrization(initial[s], initial_scale * psi)
    return groundtruth, initial


def copy_contact_constraints(state, source_constraints, nu):
    constraints = crocoddyl.ImplicitConstraintModelMultiple(state, nu)
    for name, item in source_constraints.constraints.todict().items():
        constraint = item.constraint
        if not isinstance(constraint, crocoddyl.ContactModel):
            raise TypeError(f"Unsupported implicit constraint type for {name}.")
        constraints.addConstraint(
            name,
            crocoddyl.ContactModel(
                state,
                constraint.id,
                constraint.reference,
                constraint.type,
                nu,
                constraint.gains,
                constraint.mask,
            ),
            item.active,
        )
    return constraints


def create_gait_observation_cost(state, xref, nu, nparams, fwddyn, initial_p=None):
    """Build a tracking cost, adding running regularization when given a prior."""
    costs = crocoddyl.CostModelSum(state, nu, nparams)
    if initial_p is not None:
        p_residual = crocoddyl.ResidualModelParameters(state, initial_p, nu)
        costs.addCost("pReg", crocoddyl.CostModelResidual(state, p_residual), 1e-4)

        w_residual = crocoddyl.ResidualModelControl(state, nu)
        if fwddyn:
            w_cost = crocoddyl.CostModelResidual(state, w_residual)
        else:
            # Inverse dynamics appends dynamics commands after the process noise.
            w_weights = np.zeros(nu)
            w_weights[: state.ndx] = 1.0
            w_activation = crocoddyl.ActivationModelWeightedQuad(w_weights)
            w_cost = crocoddyl.CostModelResidual(state, w_activation, w_residual)
        costs.addCost("wReg", w_cost, 1e2)

    # Track joint positions, base angular velocity, and joint velocities.
    njoint = state.nv - 6
    x_weights = np.array(
        [0.0] * 6 + [1.0] * njoint + [0.0] * 3 + [1.0] * 3 + [0.1] * njoint
    )
    x_activation = crocoddyl.ActivationModelWeightedQuad(x_weights)
    x_residual = crocoddyl.ResidualModelState(state, xref, nu)
    costs.addCost(
        "xObs", crocoddyl.CostModelResidual(state, x_activation, x_residual), 1e1
    )
    return costs


def create_total_mass_parameter_constraint(state, mass_ref, nparams, nu):
    constraints = crocoddyl.ConstraintModelManager(state, nu, nparams)
    mass_residual = crocoddyl.ResidualModelTotalMass(
        state, mass_ref, nu, nparams, "inertial"
    )
    constraints.addConstraint(
        "total_mass",
        crocoddyl.ConstraintModelResidual(state, mass_residual),
    )
    return constraints


def parameter_constraint_violations(problem, state, p_vectors):
    """Apply the supplied phase parameters and report the largest violations."""
    x0 = state.zero()
    max_eq = 0.0
    max_ineq = 0.0
    for phase_idx, (phase_model, phase_data) in enumerate(
        zip(problem.paramsModel, problem.paramsData)
    ):
        manager = phase_model.constraints
        data = phase_data.constraints
        if manager is None or data is None:
            continue
        if phase_idx < len(p_vectors):
            problem.update_p(np.asarray(p_vectors[phase_idx]), phase_idx=phase_idx)
        u0 = np.zeros(int(manager.nu))
        phase_model.calc(phase_data, x0, u0)

        h = np.asarray(data.h)
        if h.size:
            max_eq = max(max_eq, float(np.max(np.abs(h))))

        g = np.asarray(data.g)
        if g.size:
            lower = np.asarray(manager.g_lb)
            upper = np.asarray(manager.g_ub)
            lower_violation = np.maximum(lower - g, 0.0)
            upper_violation = np.maximum(g - upper, 0.0)
            max_ineq = max(
                max_ineq,
                float(np.max(np.maximum(lower_violation, upper_violation))),
            )
    return max_eq, max_ineq


def create_gait_observer_model(
    control_model, state, actuation, xref, nparams, fwddyn, initial_p=None
):
    """Build a running observer with a prior, or a terminal observer without it."""
    source_constraints = control_model.dynamics.constraints
    is_impulse = isinstance(
        control_model.dynamics, crocoddyl.DynamicsModelImpulseForward
    )
    observer_nu = state.ndx
    if is_impulse:
        dynamics = crocoddyl.DynamicsModelImpulseForward(
            state, copy_contact_constraints(state, source_constraints, 0), nparams
        )
    else:
        if fwddyn:
            dynamics_nu = actuation.nu
            dynamics_type = crocoddyl.DynamicsModelConstrainedForward
        else:
            dynamics_nu = state.nv + source_constraints.nc
            observer_nu += dynamics_nu
            dynamics_type = crocoddyl.DynamicsModelConstrainedInverse
        dynamics = dynamics_type(
            state,
            actuation,
            copy_contact_constraints(state, source_constraints, dynamics_nu),
            nparams,
            crocoddyl.DynamicsType.ContinuousEstimation,
        )
    costs = create_gait_observation_cost(
        state, xref, observer_nu, nparams, fwddyn, initial_p
    )
    if is_impulse:
        return crocoddyl.DiscretizedObserverModel(dynamics, costs, 0)
    return crocoddyl.IntegratedObserverModelEuler(
        dynamics,
        costs,
        None,
        control_model.integrator_time.timeStep,
    )


def gait_measured_torques(control_solver, fwddyn):
    if fwddyn:
        return control_solver.us

    control_solver.problem.calc(control_solver.xs, control_solver.us)
    taus = []
    for model, data in zip(
        control_solver.problem.runningModels, control_solver.problem.runningDatas
    ):
        if isinstance(model.dynamics, crocoddyl.DynamicsModelImpulseForward):
            taus.append(np.zeros(0))
        else:
            taus.append(np.array(data.dynamics.multibody.joint.tau, copy=True))
    return taus


def create_gait_estimation_problem(
    model,
    gait,
    control_solver,
    fwddyn,
    parametrization=None,
    friction_type=crocoddyl.JointFrictionType.COULOMB_VISCOUS,
    friction_parameters=None,
    initial_inertial_scale=0.9,
    initial_friction_scale=0.7,
    enforce_total_mass_constraint=False,
):
    if enforce_total_mass_constraint and not hasattr(crocoddyl, "AStateQP"):
        raise RuntimeError(
            "The total-mass constraint requires Crocoddyl bindings with "
            "AStateQP. Rebuild or install the bindings with Odyn enabled."
        )

    estimation_model = model.copy()
    state = crocoddyl.StateMultibody(estimation_model)
    parametrization = parametrization or crocoddyl.ExpEigenValueParametrization()
    inertial_params = crocoddyl.MultibodyInertialParams(state, parametrization)
    param = inertial_params.parametrization
    body_names = inertial_params.body_names
    groundtruth_inertial_p, initial_inertial_p = create_inertial_parameter_vectors(
        estimation_model, param, body_names, initial_inertial_scale
    )

    if gait.friction_type != friction_type:
        raise ValueError(
            "The control and estimation problems must use the same friction model"
        )
    control_friction_parameters = np.asarray(gait.friction_parameters, dtype=float)
    friction_parameters = (
        np.array(control_friction_parameters, copy=True)
        if friction_parameters is None
        else np.asarray(friction_parameters, dtype=float)
    )
    if not np.array_equal(friction_parameters, control_friction_parameters):
        raise ValueError(
            "The control and estimation problems must use the same friction parameters"
        )
    actuation, joint_ids = create_friction_actuation(
        state, friction_parameters, friction_type
    )
    groundtruth_actuation_p = np.tile(friction_parameters, len(joint_ids))
    initial_friction_parameters = np.log(
        initial_friction_scale * np.exp(friction_parameters)
    )
    initial_actuation_p = np.tile(initial_friction_parameters, len(joint_ids))
    initial_p = np.concatenate([initial_actuation_p, initial_inertial_p])

    params = crocoddyl.ParameterManager(state)
    params.addParam("actuation", crocoddyl.ActuationMultibodyParams(actuation))
    params.addParam("inertial", inertial_params)
    nparams = params.np

    running_models = [
        create_gait_observer_model(
            control_model,
            state,
            actuation,
            control_solver.xs[t],
            nparams,
            fwddyn,
            initial_p=initial_p,
        )
        for t, control_model in enumerate(control_solver.problem.runningModels)
    ]
    terminal_model = create_gait_observer_model(
        control_solver.problem.terminalModel,
        state,
        actuation,
        control_solver.xs[-1],
        nparams,
        fwddyn,
    )
    parameter_constraints = None
    if enforce_total_mass_constraint:
        parameter_constraints = create_total_mass_parameter_constraint(
            state, pinocchio.computeTotalMass(model), nparams, running_models[0].nu
        )
    tau_meas = gait_measured_torques(control_solver, fwddyn)
    phase_params = crocoddyl.ParameterPhaseModel(params, parameter_constraints)
    problem = crocoddyl.ObservationProblem(
        control_solver.xs[0],
        tau_meas,
        running_models,
        terminal_model,
        phase_params,
    )
    problem.update_p(initial_p, phase_idx=0)

    return {
        "problem": problem,
        "state": state,
        "parametrization": param,
        "param_scratch": param.createData(),
        "nbodies": len(body_names),
        "joint_ids": joint_ids,
        "friction_parameters": friction_parameters,
        "friction_type": friction_type,
        "initial_p": initial_p,
        "actuation_slice": slice(0, actuation.np),
        "inertial_slice": slice(actuation.np, nparams),
        "groundtruth_actuation_p": groundtruth_actuation_p,
        "groundtruth_inertial_p": groundtruth_inertial_p,
    }


def print_inertial_estimation(parametrization, scratch, p_est, p_gt, nbodies):
    print("\nEstimated vs. ground-truth inertial parameters:")
    for i in range(nbodies):
        s = slice(i * 10, (i + 1) * 10)
        psi_est, psi_gt = np.zeros(10), np.zeros(10)
        parametrization.fromParametrization(scratch, psi_est, p_est[s])
        parametrization.fromParametrization(scratch, psi_gt, p_gt[s])
        print(f"  body {i + 1}: mass est={psi_est[0]:.4f}  gt={psi_gt[0]:.4f}")


def print_friction_estimation(state, joint_ids, friction_parameters, p_est, p_gt):
    """Report the three coefficients of the gait's Coulomb-viscous model."""
    nfriction = len(friction_parameters)
    if nfriction != 3:
        raise ValueError("Expected three Coulomb-viscous parameters per joint.")
    print("\nEstimated vs. ground-truth friction parameters:")
    for i, jid in enumerate(joint_ids):
        s = slice(i * nfriction, (i + 1) * nfriction)
        gamma_est = np.exp(p_est[s])
        gamma_gt = np.exp(p_gt[s])
        print(
            f"  {state.pinocchio.names[jid]}: "
            f"coulomb est={gamma_est[0]:.4f} gt={gamma_gt[0]:.4f}, "
            f"sharpness est={gamma_est[1]:.4f} gt={gamma_gt[1]:.4f}, "
            f"viscous est={gamma_est[2]:.4f} gt={gamma_gt[2]:.4f}"
        )
