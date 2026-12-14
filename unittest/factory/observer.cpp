///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#include "observer.hpp"

#include "crocoddyl/core/constraints/residual.hpp"
#include "crocoddyl/core/costs/residual.hpp"
#include "crocoddyl/core/observer/discretized.hpp"
#include "crocoddyl/core/observer/euler.hpp"
#include "crocoddyl/core/observer/rk.hpp"
#include "crocoddyl/core/residuals/control.hpp"
#include "crocoddyl/core/residuals/parameters.hpp"
#include "crocoddyl/multibody/actuations/multibody.hpp"
#include "crocoddyl/multibody/dynamics/constrained-forward.hpp"
#include "crocoddyl/multibody/dynamics/impulse-forward.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "crocoddyl/multibody/params/exp-eigenvalue.hpp"
#include "crocoddyl/multibody/params/inertial.hpp"
#include "crocoddyl/multibody/params/log-cholesky.hpp"
#include "crocoddyl/multibody/residuals/state.hpp"
#include "state.hpp"

namespace crocoddyl {
namespace unittest {

std::shared_ptr<IntegratedObserverModelAbstract> ObserverModelFactory::create(
    const IntegratorTypes::Type type) const {
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto dynamics = create_free_dynamics(
      state, std::make_shared<ActuationModelMultibody>(state));
  const auto costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu());
  return create(type, dynamics, costs);
}

std::shared_ptr<IntegratedObserverModelAbstract> ObserverModelFactory::create(
    const IntegratorTypes::Type type,
    const std::shared_ptr<DynamicsModelAbstract>& dynamics,
    const std::shared_ptr<CostModelSum>& costs,
    const std::shared_ptr<ConstraintModelManager>& constraints,
    const double dt) const {
  switch (type) {
    case IntegratorTypes::IntegratorEuler:
      return std::make_shared<IntegratedObserverModelEuler>(dynamics, costs,
                                                            constraints, dt);
    case IntegratorTypes::IntegratorRK2:
      return std::make_shared<IntegratedObserverModelRK>(
          dynamics, costs, constraints, dt, RKType::two);
    case IntegratorTypes::IntegratorRK3:
      return std::make_shared<IntegratedObserverModelRK>(
          dynamics, costs, constraints, dt, RKType::three);
    case IntegratorTypes::IntegratorRK4:
      return std::make_shared<IntegratedObserverModelRK>(
          dynamics, costs, constraints, dt, RKType::four);
    default:
      throw_pretty(__FILE__ ": Wrong IntegratorTypes::Type given");
  }
}

ObserverModelFactoryResult<IntegratedObserverModelAbstract>
ObserverModelFactory::create_parameterized(
    const IntegratorTypes::Type type,
    const bool with_parameter_constraints) const {
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto dynamics = create_free_dynamics(
      state, std::make_shared<ActuationModelMultibody>(state));
  const auto params = create_inertial_params(state);
  const std::size_t nu = state->get_ndx() + dynamics->get_nu();
  const std::size_t np = params->get_np();
  const auto costs = std::make_shared<CostModelSum>(state, nu, np);
  const auto p_residual =
      std::make_shared<ResidualModelParameters>(state, params->zero(), nu);
  std::shared_ptr<ConstraintModelManager> constraints;
  if (with_parameter_constraints) {
    constraints = std::make_shared<ConstraintModelManager>(state, nu, np);
    constraints->addConstraint(
        "parameter_equality",
        std::make_shared<ConstraintModelResidual>(state, p_residual));
    constraints->addConstraint(
        "parameter_inequality",
        std::make_shared<ConstraintModelResidual>(state, p_residual,
                                                  -Eigen::VectorXd::Ones(np),
                                                  Eigen::VectorXd::Ones(np)));
  } else {
    costs->addCost("xReg",
                   std::make_shared<CostModelResidual>(
                       state, std::make_shared<ResidualModelState>(
                                  state, state->zero(), nu)),
                   1.);
    costs->addCost(
        "uReg",
        std::make_shared<CostModelResidual>(
            state, std::make_shared<ResidualModelControl>(state, nu)),
        1.);
    costs->addCost("pReg",
                   std::make_shared<CostModelResidual>(state, p_residual), 1.);
  }
  return {create(type, dynamics, costs, constraints), params};
}

template <typename Scalar>
ObserverModelFactoryResult<DiscretizedObserverModelTpl<Scalar>>
ObserverModelFactory::create_discretized() const {
  const auto state64 = std::static_pointer_cast<StateMultibody>(
      StateModelFactory().create(StateModelTypes::StateMultibody_TalosArm));
  const auto state =
      std::make_shared<StateMultibodyTpl<Scalar>>(state64->cast<Scalar>());
  const auto params = std::make_shared<ParameterManagerTpl<Scalar>>(state);
  params->addParam(
      "inertia",
      std::make_shared<MultibodyInertialParamsTpl<Scalar>>(
          state, std::make_shared<ExpEigenValueParametrizationTpl<Scalar>>(),
          std::vector<std::string>{state->get_pinocchio()->names[1]}));
  const std::size_t np = params->get_np();
  const auto constraints =
      std::make_shared<ImplicitConstraintModelMultipleTpl<Scalar>>(state, 0);
  const auto dynamics =
      std::make_shared<DynamicsModelImpulseForwardTpl<Scalar>>(state,
                                                               constraints, np);
  const auto costs =
      std::make_shared<CostModelSumTpl<Scalar>>(state, state->get_ndx(), np);
  return {
      std::make_shared<DiscretizedObserverModelTpl<Scalar>>(dynamics, costs, 0),
      params};
}

template ObserverModelFactoryResult<DiscretizedObserverModelTpl<double>>
ObserverModelFactory::create_discretized<double>() const;
template ObserverModelFactoryResult<DiscretizedObserverModelTpl<float>>
ObserverModelFactory::create_discretized<float>() const;

std::shared_ptr<ParameterManager> ObserverModelFactory::create_inertial_params(
    const std::shared_ptr<StateMultibody>& state) const {
  const auto parametrization = std::make_shared<LogCholeskyParametrization>();
  const auto& model = state->get_pinocchio();
  Eigen::VectorXd p(10);
  p << 0.2, -0.1, 0.15, -0.2, 0.1, -0.25, 0.3, 0.05, -0.08, 0.12;
  Eigen::VectorXd psi(10);
  parametrization->fromParametrization(parametrization->createData(), psi, p);
  model->inertias[1] = pinocchio::Inertia::FromDynamicParameters(psi);

  const auto params = std::make_shared<ParameterManager>(state);
  params->addParam("inertia", std::make_shared<MultibodyInertialParams>(
                                  state, parametrization,
                                  std::vector<std::string>{model->names[1]}));
  return params;
}

std::shared_ptr<DynamicsModelConstrainedForward>
ObserverModelFactory::create_free_dynamics(
    const std::shared_ptr<StateMultibody>& state,
    const std::shared_ptr<ActuationModelAbstract>& actuation,
    const DynamicsType type) const {
  const auto constraints = std::make_shared<ImplicitConstraintModelMultiple>(
      state, actuation->get_nu());
  return std::make_shared<DynamicsModelConstrainedForward>(
      state, actuation, constraints, 0, type);
}

}  // namespace unittest
}  // namespace crocoddyl
