///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_OBSERVER_FACTORY_HPP_
#define CROCODDYL_OBSERVER_FACTORY_HPP_

#include "crocoddyl/core/integ-observer-base.hpp"
#include "crocoddyl/multibody/fwd.hpp"
#include "integrator.hpp"

namespace crocoddyl {
namespace unittest {

template <typename Model>
struct ObserverModelFactoryResult {
  std::shared_ptr<Model> model;
  std::shared_ptr<ParameterManagerTpl<typename Model::Scalar>> params;
};

class ObserverModelFactory {
 public:
  std::shared_ptr<IntegratedObserverModelAbstract> create(
      IntegratorTypes::Type type) const;

  std::shared_ptr<IntegratedObserverModelAbstract> create(
      IntegratorTypes::Type type,
      const std::shared_ptr<DynamicsModelAbstract>& dynamics,
      const std::shared_ptr<CostModelSum>& costs,
      const std::shared_ptr<ConstraintModelManager>& constraints = nullptr,
      double dt = 1e-3) const;

  ObserverModelFactoryResult<IntegratedObserverModelAbstract>
  create_parameterized(IntegratorTypes::Type type,
                       bool with_parameter_constraints = false) const;

  template <typename Scalar>
  ObserverModelFactoryResult<DiscretizedObserverModelTpl<Scalar>>
  create_discretized() const;

  std::shared_ptr<ParameterManager> create_inertial_params(
      const std::shared_ptr<StateMultibody>& state) const;

  std::shared_ptr<DynamicsModelConstrainedForward> create_free_dynamics(
      const std::shared_ptr<StateMultibody>& state,
      const std::shared_ptr<ActuationModelAbstract>& actuation,
      DynamicsType type = DynamicsType::ContinuousControl) const;
};

}  // namespace unittest
}  // namespace crocoddyl

#endif  // CROCODDYL_OBSERVER_FACTORY_HPP_
