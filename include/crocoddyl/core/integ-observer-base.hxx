///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <limits>

#include "crocoddyl/core/integ-observer-base.hpp"

namespace crocoddyl {

template <typename Scalar>
IntegratedObserverModelAbstractTpl<Scalar>::IntegratedObserverModelAbstractTpl(
    std::shared_ptr<DynamicsModelAbstract> dynamics,
    std::shared_ptr<CostModelSum> costs,
    std::shared_ptr<ConstraintModelManager> constraints, const Scalar time_step)
    : Base(dynamics != nullptr ? dynamics->get_state() : nullptr, 0,
           dynamics != nullptr
               ? dynamics->get_state()->get_ndx() + dynamics->get_nu()
               : 0,
           /*nr=*/0,
           dynamics != nullptr
               ? dynamics->get_ng() +
                     (constraints != nullptr ? constraints->get_ng() : 0)
               : 0,
           dynamics != nullptr
               ? dynamics->get_nh() +
                     (constraints != nullptr ? constraints->get_nh() : 0)
               : 0,
           constraints != nullptr ? constraints->get_ng_T() : 0,
           constraints != nullptr ? constraints->get_nh_T() : 0,
           dynamics != nullptr ? dynamics->get_np() : 0),
      dynamics_(dynamics),
      costs_(costs),
      constraints_(constraints),
      params_(nullptr),
      time_step_(time_step),
      time_step2_(time_step * time_step),
      u_zero_(dynamics != nullptr ? VectorXs::Zero(dynamics->get_nu())
                                  : VectorXs()) {
  if (dynamics_ == nullptr) {
    throw_pretty("Invalid argument: dynamics is null");
  }
  if (costs_ == nullptr) {
    throw_pretty("Invalid argument: costs is null");
  }
  if (time_step_ < Scalar(0.)) {
    throw_pretty("Invalid argument: time_step has to be positive");
  }
  if (dynamics_->get_dyn_type() == DynamicsType::DiscreteTime) {
    throw_pretty(
        "Invalid argument: this is not a time-continuous dynamics "
        "(time-discrete dynamics should be incorporated using a "
        "discretized observer model)");
  }

  Base::ntau_ = static_cast<std::size_t>(dynamics_->get_tau_meas().size());
  Base::tau_meas_ = VectorXs::Zero(Base::ntau_);

  if (costs_->get_state()->get_nx() != state_->get_nx() ||
      costs_->get_state()->get_ndx() != state_->get_ndx()) {
    throw_pretty("Invalid argument: costs has an incompatible state");
  }
  if (costs_->get_nu() != nu_) {
    throw_pretty(
        "Invalid argument: costs doesn't have the observer control "
        "dimension (it should be " +
        std::to_string(nu_) + ")");
  }
  if (constraints_ != nullptr) {
    if (constraints_->get_state()->get_nx() != state_->get_nx() ||
        constraints_->get_state()->get_ndx() != state_->get_ndx()) {
      throw_pretty("Invalid argument: constraints has an incompatible state");
    }
    if (constraints_->get_nu() != nu_) {
      throw_pretty(
          "Invalid argument: constraints doesn't have the observer control "
          "dimension (it should be " +
          std::to_string(nu_) + ")");
    }
  }

  Base::set_u_lb(
      VectorXs::Constant(nu_, -std::numeric_limits<Scalar>::infinity()));
  Base::set_u_ub(
      VectorXs::Constant(nu_, std::numeric_limits<Scalar>::infinity()));
  const std::size_t ng_c = constraints_ != nullptr ? constraints_->get_ng() : 0;
  g_lb_live_.resize(dynamics_->get_ng() + ng_c);
  g_ub_live_.resize(dynamics_->get_ng() + ng_c);
  refresh_constraint_bounds();
  Base::set_g_lb(g_lb_live_);
  Base::set_g_ub(g_ub_live_);
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::set_params(
    const std::shared_ptr<ActionDataAbstract>& data,
    std::shared_ptr<ParameterManager> params) {
  if (params == nullptr) {
    throw_pretty("Invalid argument: params is null");
  }
  if (params->get_state()->get_nx() != state_->get_nx() ||
      params->get_state()->get_ndx() != state_->get_ndx()) {
    throw_pretty("Invalid argument: params has an incompatible state");
  }
  const std::shared_ptr<Data> d = cast_data(data);
  params_ = params;
  np_ = params_->get_np();
  if (constraints_ != nullptr && constraints_->get_np() != 0 &&
      constraints_->get_np() != np_) {
    throw_pretty(
        "Invalid argument: constraints parameter dimension does not match "
        "integrated observer parameter dimension");
  }
  d->resize(this);
  dynamics_->set_params(d->dynamics, params);
  d->costs = costs_->createData(d->dynamics->shared);
  if (constraints_ != nullptr) {
    d->constraints = constraints_->createData(d->dynamics->shared);
  } else {
    d->constraints.reset();
  }
  update_p(data, params_->zero());
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::update_p(
    const std::shared_ptr<ActionDataAbstract>& data,
    const Eigen::Ref<const VectorXs>& p) {
  if (params_ == nullptr) {
    throw_pretty("Invalid call: integrated observer parameters are not set");
  }
  const std::shared_ptr<Data> d = cast_data(data);
  dynamics_->update_p(d->dynamics, p);
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::update_tau(
    const Eigen::Ref<const VectorXs>& tau_meas) {
  Base::update_tau(tau_meas);
  dynamics_->update_tau(tau_meas_);
}

template <typename Scalar>
std::shared_ptr<ActionDataAbstractTpl<Scalar> >
IntegratedObserverModelAbstractTpl<Scalar>::createData() {
  return createData(std::shared_ptr<ParameterDataManager>());
}

template <typename Scalar>
std::shared_ptr<ActionDataAbstractTpl<Scalar> >
IntegratedObserverModelAbstractTpl<Scalar>::createData(
    const std::shared_ptr<ParameterDataManager>& params_data) {
  return std::allocate_shared<Data>(Eigen::aligned_allocator<Data>(), this,
                                    params_data);
}

template <typename Scalar>
bool IntegratedObserverModelAbstractTpl<Scalar>::checkData(
    const std::shared_ptr<ActionDataAbstract>& data) {
  return std::dynamic_pointer_cast<Data>(data) != nullptr;
}

template <typename Scalar>
std::size_t IntegratedObserverModelAbstractTpl<Scalar>::get_ng() const {
  return dynamics_->get_ng() +
         (constraints_ != nullptr ? constraints_->get_ng() : 0);
}

template <typename Scalar>
std::size_t IntegratedObserverModelAbstractTpl<Scalar>::get_nh() const {
  return dynamics_->get_nh() +
         (constraints_ != nullptr ? constraints_->get_nh() : 0);
}

template <typename Scalar>
std::size_t IntegratedObserverModelAbstractTpl<Scalar>::get_ng_T() const {
  return constraints_ != nullptr ? constraints_->get_ng_T() : 0;
}

template <typename Scalar>
std::size_t IntegratedObserverModelAbstractTpl<Scalar>::get_nh_T() const {
  return constraints_ != nullptr ? constraints_->get_nh_T() : 0;
}

template <typename Scalar>
const typename MathBaseTpl<Scalar>::VectorXs&
IntegratedObserverModelAbstractTpl<Scalar>::get_g_lb() const {
  refresh_constraint_bounds();
  return g_lb_live_;
}

template <typename Scalar>
const typename MathBaseTpl<Scalar>::VectorXs&
IntegratedObserverModelAbstractTpl<Scalar>::get_g_ub() const {
  refresh_constraint_bounds();
  return g_ub_live_;
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::refresh_constraint_bounds()
    const {
  const std::size_t ng_d = dynamics_->get_ng();
  const std::size_t ng_c = constraints_ != nullptr ? constraints_->get_ng() : 0;
  const std::size_t ng_T =
      constraints_ != nullptr ? constraints_->get_ng_T() : 0;
  const std::size_t ng_max = std::max(ng_d + ng_c, ng_T);
  const Scalar inf = std::numeric_limits<Scalar>::infinity();
  g_lb_live_.setConstant(ng_max, -inf);
  g_ub_live_.setConstant(ng_max, inf);
  if (ng_d != 0) {
    g_ub_live_.head(ng_d).setZero();
  }
  if (constraints_ != nullptr && ng_c != 0) {
    g_lb_live_.segment(ng_d, ng_c) = constraints_->get_lb().head(ng_c);
    g_ub_live_.segment(ng_d, ng_c) = constraints_->get_ub().head(ng_c);
  }
}

template <typename Scalar>
const std::shared_ptr<DynamicsModelAbstractTpl<Scalar> >&
IntegratedObserverModelAbstractTpl<Scalar>::get_dynamics() const {
  return dynamics_;
}

template <typename Scalar>
const std::shared_ptr<CostModelSumTpl<Scalar> >&
IntegratedObserverModelAbstractTpl<Scalar>::get_costs() const {
  return costs_;
}

template <typename Scalar>
const std::shared_ptr<ConstraintModelManagerTpl<Scalar> >&
IntegratedObserverModelAbstractTpl<Scalar>::get_constraints() const {
  return constraints_;
}

template <typename Scalar>
const std::shared_ptr<ParameterManagerTpl<Scalar> >&
IntegratedObserverModelAbstractTpl<Scalar>::get_params() const {
  return params_;
}

template <typename Scalar>
const Scalar IntegratedObserverModelAbstractTpl<Scalar>::get_dt() const {
  return time_step_;
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::set_dt(const Scalar dt) {
  if (dt < Scalar(0.)) {
    throw_pretty("Invalid argument: dt has to be positive");
  }
  time_step_ = dt;
  time_step2_ = dt * dt;
}

template <typename Scalar>
void IntegratedObserverModelAbstractTpl<Scalar>::print(std::ostream& os) const {
  os << "IntegratedObserverModelAbstract {dt=" << time_step_ << ", nu=" << nu_
     << ", ntau=" << Base::get_ntau() << ", np=" << np_ << "}";
}

template <typename Scalar>
std::shared_ptr<typename IntegratedObserverModelAbstractTpl<Scalar>::Data>
IntegratedObserverModelAbstractTpl<Scalar>::cast_data(
    const std::shared_ptr<ActionDataAbstract>& data) const {
  const std::shared_ptr<Data> d = std::dynamic_pointer_cast<Data>(data);
  if (d == nullptr) {
    throw_pretty("Invalid argument: data is not an integrated observer data");
  }
  return d;
}

template <typename Scalar>
template <template <typename _TmpScalar> class Model>
IntegratedObserverDataAbstractTpl<Scalar>::IntegratedObserverDataAbstractTpl(
    Model<Scalar>* const model,
    const std::shared_ptr<ParameterDataManager>& params_data)
    : Base(model),
      dynamics(params_data != nullptr
                   ? model->get_dynamics()->createData(params_data)
                   : model->get_dynamics()->createData()),
      costs(nullptr),
      constraints(nullptr),
      dx(model->get_state()->get_ndx()) {
  model->get_dynamics()->allocateNoiseProjectionData(*dynamics);
  costs = model->get_costs()->createData(dynamics->shared);
  if (model->get_constraints() != nullptr) {
    constraints = model->get_constraints()->createData(dynamics->shared);
  }
  setZero();
}

}  // namespace crocoddyl
