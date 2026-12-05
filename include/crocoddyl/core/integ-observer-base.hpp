///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_CORE_INTEG_OBSERVER_BASE_HPP_
#define CROCODDYL_CORE_INTEG_OBSERVER_BASE_HPP_

#include "crocoddyl/core/constraints/constraint-manager.hpp"
#include "crocoddyl/core/costs/cost-sum.hpp"
#include "crocoddyl/core/data/observer.hpp"
#include "crocoddyl/core/dynamics-base.hpp"
#include "crocoddyl/core/observer-base.hpp"
#include "crocoddyl/core/params/parameter-manager.hpp"

namespace crocoddyl {

/**
 * @brief Abstract class for integrated observer models
 *
 * This class composes continuous-time second-order dynamics with observer
 * costs and optional observer constraints. It provides the shared-memory
 * utilities used by concrete observer integrators.
 */
template <typename _Scalar>
class IntegratedObserverModelAbstractTpl
    : public ObserverModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef ObserverModelAbstractTpl<Scalar> Base;
  typedef IntegratedObserverDataAbstractTpl<Scalar> Data;
  typedef ActionDataAbstractTpl<Scalar> ActionDataAbstract;
  typedef ObserverDataAbstractTpl<Scalar> ObserverDataAbstract;
  typedef DynamicsModelAbstractTpl<Scalar> DynamicsModelAbstract;
  typedef DynamicsDataAbstractTpl<Scalar> DynamicsDataAbstract;
  typedef CostModelSumTpl<Scalar> CostModelSum;
  typedef CostDataSumTpl<Scalar> CostDataSum;
  typedef ConstraintModelManagerTpl<Scalar> ConstraintModelManager;
  typedef ConstraintDataManagerTpl<Scalar> ConstraintDataManager;
  typedef ParameterDataManagerTpl<Scalar> ParameterDataManager;
  typedef ParameterManagerTpl<Scalar> ParameterManager;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  IntegratedObserverModelAbstractTpl(
      std::shared_ptr<DynamicsModelAbstract> dynamics,
      std::shared_ptr<CostModelSum> costs,
      std::shared_ptr<ConstraintModelManager> constraints = nullptr,
      const Scalar time_step = Scalar(1e-3));
  ~IntegratedObserverModelAbstractTpl() override = default;

  using Base::createData;

  void set_params(const std::shared_ptr<ActionDataAbstract>& data,
                  std::shared_ptr<ParameterManager> params) override;

  virtual void update_p(const std::shared_ptr<ActionDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& p) override;

  virtual void update_tau(const Eigen::Ref<const VectorXs>& tau_meas) override;

  virtual std::shared_ptr<ActionDataAbstract> createData() override;
  virtual std::shared_ptr<ActionDataAbstract> createData(
      const std::shared_ptr<ParameterDataManager>& params_data) override;

  virtual bool checkData(
      const std::shared_ptr<ActionDataAbstract>& data) override;

  virtual std::size_t get_ng() const override;

  virtual std::size_t get_nh() const override;

  virtual std::size_t get_ng_T() const override;

  virtual std::size_t get_nh_T() const override;

  virtual const VectorXs& get_g_lb() const override;

  virtual const VectorXs& get_g_ub() const override;

  const std::shared_ptr<DynamicsModelAbstract>& get_dynamics() const;

  const std::shared_ptr<CostModelSum>& get_costs() const;

  const std::shared_ptr<ConstraintModelManager>& get_constraints() const;

  const std::shared_ptr<ParameterManager>& get_params() const;

  const Scalar get_dt() const;

  void set_dt(const Scalar dt);

  virtual void print(std::ostream& os) const override;

 protected:
  using Base::ng_;
  using Base::ng_T_;
  using Base::nh_;
  using Base::nh_T_;
  using Base::np_;
  using Base::nr_;
  using Base::nu_;
  using Base::state_;
  using Base::tau_meas_;
  using Base::u_lb_;
  using Base::u_ub_;

  std::shared_ptr<Data> cast_data(
      const std::shared_ptr<ActionDataAbstract>& data) const;

  void refresh_constraint_bounds() const;

  std::shared_ptr<DynamicsModelAbstract> dynamics_;
  std::shared_ptr<CostModelSum> costs_;
  std::shared_ptr<ConstraintModelManager> constraints_;
  std::shared_ptr<ParameterManager> params_;
  Scalar time_step_;
  Scalar time_step2_;
  VectorXs u_zero_;
  mutable VectorXs g_lb_live_;
  mutable VectorXs g_ub_live_;
};

template <typename _Scalar>
struct IntegratedObserverDataAbstractTpl
    : public ObserverDataAbstractTpl<_Scalar> {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef ObserverDataAbstractTpl<Scalar> Base;
  typedef DynamicsDataAbstractTpl<Scalar> DynamicsDataAbstract;
  typedef CostDataSumTpl<Scalar> CostDataSum;
  typedef ConstraintDataManagerTpl<Scalar> ConstraintDataManager;
  typedef DataCollectorObserverTpl<Scalar> DataCollectorObserver;
  typedef ParameterDataManagerTpl<Scalar> ParameterDataManager;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  template <template <typename Scalar> class Model>
  explicit IntegratedObserverDataAbstractTpl(
      Model<Scalar>* const model,
      const std::shared_ptr<ParameterDataManager>& params_data =
          std::shared_ptr<ParameterDataManager>());
  ~IntegratedObserverDataAbstractTpl() override = default;

  template <class Model>
  void resize(Model* const model, const bool running_node = true) {
    Base::resize(model, running_node);
    dx.resize(model->get_state()->get_ndx());
    setZero();
  }

  virtual void setZero() override {
    Base::setZero();
    dx.setZero();
    dynamics->projection->setZero();
  }

  std::shared_ptr<DynamicsDataAbstract> dynamics;
  std::shared_ptr<CostDataSum> costs;
  std::shared_ptr<ConstraintDataManager> constraints;
  VectorXs dx;
};

}  // namespace crocoddyl

#include "crocoddyl/core/integ-observer-base.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(
    crocoddyl::IntegratedObserverModelAbstractTpl)
CROCODDYL_DECLARE_EXTERN_TEMPLATE_STRUCT(
    crocoddyl::IntegratedObserverDataAbstractTpl)

#endif  // CROCODDYL_CORE_INTEG_OBSERVER_BASE_HPP_
