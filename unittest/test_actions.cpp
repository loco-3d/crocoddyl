///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, LAAS-CNRS, New York University,
//                          Max Planck Gesellschaft, University of Edinburgh,
//                          INRIA, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <cmath>
#include <limits>
#include <type_traits>

#include "crocoddyl/core/actions/diff-lqr.hpp"
#include "crocoddyl/core/actions/lqr.hpp"
#include "crocoddyl/core/constraints/residual.hpp"
#include "crocoddyl/core/controls/poly-one.hpp"
#include "crocoddyl/core/costs/residual.hpp"
#include "crocoddyl/core/integrator/discretized.hpp"
#include "crocoddyl/core/integrator/euler.hpp"
#include "crocoddyl/core/integrator/rk.hpp"
#include "crocoddyl/core/numdiff/action.hpp"
#include "crocoddyl/core/numdiff/diff-action.hpp"
#include "crocoddyl/core/params/integrator-timeopt.hpp"
#include "crocoddyl/core/params/parameter-manager.hpp"
#include "crocoddyl/core/residuals/control.hpp"
#include "crocoddyl/core/states/euclidean.hpp"
#include "crocoddyl/multibody/params/exp-eigenvalue.hpp"
#include "crocoddyl/multibody/params/inertial.hpp"
#include "crocoddyl/multibody/residuals/state.hpp"
#include "factory/action.hpp"
#include "factory/control.hpp"
#include "factory/dynamics.hpp"
#include "factory/integrator.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

//----------------------------------------------------------------------------//

template <typename _Scalar>
class ActionModelParameterProbeTpl
    : public crocoddyl::ActionModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ActionModelBase,
                         ActionModelParameterProbeTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::ActionModelAbstractTpl<Scalar> Base;
  typedef crocoddyl::ActionDataAbstractTpl<Scalar> Data;
  typedef typename Base::VectorXs VectorXs;
  using Base::ng_;
  using Base::ng_T_;
  using Base::nh_;
  using Base::nh_T_;
  using Base::np_;

  ActionModelParameterProbeTpl()
      : Base(std::make_shared<crocoddyl::StateVectorTpl<Scalar>>(4), 2, 3, 0, 0,
             0, 0),
        warmstart_updates(0) {}

  ActionModelParameterProbeTpl(const std::size_t np, const std::size_t ng = 0,
                               const std::size_t nh = 0,
                               const std::size_t ng_T = 0,
                               const std::size_t nh_T = 0)
      : Base(std::make_shared<crocoddyl::StateVectorTpl<Scalar>>(4), 2, 3, ng,
             nh, ng_T, nh_T, np),
        warmstart_updates(0) {}

  void calc(const std::shared_ptr<Data>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>&) override {
    data->xnext = x;
    data->cost = Scalar(0.);
  }

  void calcDiff(const std::shared_ptr<Data>&, const Eigen::Ref<const VectorXs>&,
                const Eigen::Ref<const VectorXs>&) override {}

  void updateWarmstart(const std::shared_ptr<Data>&) override {
    ++warmstart_updates;
  }

  void set_dimensions(const std::size_t np, const std::size_t ng,
                      const std::size_t nh, const std::size_t ng_T,
                      const std::size_t nh_T) {
    np_ = np;
    ng_ = ng;
    nh_ = nh;
    ng_T_ = ng_T;
    nh_T_ = nh_T;
  }

  template <typename NewScalar>
  ActionModelParameterProbeTpl<NewScalar> cast() const {
    return ActionModelParameterProbeTpl<NewScalar>(
        this->get_np(), this->get_ng(), this->get_nh(), this->get_ng_T(),
        this->get_nh_T());
  }

  std::size_t warmstart_updates;
};

typedef ActionModelParameterProbeTpl<double> ActionModelParameterProbe;

std::shared_ptr<crocoddyl::ActionModelAbstract> create_dynamics_action_model(
    const DynamicsModelTypes::Type dynamics_type,
    const IntegratorTypes::Type integrator_type,
    const ControlTypes::Type control_type) {
  const DynamicsModelFactoryResult components =
      DynamicsModelFactory().create(dynamics_type);
  const std::shared_ptr<crocoddyl::ControlParametrizationModelAbstract>
      control =
          ControlFactory().create(control_type, components.dynamics->get_nu());
  return IntegratorFactory().create(integrator_type, components.dynamics,
                                    components.costs, components.constraints,
                                    control);
}

template <typename Scalar>
void check_action_parameter_dimensions(
    const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar>>& model,
    const std::size_t np, const std::size_t ng, const std::size_t nh) {
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar>> data =
      model->createData();
  const std::size_t ndx = model->get_state()->get_ndx();

  BOOST_CHECK_EQUAL(model->get_np(), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Fp.rows()), ndx);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Fp.cols()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lp.size()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpp.rows()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpp.cols()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpx.rows()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpx.cols()), ndx);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpu.rows()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Lpu.cols()),
                    model->get_nu());
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Gp.rows()), ng);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Gp.cols()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Hp.rows()), nh);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Hp.cols()), np);
}

void check_action_data_zero(
    const std::shared_ptr<crocoddyl::ActionDataAbstract>& data) {
  BOOST_CHECK_SMALL(data->cost, 0.);
  BOOST_CHECK(data->xnext.isZero());
  BOOST_CHECK(data->Fx.isZero());
  BOOST_CHECK(data->Fu.isZero());
  BOOST_CHECK(data->Fp.isZero());
  BOOST_CHECK(data->r.isZero());
  BOOST_CHECK(data->Lx.isZero());
  BOOST_CHECK(data->Lu.isZero());
  BOOST_CHECK(data->Lp.isZero());
  BOOST_CHECK(data->Lxx.isZero());
  BOOST_CHECK(data->Lxu.isZero());
  BOOST_CHECK(data->Luu.isZero());
  BOOST_CHECK(data->Lpp.isZero());
  BOOST_CHECK(data->Lpx.isZero());
  BOOST_CHECK(data->Lpu.isZero());
  BOOST_CHECK(data->g.isZero());
  BOOST_CHECK(data->Gx.isZero());
  BOOST_CHECK(data->Gu.isZero());
  BOOST_CHECK(data->Gp.isZero());
  BOOST_CHECK(data->h.isZero());
  BOOST_CHECK(data->Hx.isZero());
  BOOST_CHECK(data->Hu.isZero());
  BOOST_CHECK(data->Hp.isZero());
}

void set_action_data_ones(
    const std::shared_ptr<crocoddyl::ActionDataAbstract>& data) {
  data->cost = 1.;
  data->xnext.setOnes();
  data->Fx.setOnes();
  data->Fu.setOnes();
  data->Fp.setOnes();
  data->r.setOnes();
  data->Lx.setOnes();
  data->Lu.setOnes();
  data->Lp.setOnes();
  data->Lxx.setOnes();
  data->Lxu.setOnes();
  data->Luu.setOnes();
  data->Lpp.setOnes();
  data->Lpx.setOnes();
  data->Lpu.setOnes();
  data->g.setOnes();
  data->Gx.setOnes();
  data->Gu.setOnes();
  data->Gp.setOnes();
  data->h.setOnes();
  data->Hx.setOnes();
  data->Hu.setOnes();
  data->Hp.setOnes();
}

void test_action_base_np_zero_compatibility() {
  ActionModelParameterProbe model;
  ActionModelParameterProbeTpl<float> float_model;
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model.createData();
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<float>> float_data =
      float_model.createData();

  BOOST_CHECK_EQUAL(model.get_np(), std::size_t(0));
  BOOST_CHECK_EQUAL(data->Fp.rows(), model.get_state()->get_ndx());
  BOOST_CHECK_EQUAL(data->Fp.cols(), 0);
  BOOST_CHECK_EQUAL(data->Lp.size(), 0);
  BOOST_CHECK_EQUAL(data->Lpp.rows(), 0);
  BOOST_CHECK_EQUAL(data->Lpp.cols(), 0);
  BOOST_CHECK_EQUAL(data->Lpx.rows(), 0);
  BOOST_CHECK_EQUAL(data->Lpu.rows(), 0);
  BOOST_CHECK_EQUAL(data->Gp.rows(), 0);
  BOOST_CHECK_EQUAL(data->Gp.cols(), 0);
  BOOST_CHECK_EQUAL(data->Hp.rows(), 0);
  BOOST_CHECK_EQUAL(data->Hp.cols(), 0);
  check_action_data_zero(data);

  BOOST_CHECK_EQUAL(float_model.get_np(), std::size_t(0));
  BOOST_CHECK_EQUAL(float_data->Fp.rows(), float_model.get_state()->get_ndx());
  BOOST_CHECK_EQUAL(float_data->Fp.cols(), 0);
  BOOST_CHECK_EQUAL(float_data->Lp.size(), 0);
  BOOST_CHECK_EQUAL(float_data->Lpp.rows(), 0);
  BOOST_CHECK_EQUAL(float_data->Lpp.cols(), 0);
  BOOST_CHECK_EQUAL(float_data->Lpx.rows(), 0);
  BOOST_CHECK_EQUAL(float_data->Lpu.rows(), 0);
  BOOST_CHECK_EQUAL(float_data->Gp.rows(), 0);
  BOOST_CHECK_EQUAL(float_data->Gp.cols(), 0);
  BOOST_CHECK_EQUAL(float_data->Hp.rows(), 0);
  BOOST_CHECK_EQUAL(float_data->Hp.cols(), 0);
}

void test_action_base_parameter_dimensions() {
  const std::size_t np = 3;
  const std::size_t ng = 2;
  const std::size_t nh = 1;
  const std::size_t ng_T = 5;
  const std::size_t nh_T = 4;
  ActionModelParameterProbe model(np, ng, nh, ng_T, nh_T);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model.createData();
  const std::size_t ndx = model.get_state()->get_ndx();

  BOOST_CHECK_EQUAL(model.get_np(), np);
  BOOST_CHECK_EQUAL(data->Fp.rows(), ndx);
  BOOST_CHECK_EQUAL(data->Fp.cols(), np);
  BOOST_CHECK_EQUAL(data->Lp.size(), np);
  BOOST_CHECK_EQUAL(data->Lpp.rows(), np);
  BOOST_CHECK_EQUAL(data->Lpp.cols(), np);
  BOOST_CHECK_EQUAL(data->Lpx.rows(), np);
  BOOST_CHECK_EQUAL(data->Lpx.cols(), ndx);
  BOOST_CHECK_EQUAL(data->Lpu.rows(), np);
  BOOST_CHECK_EQUAL(data->Lpu.cols(), model.get_nu());
  BOOST_CHECK_EQUAL(data->g.size(), ng_T);
  BOOST_CHECK_EQUAL(data->Gp.rows(), ng);
  BOOST_CHECK_EQUAL(data->Gp.cols(), np);
  BOOST_CHECK_EQUAL(data->h.size(), nh_T);
  BOOST_CHECK_EQUAL(data->Hp.rows(), nh);
  BOOST_CHECK_EQUAL(data->Hp.cols(), np);
  check_action_data_zero(data);

  data->resize(&model, false);
  BOOST_CHECK_EQUAL(data->g.size(), ng_T);
  BOOST_CHECK_EQUAL(data->Gp.rows(), ng_T);
  BOOST_CHECK_EQUAL(data->Gp.cols(), np);
  BOOST_CHECK_EQUAL(data->h.size(), nh_T);
  BOOST_CHECK_EQUAL(data->Hp.rows(), nh_T);
  BOOST_CHECK_EQUAL(data->Hp.cols(), np);
}

void test_action_base_resize_and_set_zero() {
  ActionModelParameterProbe model(2, 2, 1, 3, 2);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model.createData();
  set_action_data_ones(data);

  model.set_dimensions(4, 3, 2, 5, 4);
  data->resize(&model);
  BOOST_CHECK_EQUAL(data->Fp.cols(), 4);
  BOOST_CHECK_EQUAL(data->Lp.size(), 4);
  BOOST_CHECK_EQUAL(data->Lpp.rows(), 4);
  BOOST_CHECK_EQUAL(data->Lpx.rows(), 4);
  BOOST_CHECK_EQUAL(data->Lpu.rows(), 4);
  BOOST_CHECK_EQUAL(data->Gp.rows(), 3);
  BOOST_CHECK_EQUAL(data->Gp.cols(), 4);
  BOOST_CHECK_EQUAL(data->Hp.rows(), 2);
  BOOST_CHECK_EQUAL(data->Hp.cols(), 4);
  BOOST_CHECK(data->Fp.leftCols(2).isOnes());
  BOOST_CHECK(data->Lp.head(2).isOnes());
  BOOST_CHECK(data->Lpp.topLeftCorner(2, 2).isOnes());
  BOOST_CHECK(data->Gp.topLeftCorner(2, 2).isOnes());
  BOOST_CHECK(data->Hp.topLeftCorner(1, 2).isOnes());

  data->setZero();
  check_action_data_zero(data);
  set_action_data_ones(data);
  data->setZero();
  data->setZero();
  check_action_data_zero(data);
}

void test_action_base_same_size_no_allocation() {
  ActionModelParameterProbe model(3, 2, 1, 2, 1);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model.createData();
  const double* const xnext_ptr = data->xnext.data();
  const double* const Fx_ptr = data->Fx.data();
  const double* const Fp_ptr = data->Fp.data();
  const double* const Lpp_ptr = data->Lpp.data();
  const double* const Gp_ptr = data->Gp.data();
  const double* const Hp_ptr = data->Hp.data();

  const bool malloc_was_allowed = Eigen::internal::is_malloc_allowed();
  Eigen::internal::set_is_malloc_allowed(false);
  try {
    for (std::size_t i = 0; i < 100; ++i) {
      data->resize(&model);
      data->setZero();
    }
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
    throw;
  }

  BOOST_CHECK_EQUAL(data->xnext.data(), xnext_ptr);
  BOOST_CHECK_EQUAL(data->Fx.data(), Fx_ptr);
  BOOST_CHECK_EQUAL(data->Fp.data(), Fp_ptr);
  BOOST_CHECK_EQUAL(data->Lpp.data(), Lpp_ptr);
  BOOST_CHECK_EQUAL(data->Gp.data(), Gp_ptr);
  BOOST_CHECK_EQUAL(data->Hp.data(), Hp_ptr);
}

void test_action_base_hooks_copy_and_create_data() {
  ActionModelParameterProbe model(3, 2, 1, 0, 0);
  ActionModelParameterProbe copied(model);
  BOOST_CHECK_EQUAL(copied.get_np(), model.get_np());

  std::shared_ptr<crocoddyl::ParameterDataManager> params_data;
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model.createData(params_data);
  BOOST_CHECK(data != nullptr);
  BOOST_CHECK_EQUAL(data->Fp.cols(), model.get_np());
  set_action_data_ones(data);
  crocoddyl::ActionDataAbstract copied_data(*data);
  BOOST_CHECK(copied_data.Fp.isApprox(data->Fp));
  BOOST_CHECK(copied_data.Lp.isApprox(data->Lp));
  BOOST_CHECK(copied_data.Lpp.isApprox(data->Lpp));
  BOOST_CHECK(copied_data.Lpx.isApprox(data->Lpx));
  BOOST_CHECK(copied_data.Lpu.isApprox(data->Lpu));
  BOOST_CHECK(copied_data.Gp.isApprox(data->Gp));
  BOOST_CHECK(copied_data.Hp.isApprox(data->Hp));

  std::shared_ptr<crocoddyl::ParameterManager> params;
  BOOST_CHECK_NO_THROW(model.set_params(data, params));
  BOOST_CHECK_THROW(model.update_p(data, Eigen::VectorXd::Zero(model.get_np())),
                    crocoddyl::Exception);
}

void test_action_base_warmstart_hook() {
  const std::shared_ptr<ActionModelParameterProbe> model =
      std::make_shared<ActionModelParameterProbe>();
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData();
  std::shared_ptr<crocoddyl::ActionModelAbstract> base = model;
  base->updateWarmstart(data);
  BOOST_CHECK_EQUAL(model->warmstart_updates, 1u);

  crocoddyl::ActionModelNumDiff numdiff(model);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> numdiff_data =
      numdiff.createData();
  numdiff.updateWarmstart(numdiff_data);
  BOOST_CHECK_EQUAL(model->warmstart_updates, 2u);

  crocoddyl::ActionModelLQR default_model(4, 2);
  BOOST_CHECK_NO_THROW(
      default_model.updateWarmstart(default_model.createData()));
}

void test_action_base_nonzero_np_scalar_casts() {
  const std::size_t np = 3;
  const std::size_t ng = 2;
  const std::size_t nh = 1;
  const std::shared_ptr<crocoddyl::ActionModelAbstract> model =
      std::make_shared<ActionModelParameterProbe>(np, ng, nh, 5, 4);

  check_action_parameter_dimensions(model, np, ng, nh);
  const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<float>> float_model =
      model->cast<float>();
  check_action_parameter_dimensions(float_model, np, ng, nh);

#ifdef CROCODDYL_WITH_CODEGEN
  const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADFloat64>>
      ad_double_from_double = model->cast<ADFloat64>();
  const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADFloat32>>
      ad_float_from_double = model->cast<ADFloat32>();
  const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADFloat64>>
      ad_double_from_float = float_model->cast<ADFloat64>();
  const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADFloat32>>
      ad_float_from_float = float_model->cast<ADFloat32>();
  check_action_parameter_dimensions(ad_double_from_double, np, ng, nh);
  check_action_parameter_dimensions(ad_float_from_double, np, ng, nh);
  check_action_parameter_dimensions(ad_double_from_float, np, ng, nh);
  check_action_parameter_dimensions(ad_float_from_float, np, ng, nh);
#endif
}

void test_check_data(
    const std::shared_ptr<crocoddyl::ActionModelAbstract>& model) {
  // Run the print function
  std::ostringstream tmp;
  tmp << *model;

  // create the corresponding data object
  const std::shared_ptr<crocoddyl::ActionDataAbstract>& data =
      model->createData();
  BOOST_CHECK(model->checkData(data));

  // Checking that casted computation is the same
#ifdef NDEBUG  // Run only in release mode
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<float>> casted_model =
      model->cast<float>();
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<float>> casted_data =
      casted_model->createData();
  BOOST_CHECK(casted_model->checkData(casted_data));
#endif
}

void test_calc(const std::shared_ptr<crocoddyl::ActionModelAbstract>& model) {
  // create the corresponding data object
  const std::shared_ptr<crocoddyl::ActionDataAbstract>& data =
      model->createData();
  data->cost = nan("");

  // Generating random state and control vectors
  const Eigen::VectorXd x = model->get_state()->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(model->get_nu());

  // Getting the state dimension from calc() call
  model->calc(data, x, u);
  BOOST_CHECK(static_cast<std::size_t>(data->xnext.size()) ==
              model->get_state()->get_nx());

  // Checking that calc returns a cost value
  BOOST_CHECK(!std::isnan(data->cost));

  // Checking the termninal state
  double tol = std::sqrt(2.0 * std::numeric_limits<double>::epsilon());
  model->calc(data, x);
  BOOST_CHECK((data->xnext - x).head(model->get_state()->get_nq()).isZero(tol));

  // Checking that casted computation is the same
#ifdef NDEBUG  // Run only in release mode
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<float>> casted_model =
      model->cast<float>();
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<float>> casted_data =
      casted_model->createData();
  const Eigen::VectorXf x_f = x.cast<float>();
  const Eigen::VectorXf u_f = u.cast<float>();
  model->calc(data, x, u);
  casted_model->calc(casted_data, x_f, u_f);
  BOOST_CHECK(static_cast<std::size_t>(casted_data->xnext.size()) ==
              casted_model->get_state()->get_nx());
  float tol_f = 10.f * std::sqrt(2.0f * std::numeric_limits<float>::epsilon());
  BOOST_CHECK(std::abs(float(data->cost) - casted_data->cost) <= tol_f);
#endif
}

void test_partial_derivatives_against_numdiff(
    const std::shared_ptr<crocoddyl::ActionModelAbstract>& model) {
  // create the corresponding data object and set the cost to nan
  const std::shared_ptr<crocoddyl::ActionDataAbstract>& data =
      model->createData();

  crocoddyl::ActionModelNumDiff model_num_diff(model);
  const std::shared_ptr<crocoddyl::ActionDataAbstract>& data_num_diff =
      model_num_diff.createData();

  // Generating random values for the state and control
  Eigen::VectorXd x = model->get_state()->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(model->get_nu());

  // Computing the action derivatives
  model->calc(data, x, u);
  model->calcDiff(data, x, u);
  model_num_diff.calc(data_num_diff, x, u);
  model_num_diff.calcDiff(data_num_diff, x, u);
  // Tolerance defined as in
  // http://www.it.uom.gr/teaching/linearalgebra/NumericalRecipiesInC/c5-7.pdf
  double tol = std::pow(model_num_diff.get_disturbance(), 1. / 3.);
  double rel_tol = std::pow(model_num_diff.get_disturbance(), 1. / 3.);
  BOOST_CHECK(isCloseAbsRel(data->h, data_num_diff->h, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->g, data_num_diff->g, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Fx, data_num_diff->Fx, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Fu, data_num_diff->Fu, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Lx, data_num_diff->Lx, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Lu, data_num_diff->Lu, tol, rel_tol));
  if (model_num_diff.get_with_gauss_approx()) {
    BOOST_CHECK(isCloseAbsRel(data->Lxx, data_num_diff->Lxx, tol, rel_tol));
    BOOST_CHECK(isCloseAbsRel(data->Lxu, data_num_diff->Lxu, tol, rel_tol));
    BOOST_CHECK(isCloseAbsRel(data->Luu, data_num_diff->Luu, tol, rel_tol));
  }
  BOOST_CHECK(isCloseAbsRel(data->Hx, data_num_diff->Hx, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Hu, data_num_diff->Hu, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Gx, data_num_diff->Gx, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Gu, data_num_diff->Gu, tol, rel_tol));

  // Computing the action derivatives
  x = model->get_state()->rand();
  model->calc(data, x);
  model->calcDiff(data, x);
  model_num_diff.calc(data_num_diff, x);
  model_num_diff.calcDiff(data_num_diff, x);
  BOOST_CHECK(isCloseAbsRel(data->h, data_num_diff->h, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->g, data_num_diff->g, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Lx, data_num_diff->Lx, tol, rel_tol));
  if (model_num_diff.get_with_gauss_approx()) {
    BOOST_CHECK(isCloseAbsRel(data->Lxx, data_num_diff->Lxx, tol, rel_tol));
  }
  BOOST_CHECK(isCloseAbsRel(data->Hx, data_num_diff->Hx, tol, rel_tol));
  BOOST_CHECK(isCloseAbsRel(data->Gx, data_num_diff->Gx, tol, rel_tol));

  // Checking that casted computation is the same
#ifdef NDEBUG  // Run only in release mode
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<float>> casted_model =
      model->cast<float>();
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<float>> casted_data =
      casted_model->createData();
  const Eigen::VectorXf x_f = x.cast<float>();
  const Eigen::VectorXf u_f = u.cast<float>();
  model->calc(data, x, u);
  model->calcDiff(data, x, u);
  casted_model->calc(casted_data, x_f, u_f);
  casted_model->calcDiff(casted_data, x_f, u_f);
  float tol_f = std::sqrt(2.0f * std::numeric_limits<float>::epsilon());
  float rel_tol_f = std::sqrt(2.0f * std::numeric_limits<float>::epsilon());
  BOOST_CHECK(
      isCloseAbsRel(data->h.cast<float>(), casted_data->h, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->g.cast<float>(), casted_data->g, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Fx.cast<float>(), casted_data->Fx, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Fu.cast<float>(), casted_data->Fu, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Lx.cast<float>(), casted_data->Lx, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Lu.cast<float>(), casted_data->Lu, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Gx.cast<float>(), casted_data->Gx, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Gu.cast<float>(), casted_data->Gu, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Hx.cast<float>(), casted_data->Hx, tol_f, rel_tol_f));
  BOOST_CHECK(
      isCloseAbsRel(data->Hu.cast<float>(), casted_data->Hu, tol_f, rel_tol_f));
#endif
}

void test_check_action_data(ActionModelTypes::Type action_model_type) {
  // create the model
  ActionModelFactory factory;
  const std::shared_ptr<crocoddyl::ActionModelAbstract>& model =
      factory.create(action_model_type);
  test_check_data(model);
}

void test_check_action_data(const DynamicsModelTypes::Type dynamics_type,
                            const IntegratorTypes::Type integrator_type,
                            const ControlTypes::Type control_type) {
  test_check_data(create_dynamics_action_model(dynamics_type, integrator_type,
                                               control_type));
}

void test_calc_action_model(ActionModelTypes::Type action_model_type) {
  // create the model
  ActionModelFactory factory;
  const std::shared_ptr<crocoddyl::ActionModelAbstract>& model =
      factory.create(action_model_type);
  test_calc(model);
}

void test_calc_action_model(const DynamicsModelTypes::Type dynamics_type,
                            const IntegratorTypes::Type integrator_type,
                            const ControlTypes::Type control_type) {
  test_calc(create_dynamics_action_model(dynamics_type, integrator_type,
                                         control_type));
}

void test_partial_derivatives_action_model(
    ActionModelTypes::Type action_model_type) {
  // create the model
  ActionModelFactory factory;
  const std::shared_ptr<crocoddyl::ActionModelAbstract>& model =
      factory.create(action_model_type);
  test_partial_derivatives_against_numdiff(model);
}

void test_partial_derivatives_action_model(
    const DynamicsModelTypes::Type dynamics_type,
    const IntegratorTypes::Type integrator_type,
    const ControlTypes::Type control_type) {
  test_partial_derivatives_against_numdiff(create_dynamics_action_model(
      dynamics_type, integrator_type, control_type));
}

//----------------------------------------------------------------------------//

void register_action_model_unit_tests(
    ActionModelTypes::Type action_model_type) {
  boost::test_tools::output_test_stream test_name;
  test_name << "test_" << action_model_type;
  std::cout << "Running " << test_name.str() << std::endl;
  test_suite* ts = BOOST_TEST_SUITE(test_name.str());
  ts->add(BOOST_TEST_CASE(boost::bind(
      static_cast<void (*)(ActionModelTypes::Type)>(&test_check_action_data),
      action_model_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(
      static_cast<void (*)(ActionModelTypes::Type)>(&test_calc_action_model),
      action_model_type)));
  ts->add(
      BOOST_TEST_CASE(boost::bind(static_cast<void (*)(ActionModelTypes::Type)>(
                                      &test_partial_derivatives_action_model),
                                  action_model_type)));
  framework::master_test_suite().add(ts);
}

void register_action_model_unit_tests(
    const DynamicsModelTypes::Type dynamics_type,
    const IntegratorTypes::Type integrator_type,
    const ControlTypes::Type control_type) {
  boost::test_tools::output_test_stream test_name;
  test_name << "test_" << dynamics_type << "_" << integrator_type << "_"
            << control_type;
  std::cout << "Running " << test_name.str() << std::endl;
  test_suite* ts = BOOST_TEST_SUITE(test_name.str());
  ts->add(BOOST_TEST_CASE(boost::bind(
      static_cast<void (*)(DynamicsModelTypes::Type, IntegratorTypes::Type,
                           ControlTypes::Type)>(&test_check_action_data),
      dynamics_type, integrator_type, control_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(
      static_cast<void (*)(DynamicsModelTypes::Type, IntegratorTypes::Type,
                           ControlTypes::Type)>(&test_calc_action_model),
      dynamics_type, integrator_type, control_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(
      static_cast<void (*)(DynamicsModelTypes::Type, IntegratorTypes::Type,
                           ControlTypes::Type)>(
          &test_partial_derivatives_action_model),
      dynamics_type, integrator_type, control_type)));
  framework::master_test_suite().add(ts);
}

void register_action_base_parameter_unit_tests() {
  test_suite* ts = BOOST_TEST_SUITE("test_action_base_parameters");
  ts->add(BOOST_TEST_CASE(&test_action_base_np_zero_compatibility));
  ts->add(BOOST_TEST_CASE(&test_action_base_parameter_dimensions));
  ts->add(BOOST_TEST_CASE(&test_action_base_resize_and_set_zero));
  ts->add(BOOST_TEST_CASE(&test_action_base_same_size_no_allocation));
  ts->add(BOOST_TEST_CASE(&test_action_base_hooks_copy_and_create_data));
  ts->add(BOOST_TEST_CASE(&test_action_base_warmstart_hook));
  ts->add(BOOST_TEST_CASE(&test_action_base_nonzero_np_scalar_casts));
  framework::master_test_suite().add(ts);
}

namespace {

template <typename Scalar>
struct LQRFixtureTpl {
  using Model = crocoddyl::ActionModelLQRTpl<Scalar>;
  using MatrixXs = typename Model::MatrixXs;
  using VectorXs = typename Model::VectorXs;

  static constexpr Eigen::Index nx = 4;
  static constexpr Eigen::Index np = 2;
  static constexpr Eigen::Index ng = 2;
  static constexpr Eigen::Index nh = 1;

  explicit LQRFixtureTpl(const Eigen::Index nu = 3)
      : nu(nu),
        dynamics(make_matrix(nx, nx + nu + np, Scalar(0.11))),
        constraints(make_matrix(ng + nh, nx + nu + np, Scalar(-0.09))),
        drift(VectorXs::LinSpaced(nx, Scalar(0.1), Scalar(0.3))),
        gradient(VectorXs::LinSpaced(nx + nu + np, Scalar(-0.3), Scalar(0.4))),
        bias(VectorXs::LinSpaced(ng + nh, Scalar(-0.7), Scalar(0.6))) {
    const Eigen::Index nz = nx + nu + np;
    const MatrixXs factor = make_matrix(nz, nz, Scalar(0.01));
    cost = factor.transpose() * factor + Scalar(2) * MatrixXs::Identity(nz, nz);
  }

  Model make_model() const {
    return Model(dynamics.leftCols(nx), dynamics.middleCols(nx, nu),
                 dynamics.rightCols(np), cost.topLeftCorner(nx, nx),
                 cost.block(nx, nx, nu, nu), cost.block(0, nx, nx, nu),
                 cost.bottomRightCorner(np, np), cost.topRightCorner(nx, np),
                 cost.block(nx, nx + nu, nu, np), constraints.topRows(ng),
                 constraints.bottomRows(nh), drift, gradient.head(nx),
                 gradient.segment(nx, nu), gradient.tail(np), bias.head(ng),
                 bias.tail(nh));
  }

  static MatrixXs make_matrix(Eigen::Index rows, Eigen::Index cols,
                              Scalar offset) {
    return MatrixXs::NullaryExpr(
        rows, cols, [=](Eigen::Index row, Eigen::Index col) {
          return offset + Scalar(0.03) * Scalar(1 + row * cols + col);
        });
  }

  const Eigen::Index nu;
  MatrixXs dynamics, cost, constraints;
  VectorXs drift, gradient, bias;
};

template <typename Scalar>
void test_lqr_parameterized_running_and_terminal() {
  const LQRFixtureTpl<Scalar> fixture;
  using VectorXs = typename LQRFixtureTpl<Scalar>::VectorXs;
  const auto nx = fixture.nx;
  const auto nu = fixture.nu;
  const auto np = fixture.np;
  auto model = fixture.make_model();
  const auto data = model.createData();
  const VectorXs x = VectorXs::LinSpaced(nx, Scalar(-0.4), Scalar(0.8));
  const VectorXs u = VectorXs::LinSpaced(nu, Scalar(0.3), Scalar(0.9));
  const VectorXs p = VectorXs::LinSpaced(np, Scalar(-0.6), Scalar(0.5));
  VectorXs z(nx + nu + np);
  z << x, u, p;
  const Scalar tol = Scalar(100) * std::numeric_limits<Scalar>::epsilon();
  const auto check_cost_and_constraints = [&] {
    const Scalar expected_cost =
        Scalar(0.5) * z.dot(fixture.cost * z) + fixture.gradient.dot(z);
    const VectorXs expected_constraints =
        fixture.constraints * z + fixture.bias;
    BOOST_CHECK_SMALL(data->cost - expected_cost, tol);
    BOOST_CHECK(data->g.isApprox(expected_constraints.head(fixture.ng), tol));
    BOOST_CHECK(data->h.isApprox(expected_constraints.tail(fixture.nh), tol));
  };

  model.update_p(data, p);
  model.calc(data, x, u);
  model.calcDiff(data, x, u);
  check_cost_and_constraints();
  BOOST_CHECK(data->xnext.isApprox(fixture.dynamics * z + fixture.drift, tol));
  const VectorXs running_gradient = fixture.cost * z + fixture.gradient;
  BOOST_CHECK(data->Lx.isApprox(running_gradient.head(nx), tol));
  BOOST_CHECK(data->Lu.isApprox(running_gradient.segment(nx, nu), tol));
  BOOST_CHECK(data->Lp.isApprox(running_gradient.tail(np), tol));
  BOOST_CHECK(data->Fp.isApprox(fixture.dynamics.rightCols(np)));
  BOOST_CHECK(data->Lpp.isApprox(fixture.cost.bottomRightCorner(np, np)));
  BOOST_CHECK(data->Lpx.isApprox(fixture.cost.bottomLeftCorner(np, nx)));
  const auto Lpu = fixture.cost.block(nx + nu, nx, np, nu);
  BOOST_CHECK(data->Lpu.isApprox(Lpu));
  BOOST_CHECK(
      data->Gp.isApprox(fixture.constraints.topRightCorner(fixture.ng, np)));
  BOOST_CHECK(
      data->Hp.isApprox(fixture.constraints.bottomRightCorner(fixture.nh, np)));

  model.calc(data, x);
  model.calcDiff(data, x);
  z.segment(nx, nu).setZero();
  check_cost_and_constraints();
  BOOST_CHECK(data->xnext.isApprox(x, tol));
  const VectorXs terminal_gradient = fixture.cost * z + fixture.gradient;
  BOOST_CHECK(data->Lx.isApprox(terminal_gradient.head(nx), tol));
  BOOST_CHECK(data->Lp.isApprox(terminal_gradient.tail(np), tol));
  BOOST_CHECK(data->Lu.isApprox(running_gradient.segment(nx, nu), tol));
  BOOST_CHECK(data->Lpu.isApprox(Lpu));
}

template <typename Scalar>
void test_lqr_refreshes_derivatives_in_existing_data() {
  const LQRFixtureTpl<Scalar> fixture;
  using MatrixXs = typename LQRFixtureTpl<Scalar>::MatrixXs;
  using VectorXs = typename LQRFixtureTpl<Scalar>::VectorXs;
  auto model = fixture.make_model();
  const auto first = model.createData();
  const auto second = model.createData();
  const VectorXs x = VectorXs::Constant(fixture.nx, Scalar(0.3));
  const VectorXs u = VectorXs::Constant(fixture.nu, Scalar(-0.2));
  for (const auto& data : {first, second}) {
    model.calcDiff(data, x, u);
  }

  const MatrixXs P = Scalar(1.5) * model.get_P();
  const Scalar cost_scale = Scalar(1.5);
  const MatrixXs W = cost_scale * model.get_W();
  const MatrixXs V = cost_scale * model.get_V();
  const MatrixXs G = Scalar(1.7) * model.get_G();
  const MatrixXs H = Scalar(-0.7) * model.get_H();
  model.set_LQR(model.get_A(), model.get_B(), P, cost_scale * model.get_Q(),
                cost_scale * model.get_R(), cost_scale * model.get_N(), W,
                cost_scale * model.get_Y(), V, G, H, model.get_f(),
                model.get_q(), model.get_r(), model.get_m(), model.get_g(),
                model.get_h());

  model.calcDiff(first, x);
  BOOST_CHECK(first->Lpp.isApprox(W));
  BOOST_CHECK(first->Gp.isApprox(G.rightCols(fixture.np)));
  BOOST_CHECK(first->Hp.isApprox(H.rightCols(fixture.np)));
  BOOST_CHECK(first->Lpu.isApprox(fixture.cost.block(
      fixture.nx + fixture.nu, fixture.nx, fixture.np, fixture.nu)));
  for (const auto& data : {first, second}) {
    model.calcDiff(data, x, u);
    BOOST_CHECK(data->Fp.isApprox(P));
    BOOST_CHECK(data->Lpp.isApprox(W));
    BOOST_CHECK(data->Lpu.isApprox(V.transpose()));
    BOOST_CHECK(data->Gp.isApprox(G.rightCols(fixture.np)));
    BOOST_CHECK(data->Hp.isApprox(H.rightCols(fixture.np)));
  }
}

template <typename Scalar>
void test_lqr_shared_parameters_without_allocation() {
  using Data = crocoddyl::ActionDataLQRTpl<Scalar>;
  using VectorXs = typename LQRFixtureTpl<Scalar>::VectorXs;
  const LQRFixtureTpl<Scalar> running_values;
  const LQRFixtureTpl<Scalar> terminal_values(0);
  auto running = running_values.make_model();
  auto terminal = terminal_values.make_model();
  const auto manager = std::make_shared<crocoddyl::ParameterManagerTpl<Scalar>>(
      running.get_state());
  const auto np = running_values.np;
  manager->addParam("lqr", std::make_shared<crocoddyl::LQRParamsTpl<Scalar>>(
                               running.get_state(), np));
  const auto params_data = manager->createData();
  const auto running_data =
      std::static_pointer_cast<Data>(running.createData(params_data));
  const auto terminal_data =
      std::static_pointer_cast<Data>(terminal.createData(params_data));
  running.set_params(running_data, manager);
  terminal.set_params(terminal_data, manager);

  const auto nx = running_values.nx;
  const auto nu = running_values.nu;
  const VectorXs x = VectorXs::LinSpaced(nx, Scalar(-0.4), Scalar(0.8));
  const VectorXs u = VectorXs::LinSpaced(nu, Scalar(0.2), Scalar(0.7));
  const VectorXs first = VectorXs::LinSpaced(np, Scalar(-0.3), Scalar(0.5));
  const VectorXs second = VectorXs::LinSpaced(np, Scalar(0.6), Scalar(-0.2));
  const auto evaluate = [&] {
    running.calc(running_data, x, u);
    running.calcDiff(running_data, x, u);
    terminal.calc(terminal_data, x);
    terminal.calcDiff(terminal_data, x);
  };
  const auto check_parameters = [&](const VectorXs& p) {
    VectorXs running_z(nx + nu + np);
    running_z << x, u, p;
    VectorXs terminal_z(nx + np);
    terminal_z << x, p;
    BOOST_CHECK(running_data->xnext.isApprox(
        running_values.dynamics * running_z + running_values.drift));
    BOOST_CHECK(running_data->Lp.isApprox(running_values.cost.bottomRows(np) *
                                              running_z +
                                          running_values.gradient.tail(np)));
    BOOST_CHECK(terminal_data->Lp.isApprox(terminal_values.cost.bottomRows(np) *
                                               terminal_z +
                                           terminal_values.gradient.tail(np)));
  };

  manager->update(params_data, first);
  evaluate();
  check_parameters(first);
  const bool malloc_allowed = Eigen::internal::is_malloc_allowed();
  try {
    Eigen::internal::set_is_malloc_allowed(false);
    for (std::size_t i = 0; i < 100; ++i) {
      running.update_p(running_data, first);
      evaluate();
      manager->update(params_data, second);
      evaluate();
    }
    Eigen::internal::set_is_malloc_allowed(malloc_allowed);
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_allowed);
    throw;
  }
  BOOST_CHECK(running_data->p.isApprox(first));
  BOOST_CHECK(terminal_data->p.isZero());
  check_parameters(second);
}

void test_lqr_copy_and_cast_bounds() {
  typedef crocoddyl::ActionModelLQR Model;
  auto model = Model::Random(4, 2, 3, 1);
  const double inf = std::numeric_limits<double>::infinity();
  const Eigen::Vector2d u_lb(-0.25, -inf), u_ub(0.375, 1.);
  const Eigen::Vector3d g_lb(-1., -inf, -3.), g_ub(2., 4., inf);
  model.set_u_lb(u_lb);
  model.set_u_ub(u_ub);
  model.set_g_lb(g_lb);
  model.set_g_ub(g_ub);

  const auto check = [&](const auto& other) {
    BOOST_CHECK(other.get_has_control_limits());
    BOOST_CHECK(other.get_u_lb().template cast<double>() == u_lb);
    BOOST_CHECK(other.get_u_ub().template cast<double>() == u_ub);
    BOOST_CHECK(other.get_g_lb().template cast<double>() == g_lb);
    BOOST_CHECK(other.get_g_ub().template cast<double>() == g_ub);
  };
  Model copy(model);
  check(copy);
  check(model.cast<float>());
  check(model.cast<double>());
  copy.set_u_lb(Eigen::Vector2d::Zero());
  check(model);
  BOOST_CHECK_THROW(model.set_u_lb(Eigen::VectorXd::Zero(1)),
                    crocoddyl::Exception);
  BOOST_CHECK_THROW(model.set_u_ub(Eigen::VectorXd::Zero(1)),
                    crocoddyl::Exception);
  BOOST_CHECK_THROW(model.set_g_lb(Eigen::VectorXd::Zero(1)),
                    crocoddyl::Exception);
  BOOST_CHECK_THROW(model.set_g_ub(Eigen::VectorXd::Zero(1)),
                    crocoddyl::Exception);
  check(model);

  const double float_max = std::numeric_limits<float>::max();
  model.set_u_lb(Eigen::Vector2d::Constant(-float_max));
  model.set_u_ub(Eigen::Vector2d::Constant(float_max));
  const auto narrow = model.cast<float>();
  BOOST_CHECK(narrow.get_has_control_limits());
  BOOST_CHECK(narrow.get_u_lb() == Eigen::Vector2f::Constant(-float_max));
  BOOST_CHECK(narrow.get_u_ub() == Eigen::Vector2f::Constant(float_max));
  const Model wide(narrow);
  BOOST_CHECK(wide.get_u_lb() == model.get_u_lb());
  BOOST_CHECK(wide.get_u_ub() == model.get_u_ub());
}

#ifdef CROCODDYL_WITH_CODEGEN
template <class ADScalar>
void test_lqr_ad_bounds() {
  auto model = crocoddyl::ActionModelLQR::Random(4, 2, 3, 1);
  const double inf = std::numeric_limits<double>::infinity();
  Eigen::Vector2d u_lb(-inf, -inf), u_ub(inf, inf);
  Eigen::Vector3d g_lb(-inf, -inf, -inf), g_ub(inf, inf, inf);
  bool has_limits = false;
  const auto check = [&](const auto& other) {
    BOOST_CHECK_EQUAL(other.get_has_control_limits(), has_limits);
    BOOST_CHECK(other.get_u_lb().template cast<double>() == u_lb);
    BOOST_CHECK(other.get_u_ub().template cast<double>() == u_ub);
    BOOST_CHECK(other.get_g_lb().template cast<double>() == g_lb);
    BOOST_CHECK(other.get_g_ub().template cast<double>() == g_ub);
  };
  const auto check_cast = [&]() {
    const auto ad = model.template cast<ADScalar>();
    check(ad);
    check(ad.template cast<double>());
  };
  auto direct = crocoddyl::ActionModelLQRTpl<ADScalar>::Random(4, 2, 3, 1);
  check(direct);
  check(direct.template cast<double>());
  check_cast();

  u_lb[0] = -0.25;
  g_lb[0] = -1.;
  g_ub[2] = 2.;
  model.set_u_lb(u_lb);
  model.set_g_lb(g_lb);
  model.set_g_ub(g_ub);
  check_cast();

  u_ub[1] = 0.25;
  has_limits = true;
  model.set_u_ub(u_ub);
  check_cast();

  direct.set_u_lb(u_lb.template cast<ADScalar>());
  direct.set_u_ub(u_ub.template cast<ADScalar>());
  direct.set_g_lb(g_lb.template cast<ADScalar>());
  direct.set_g_ub(g_ub.template cast<ADScalar>());
  check(direct);
  check(direct.template cast<double>());
}
#endif

void register_lqr_unit_tests() {
  test_suite* ts = BOOST_TEST_SUITE("lqr_regressions");
  ts->add(BOOST_TEST_CASE(&test_lqr_copy_and_cast_bounds));
#ifdef CROCODDYL_WITH_CODEGEN
  ts->add(BOOST_TEST_CASE(&test_lqr_ad_bounds<ADFloat64>));
  ts->add(BOOST_TEST_CASE(&test_lqr_ad_bounds<ADFloat32>));
#endif
  ts->add(
      BOOST_TEST_CASE(&test_lqr_parameterized_running_and_terminal<double>));
  ts->add(BOOST_TEST_CASE(&test_lqr_parameterized_running_and_terminal<float>));
  ts->add(BOOST_TEST_CASE(
      &test_lqr_refreshes_derivatives_in_existing_data<double>));
  ts->add(
      BOOST_TEST_CASE(&test_lqr_refreshes_derivatives_in_existing_data<float>));
  ts->add(
      BOOST_TEST_CASE(&test_lqr_shared_parameters_without_allocation<double>));
  ts->add(
      BOOST_TEST_CASE(&test_lqr_shared_parameters_without_allocation<float>));
  framework::master_test_suite().add(ts);
}

class OrderingDynamicsProbe : public crocoddyl::DynamicsModelAbstract {
 public:
  CROCODDYL_BASE_DERIVED_CAST(crocoddyl::DynamicsModelBase,
                              OrderingDynamicsProbe)

  OrderingDynamicsProbe(const std::shared_ptr<StateAbstract>& state,
                        const crocoddyl::DynamicsType type)
      : crocoddyl::DynamicsModelAbstract(state, type, 0, 1, 2, 1) {}

  void calc(const std::shared_ptr<DynamicsDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>&) override {
    if (this->get_dyn_type() == crocoddyl::DynamicsType::DiscreteTime) {
      data->vdot = x;
    } else {
      data->vdot.setZero();
    }
    data->g << 101., 102.;
    data->h << 201.;
  }

  void calcDiff_xu(const std::shared_ptr<DynamicsDataAbstract>& data,
                   const Eigen::Ref<const VectorXs>&,
                   const Eigen::Ref<const VectorXs>&) override {
    data->Fx.setZero();
    if (this->get_dyn_type() == crocoddyl::DynamicsType::DiscreteTime) {
      data->Fx.setIdentity();
    }
    data->Fu.setZero();
    data->Gx.row(0).setConstant(301.);
    data->Gx.row(1).setConstant(302.);
    data->Gu.row(0).setConstant(401.);
    data->Gu.row(1).setConstant(402.);
    data->Hx.row(0).setConstant(501.);
    data->Hu.row(0).setConstant(601.);
  }
};

template <typename _Scalar>
class IntegrationParameterResidualTpl
    : public crocoddyl::ResidualModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ResidualModelBase,
                         IntegrationParameterResidualTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::ResidualModelAbstractTpl<Scalar> Base;
  typedef typename Base::ResidualDataAbstract ResidualDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;

  IntegrationParameterResidualTpl(std::shared_ptr<StateAbstract> state,
                                  const std::size_t nu, const std::size_t np)
      : Base(state, 1, nu, true, true, nu != 0, np) {}

  void calc(const std::shared_ptr<ResidualDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>& u) override {
    const crocoddyl::DataCollectorParamsTpl<Scalar>* params =
        dynamic_cast<const crocoddyl::DataCollectorParamsTpl<Scalar>*>(
            data->shared);
    if (params == nullptr || params->params == nullptr ||
        params->params->p.size() != static_cast<Eigen::Index>(this->get_np())) {
      throw_pretty(
          "Invalid argument: parameter residual has no compatible "
          "shared parameter payload");
    }
    data->r[0] = params->params->p[0] +
                 Scalar(2) * params->params->p[this->get_np() - 1] +
                 Scalar(0.2) * x[this->get_state()->get_nq()];
    if (this->get_nu() != 0) {
      data->r[0] += Scalar(0.3) * u[0];
    }
  }

  void calcDiff(const std::shared_ptr<ResidualDataAbstract>& data,
                const Eigen::Ref<const VectorXs>&,
                const Eigen::Ref<const VectorXs>&) override {
    data->Rx.setZero();
    data->Rx(0, this->get_state()->get_nv()) = Scalar(0.2);
    data->Ru.setZero();
    if (this->get_nu() != 0) {
      data->Ru(0, 0) = Scalar(0.3);
    }
    data->Rp.setZero();
    data->Rp(0, 0) = Scalar(1);
    data->Rp(0, this->get_np() - 1) = Scalar(2);
  }

  template <typename NewScalar>
  IntegrationParameterResidualTpl<NewScalar> cast() const {
    return IntegrationParameterResidualTpl<NewScalar>(
        this->get_state()->template cast<NewScalar>(), this->get_nu(),
        this->get_np());
  }
};

void test_integrator_constraint_layout() {
  using namespace crocoddyl;
  const auto state = std::make_shared<StateVector>(2);
  const auto costs = std::make_shared<CostModelSum>(state, 1);
  const auto constraints = std::make_shared<ConstraintModelManager>(state, 1);
  const auto control = std::make_shared<ResidualModelControl>(state, 1);
  constraints->addConstraint(
      "running",
      std::make_shared<ConstraintModelResidual>(
          state, control, Eigen::VectorXd::Constant(1, -0.4),
          Eigen::VectorXd::Constant(1, 0.6), false),
      false);
  const auto state_residual = std::make_shared<ResidualModelState>(state, 1);
  constraints->addConstraint(
      "terminal",
      std::make_shared<ConstraintModelResidual>(state, state_residual, true));

  const auto continuous = std::make_shared<OrderingDynamicsProbe>(
      state, DynamicsType::ContinuousControl);
  const auto discrete = std::make_shared<OrderingDynamicsProbe>(
      state, DynamicsType::DiscreteTime);
  std::vector<std::shared_ptr<ActionModelAbstract>> models;
  for (const auto type : IntegratorTypes::all) {
    models.push_back(IntegratorFactory().create(type, continuous, costs,
                                                constraints, nullptr));
  }
  models.push_back(
      std::make_shared<DiscretizedActionModel>(discrete, costs, constraints));

  const Eigen::Vector2d x(0.4, -0.3);
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.2);
  for (const auto& model : models) {
    BOOST_TEST_CONTEXT(*model) {
      constraints->changeConstraintStatus("running", false);
      const auto data = model->createData();
      model->calc(data, x, u);
      BOOST_CHECK_EQUAL(data->g.size(), 2);

      constraints->changeConstraintStatus("running", true);
      model->calc(data, x, u);
      model->calcDiff(data, x, u);
      BOOST_REQUIRE_EQUAL(data->g.size(), 3);
      BOOST_CHECK(data->g.isApprox(Eigen::Vector3d(101., 102., u[0])));
      BOOST_REQUIRE_EQUAL(data->h.size(), 3);
      BOOST_CHECK_EQUAL(data->h[0], 201.);
      BOOST_CHECK(data->h.tail(2).isApprox(x));
      BOOST_CHECK(data->Gx.row(0).isConstant(301.));
      BOOST_CHECK(data->Gx.row(1).isConstant(302.));
      BOOST_CHECK(data->Gu.col(0).isApprox(Eigen::Vector3d(401., 402., 1.)));
      BOOST_CHECK(data->Hx.row(0).isConstant(501.));
      BOOST_CHECK(data->Hx.bottomRows(2).isIdentity());
      BOOST_CHECK((model->get_g_lb().head(2).array() ==
                   -std::numeric_limits<double>::infinity())
                      .all());
      BOOST_CHECK(model->get_g_ub().head(2).isZero());
      BOOST_CHECK_EQUAL(model->get_g_lb()[2], -0.4);
      BOOST_CHECK_EQUAL(model->get_g_ub()[2], 0.6);

      data->Fu.setConstant(11.);
      data->Lu.setConstant(12.);
      data->Lxu.setConstant(13.);
      data->Luu.setConstant(14.);
      data->Gu.setConstant(16.);
      data->Hu.setConstant(17.);
      model->calc(data, x);
      model->calcDiff(data, x);
      BOOST_CHECK_EQUAL(data->g.size(), 0);
      BOOST_CHECK(data->h.isApprox(x));
      BOOST_CHECK(data->Hx.isIdentity());
      BOOST_CHECK(data->xnext.isApprox(x));
      BOOST_CHECK(data->Fu.isConstant(11.));
      BOOST_CHECK(data->Lu.isConstant(12.));
      BOOST_CHECK(data->Lxu.isConstant(13.));
      BOOST_CHECK(data->Luu.isConstant(14.));
      BOOST_CHECK(data->Gu.isConstant(16.));
      BOOST_CHECK(data->Hu.isConstant(17.));

      constraints->changeConstraintStatus("running", false);
      model->calc(data, x, u);
      model->calcDiff(data, x, u);
      BOOST_CHECK_EQUAL(data->g.size(), 2);
      BOOST_CHECK_EQUAL(data->Gu.rows(), 2);
    }
  }
}

// These models are evaluated at p = 0.2, with both the acceleration and
// the cost residual depending linearly on p.
class RKLinearDynamics : public crocoddyl::DynamicsModelAbstract {
 public:
  CROCODDYL_BASE_DERIVED_CAST(crocoddyl::DynamicsModelBase, RKLinearDynamics)

  explicit RKLinearDynamics(const std::shared_ptr<StateAbstract>& state)
      : crocoddyl::DynamicsModelAbstract(
            state, crocoddyl::DynamicsType::ContinuousControl, 1, 1) {}

  void calc(const std::shared_ptr<DynamicsDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>& u) override {
    data->vdot[0] = -2. * x[0] + 0.7 * x[1] + u[0] + 0.2;
  }

  void calcDiff_xu(const std::shared_ptr<DynamicsDataAbstract>& data,
                   const Eigen::Ref<const VectorXs>&,
                   const Eigen::Ref<const VectorXs>&) override {
    data->Fx << -2., 0.7;
    data->Fu << 1.;
  }

  void calcDiff_p(const std::shared_ptr<DynamicsDataAbstract>& data,
                  const Eigen::Ref<const VectorXs>&,
                  const Eigen::Ref<const VectorXs>&) override {
    data->Fp << 1.;
  }
};

class RKLinearResidual : public crocoddyl::ResidualModelAbstract {
 public:
  explicit RKLinearResidual(const std::shared_ptr<StateAbstract>& state)
      : crocoddyl::ResidualModelAbstract(state, 1, 1, false, true, true, 1) {}

  void calc(const std::shared_ptr<ResidualDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>& u) override {
    data->r[0] = x[1] + u[0] + 0.2;
  }

  void calcDiff(const std::shared_ptr<ResidualDataAbstract>& data,
                const Eigen::Ref<const VectorXs>&,
                const Eigen::Ref<const VectorXs>&) override {
    data->Rx << 0., 1.;
    data->Ru << 1.;
    data->Rp << 1.;
  }
};

void test_integrator_control_derivatives() {
  using namespace crocoddyl;
  const auto state = std::make_shared<StateVector>(2);
  const auto dynamics = std::make_shared<RKLinearDynamics>(state);
  const auto costs = std::make_shared<CostModelSum>(state, 1, 1);
  const auto residual = std::make_shared<RKLinearResidual>(state);
  costs->addCost("quadratic",
                 std::make_shared<CostModelResidual>(state, residual), 1.);
  const auto control = std::make_shared<ControlParametrizationModelPolyOne>(1);
  const auto time = std::make_shared<IntegratorTime>(0.25);
  const Eigen::Vector2d x(0.4, -0.3);
  const Eigen::Vector2d u(0.8, 0.6);
  const double step = 1e-6;
  const double tolerance = 1e-8;
  for (const auto type : {two, three, four}) {
    IntegratedActionModelRK rk(dynamics, costs, nullptr, control, time, type);
    const auto data = rk.createData();
    const auto plus = rk.createData();
    const auto minus = rk.createData();
    BOOST_TEST_CONTEXT("RK" << rk.get_ni()) {
      BOOST_REQUIRE(rk.checkData(data));
      rk.calc(data, x, u);
      rk.calcDiff(data, x, u);
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        const Eigen::Vector2d dx = step * Eigen::Vector2d::Unit(i);
        rk.calc(plus, x + dx, u);
        rk.calcDiff(plus, x + dx, u);
        rk.calc(minus, x - dx, u);
        rk.calcDiff(minus, x - dx, u);
        BOOST_CHECK(data->Fx.col(i).isApprox(
            (plus->xnext - minus->xnext) / (2. * step), tolerance));
        BOOST_CHECK_SMALL(
            data->Lpx(0, i) - (plus->Lp[0] - minus->Lp[0]) / (2. * step),
            tolerance);
      }
      for (Eigen::Index i = 0; i < u.size(); ++i) {
        const Eigen::Vector2d du = step * Eigen::Vector2d::Unit(i);
        rk.calc(plus, x, u + du);
        rk.calcDiff(plus, x, u + du);
        rk.calc(minus, x, u - du);
        rk.calcDiff(minus, x, u - du);
        BOOST_CHECK_SMALL(
            data->Lpu(0, i) - (plus->Lp[0] - minus->Lp[0]) / (2. * step),
            tolerance);
        BOOST_CHECK(data->Luu.col(i).isApprox(
            (plus->Lu - minus->Lu) / (2. * step), tolerance));
      }
    }
  }

  IntegratedActionModelEuler euler(dynamics, costs, nullptr, control, time);
  const auto data = euler.createData();
  euler.calc(data, x, u);
  euler.calcDiff(data, x, u);
  BOOST_CHECK(data->Fu.col(1).isZero());
  BOOST_CHECK_EQUAL(data->Lu[1], 0.);
  BOOST_CHECK(data->Luu.col(1).isZero());
  BOOST_CHECK(data->Luu.row(1).isZero());
}

void test_rk_differential_numdiff() {
  const auto lqr =
      std::make_shared<crocoddyl::DifferentialActionModelLQR>(1, 1);
  const auto differential =
      std::make_shared<crocoddyl::DifferentialActionModelNumDiff>(lqr);
  CROCODDYL_DISABLE_WARNING_DEPRECATED
  const auto rk = std::make_shared<crocoddyl::IntegratedActionModelRK>(
      differential, crocoddyl::three, 0.25);
  CROCODDYL_ENABLE_WARNING_DEPRECATED
  const auto data = rk->createData();
  crocoddyl::ActionModelNumDiff numdiff(rk);
  const auto numerical = numdiff.createData();
  const Eigen::Vector2d x(0.4, -0.3);
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.8);

  BOOST_REQUIRE(rk->checkData(data));
  rk->calc(data, x, u);
  rk->calcDiff(data, x, u);
  numdiff.calc(numerical, x, u);
  numdiff.calcDiff(numerical, x, u);
  BOOST_CHECK(data->Fx.isApprox(numerical->Fx, 1e-7));
}

template <typename Scalar>
void check_nonzero_parameter_derivatives(
    const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar>>& model,
    const std::shared_ptr<crocoddyl::ParameterManagerTpl<Scalar>>& manager,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& p,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& x,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& u) {
  crocoddyl::ActionModelNumDiffTpl<Scalar> numdiff(model, manager);
  const auto numerical = numdiff.createData();
  const auto data = model->createData();
  model->set_params(data, manager);
  model->update_p(data, p);
  numdiff.update_p(numerical, p);
  model->calc(data, x, u);
  model->calcDiff(data, x, u);
  numdiff.calc(numerical, x, u);
  numdiff.calcDiff(numerical, x, u);

  BOOST_CHECK_GT(data->Fp.norm(), Scalar(0));
  BOOST_CHECK_GT(data->Lp.norm(), Scalar(0));
  BOOST_CHECK_GT(data->Lpp.norm(), Scalar(0));
  BOOST_CHECK_GT(data->Lpx.norm(), Scalar(0));
  if (u.size() != 0) {
    BOOST_CHECK_GT(data->Lpu.norm(), Scalar(0));
  }
  BOOST_CHECK_GT(data->Gp.norm(), Scalar(0));
  BOOST_CHECK_GT(data->Hp.norm(), Scalar(0));

  const Scalar tol =
      std::is_same<Scalar, float>::value ? Scalar(5e-2) : Scalar(5e-5);
  BOOST_CHECK_MESSAGE((data->Fp - numerical->Fp).isZero(tol),
                      "Fp error " << (data->Fp - numerical->Fp).norm());
  BOOST_CHECK_MESSAGE((data->Lp - numerical->Lp).isZero(tol),
                      "Lp error " << (data->Lp - numerical->Lp).norm());
  BOOST_CHECK_MESSAGE((data->Gp - numerical->Gp).isZero(tol),
                      "Gp error " << (data->Gp - numerical->Gp).norm());
  BOOST_CHECK_MESSAGE((data->Hp - numerical->Hp).isZero(tol),
                      "Hp error " << (data->Hp - numerical->Hp).norm());
  const Scalar hessian_tol = Scalar(4) * tol;
  BOOST_CHECK_MESSAGE((data->Lpp - numerical->Lpp).isZero(hessian_tol),
                      "Lpp error " << (data->Lpp - numerical->Lpp).norm());
  BOOST_CHECK_MESSAGE((data->Lpx - numerical->Lpx).isZero(hessian_tol),
                      "Lpx error " << (data->Lpx - numerical->Lpx).norm());
  BOOST_CHECK_MESSAGE((data->Lpu - numerical->Lpu).isZero(hessian_tol),
                      "Lpu error " << (data->Lpu - numerical->Lpu).norm());

  model->update_p(data, p);
  model->calc(data, x, u);
  model->calcDiff(data, x, u);
  const bool malloc_allowed = Eigen::internal::is_malloc_allowed();
  try {
    Eigen::internal::set_is_malloc_allowed(false);
    model->update_p(data, p);
    model->calc(data, x, u);
    model->calcDiff(data, x, u);
    Eigen::internal::set_is_malloc_allowed(malloc_allowed);
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_allowed);
    throw;
  }
  model->calc(data, x);
  model->calcDiff(data, x);
  BOOST_CHECK(data->Fp.isZero());
  BOOST_CHECK_EQUAL(data->Gp.rows(), model->get_ng_T());
  BOOST_CHECK_EQUAL(data->Hp.rows(), model->get_nh_T());

  using Other = typename std::conditional<std::is_same<Scalar, float>::value,
                                          double, float>::type;
  const auto casted = model->template cast<Other>();
  const auto casted_data = casted->createData();
  std::shared_ptr<crocoddyl::ParameterManagerTpl<Other>> casted_manager;
  if (const auto integrator = std::dynamic_pointer_cast<
          crocoddyl::IntegratedActionModelAbstractTpl<Other>>(casted)) {
    casted_manager = integrator->get_params();
    BOOST_REQUIRE(casted_manager != nullptr);
    const auto time_param =
        std::dynamic_pointer_cast<crocoddyl::IntegratorTimeoptParamsTpl<Other>>(
            casted_manager->get_action_params().at("time")->get_param());
    BOOST_REQUIRE(time_param != nullptr);
    BOOST_CHECK(time_param->get_integrator_time() ==
                integrator->get_integrator_time());
  } else {
    const auto discrete =
        std::dynamic_pointer_cast<crocoddyl::DiscretizedActionModelTpl<Other>>(
            casted);
    BOOST_REQUIRE(discrete != nullptr);
    casted_manager = discrete->get_params();
    BOOST_REQUIRE(casted_manager != nullptr);
  }
  BOOST_CHECK_EQUAL(casted_manager->get_np_action(), manager->get_np_action());
  BOOST_CHECK_EQUAL(casted_manager->get_np_dynamics(),
                    manager->get_np_dynamics());
  BOOST_CHECK(!casted_manager->getParamStatus("inactive"));
  const auto inertia =
      std::dynamic_pointer_cast<crocoddyl::MultibodyInertialParamsTpl<Other>>(
          casted_manager->get_dynamics_params().at("inertia")->get_param());
  BOOST_REQUIRE(inertia != nullptr);
  BOOST_CHECK(inertia->get_state() == casted->get_state());
  casted->update_p(casted_data, p.template cast<Other>());
  casted->calc(casted_data, x.template cast<Other>(), u.template cast<Other>());
  casted->calcDiff(casted_data, x.template cast<Other>(),
                   u.template cast<Other>());
  BOOST_CHECK_EQUAL(casted_data->Fp.cols(), p.size());
  BOOST_CHECK_EQUAL(casted_data->Gp.cols(), p.size());
  BOOST_CHECK_EQUAL(casted_data->Hp.cols(), p.size());
}

template <typename Scalar>
void test_parameterized_integration_backends() {
  using namespace crocoddyl;
  using Action = ActionModelAbstractTpl<Scalar>;
  using Vector = typename MathBaseTpl<Scalar>::VectorXs;
  using ResidualCost = CostModelResidualTpl<Scalar>;
  using ResidualConstraint = ConstraintModelResidualTpl<Scalar>;
  using Manager = ParameterManagerTpl<Scalar>;
  using Time = IntegratorTimeTpl<Scalar>;
  using TimeParams = IntegratorTimeoptParamsTpl<Scalar>;

  const auto continuous =
      DynamicsModelFactory()
          .create(DynamicsModelTypes::DynamicsModelFreeFwd_TalosArm)
          .dynamics->template cast<Scalar>();
  const auto impulse = ActionModelFactory()
                           .create_discretized()
                           ->get_dynamics()
                           ->template cast<Scalar>();
  for (const auto& dynamics : {continuous, impulse}) {
    const auto state = std::static_pointer_cast<StateMultibodyTpl<Scalar>>(
        dynamics->get_state());
    const auto manager = std::make_shared<Manager>(state);
    const auto time = std::make_shared<Time>(Scalar(0.02), true);
    const bool discrete =
        dynamics->get_dyn_type() == DynamicsType::DiscreteTime;
    manager->addParam("inactive",
                      std::make_shared<LQRParamsTpl<Scalar>>(state, 1), false);
    if (!discrete) {
      manager->addParam("time", std::make_shared<TimeParams>(state, time));
    }
    const std::vector<std::string> joints{state->get_pinocchio()->names[1]};
    manager->addParam(
        "inertia",
        std::make_shared<MultibodyInertialParamsTpl<Scalar>>(
            state, std::make_shared<ExpEigenValueParametrizationTpl<Scalar>>(),
            joints));
    const auto nu = dynamics->get_nu();
    const auto np = manager->get_np();
    const auto costs = std::make_shared<CostModelSumTpl<Scalar>>(state, nu, np);
    const auto constraints =
        std::make_shared<ConstraintModelManagerTpl<Scalar>>(state, nu, np);
    const auto residual =
        std::make_shared<IntegrationParameterResidualTpl<Scalar>>(state, nu,
                                                                  np);
    costs->addCost("parameters",
                   std::make_shared<ResidualCost>(state, residual),
                   Scalar(0.7));
    constraints->addConstraint(
        "inequality", std::make_shared<ResidualConstraint>(
                          state, residual, Vector::Constant(1, Scalar(-10)),
                          Vector::Constant(1, Scalar(10)), false));
    constraints->addConstraint("equality", std::make_shared<ResidualConstraint>(
                                               state, residual, false));
    constraints->addConstraint("terminal", std::make_shared<ResidualConstraint>(
                                               state, residual, true));

    Vector p = manager->zero();
    p[p.size() - 1] += Scalar(0.08);
    std::vector<std::shared_ptr<Action>> models;
    if (discrete) {
      p[0] += Scalar(0.04);
      const auto model = std::make_shared<DiscretizedActionModelTpl<Scalar>>(
          dynamics, costs, constraints);
      const auto time_manager = std::make_shared<Manager>(state);
      time_manager->addParam("time", std::make_shared<TimeParams>(state, time));
      BOOST_CHECK_THROW(model->set_params(model->createData(), time_manager),
                        Exception);
      models.push_back(model);
    } else {
      using std::log;
      // Keep stage curvature small when comparing RK's Gauss-Newton terms
      // against finite differences of the cost.
      p[0] = log(Scalar(5e-4));
      models.push_back(std::make_shared<IntegratedActionModelEulerTpl<Scalar>>(
          dynamics, costs, constraints, nullptr, time));
      for (const auto type : {two, three, four}) {
        models.push_back(std::make_shared<IntegratedActionModelRKTpl<Scalar>>(
            dynamics, costs, constraints, nullptr, time, type));
      }
    }
    const Vector x0 = state->zero();
    const Vector dx =
        Vector::LinSpaced(state->get_ndx(), Scalar(-0.08), Scalar(0.12));
    Vector x(state->get_nx());
    state->integrate(x0, dx, x);
    const Vector u = Vector::LinSpaced(nu, Scalar(-0.12), Scalar(0.18));
    for (const auto& model : models) {
      BOOST_TEST_CONTEXT(*model) {
        check_nonzero_parameter_derivatives<Scalar>(model, manager, p, x, u);
      }
    }
  }
}

void register_action_integration_unit_tests() {
  test_suite* ts = BOOST_TEST_SUITE("integration_regressions");
  ts->add(BOOST_TEST_CASE(&test_integrator_constraint_layout));
  ts->add(BOOST_TEST_CASE(&test_integrator_control_derivatives));
  ts->add(BOOST_TEST_CASE(&test_rk_differential_numdiff));
  ts->add(BOOST_TEST_CASE(&test_parameterized_integration_backends<double>));
  ts->add(BOOST_TEST_CASE(&test_parameterized_integration_backends<float>));
  framework::master_test_suite().add(ts);
}

void test_discretized_dynamics_forwarding() {
  const auto model = ActionModelFactory().create_discretized();
  const auto data = model->createData();
  const auto discrete_data =
      std::static_pointer_cast<crocoddyl::DiscretizedActionData>(data);
  const auto state = model->get_state();
  const Eigen::VectorXd x0 = state->zero();
  const Eigen::VectorXd dx =
      Eigen::VectorXd::LinSpaced(state->get_ndx(), -0.08, 0.12);
  Eigen::VectorXd x(state->get_nx());
  state->integrate(x0, dx, x);
  const Eigen::VectorXd u;
  model->calc(data, x, u);
  model->calcDiff(data, x, u);
  BOOST_CHECK(data->xnext.isApprox(discrete_data->dynamics->vdot));
  BOOST_CHECK_EQUAL(data->cost, discrete_data->costs->cost);
  BOOST_CHECK(data->Lx.isApprox(discrete_data->costs->Lx));
  BOOST_CHECK(data->Lxx.isApprox(discrete_data->costs->Lxx));
}

void register_discretized_action_unit_tests() {
  test_suite* ts = BOOST_TEST_SUITE("test_discretized_action");
  ts->add(make_test_case(
      [] { test_check_data(ActionModelFactory().create_discretized()); },
      "check_data", __FILE__, __LINE__));
  ts->add(make_test_case(
      [] { test_calc(ActionModelFactory().create_discretized()); }, "calc",
      __FILE__, __LINE__));
  ts->add(make_test_case(
      [] {
        test_partial_derivatives_against_numdiff(
            ActionModelFactory().create_discretized());
      },
      "partial_derivatives", __FILE__, __LINE__));
  ts->add(BOOST_TEST_CASE(&test_discretized_dynamics_forwarding));
  framework::master_test_suite().add(ts);
}

}  // namespace

bool init_function() {
  register_action_base_parameter_unit_tests();

  for (size_t i = 0; i < ActionModelTypes::all.size(); ++i) {
    register_action_model_unit_tests(ActionModelTypes::all[i]);
  }

  for (std::vector<DynamicsModelTypes::Type>::const_iterator it =
           DynamicsModelTypes::all.begin();
       it != DynamicsModelTypes::all.end(); ++it) {
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorEuler,
                                     ControlTypes::PolyZero);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK2,
                                     ControlTypes::PolyZero);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK2,
                                     ControlTypes::PolyOne);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK3,
                                     ControlTypes::PolyZero);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK3,
                                     ControlTypes::PolyOne);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK3,
                                     ControlTypes::PolyTwoRK3);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK4,
                                     ControlTypes::PolyZero);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK4,
                                     ControlTypes::PolyOne);
    register_action_model_unit_tests(*it, IntegratorTypes::IntegratorRK4,
                                     ControlTypes::PolyTwoRK4);
  }

  register_lqr_unit_tests();
  register_action_integration_unit_tests();
  register_discretized_action_unit_tests();
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
