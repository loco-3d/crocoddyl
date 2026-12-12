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
  crocoddyl::IntegratedActionModelRK rk(differential, crocoddyl::three, 0.25);
  CROCODDYL_ENABLE_WARNING_DEPRECATED
  const auto data = rk.createData();
  const auto plus = rk.createData();
  const auto minus = rk.createData();
  const Eigen::Vector2d x(0.4, -0.3);
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.8);
  const double step = 1e-6;

  BOOST_REQUIRE(rk.checkData(data));
  rk.calc(data, x, u);
  rk.calcDiff(data, x, u);
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const Eigen::Vector2d dx = step * Eigen::Vector2d::Unit(i);
    rk.calc(plus, x + dx, u);
    rk.calc(minus, x - dx, u);
    BOOST_CHECK(data->Fx.col(i).isApprox(
        (plus->xnext - minus->xnext) / (2. * step), 1e-7));
  }
}

template <typename Scalar>
Scalar parameter_step() {
  return std::is_same<Scalar, float>::value ? Scalar(2e-3) : Scalar(1e-6);
}

template <typename Scalar>
void check_nonzero_parameter_derivatives(
    const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar>>& model,
    const std::shared_ptr<crocoddyl::ParameterManagerTpl<Scalar>>& manager,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& p,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& x,
    const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs& u) {
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::MatrixXs MatrixXs;
  const auto data = model->createData();
  model->set_params(data, manager);
  model->update_p(data, p);
  model->calc(data, x, u);
  model->calcDiff(data, x, u);

  const MatrixXs Fp = data->Fp;
  const VectorXs Lp = data->Lp;
  const MatrixXs Lpp = data->Lpp;
  const MatrixXs Lpx = data->Lpx;
  const MatrixXs Lpu = data->Lpu;
  const MatrixXs Gp = data->Gp;
  const MatrixXs Hp = data->Hp;
  BOOST_CHECK_GT(Fp.norm(), Scalar(0));
  BOOST_CHECK_GT(Lp.norm(), Scalar(0));
  BOOST_CHECK_GT(Lpp.norm(), Scalar(0));
  BOOST_CHECK_GT(Lpx.norm(), Scalar(0));
  if (u.size() != 0) {
    BOOST_CHECK_GT(Lpu.norm(), Scalar(0));
  }
  BOOST_CHECK_GT(Gp.norm(), Scalar(0));
  BOOST_CHECK_GT(Hp.norm(), Scalar(0));

  const Scalar eps = parameter_step<Scalar>();
  MatrixXs Fp_num = MatrixXs::Zero(Fp.rows(), Fp.cols());
  VectorXs Lp_num = VectorXs::Zero(Lp.size());
  MatrixXs Lpp_num = MatrixXs::Zero(Lpp.rows(), Lpp.cols());
  MatrixXs Gp_num = MatrixXs::Zero(Gp.rows(), Gp.cols());
  MatrixXs Hp_num = MatrixXs::Zero(Hp.rows(), Hp.cols());
  for (Eigen::Index ip = 0; ip < p.size(); ++ip) {
    VectorXs pm = p;
    VectorXs pp = p;
    pm[ip] -= eps;
    pp[ip] += eps;
    model->update_p(data, pm);
    model->calc(data, x, u);
    const VectorXs xm = data->xnext;
    const Scalar cm = data->cost;
    const VectorXs gm = data->g;
    const VectorXs hm = data->h;
    model->calcDiff(data, x, u);
    const VectorXs lpm = data->Lp;
    model->update_p(data, pp);
    model->calc(data, x, u);
    const VectorXs xp = data->xnext;
    const Scalar cp = data->cost;
    const VectorXs gp = data->g;
    const VectorXs hp = data->h;
    model->calcDiff(data, x, u);
    VectorXs dx(model->get_state()->get_ndx());
    model->get_state()->diff(xm, xp, dx);
    Fp_num.col(ip) = dx / (Scalar(2) * eps);
    Lp_num[ip] = (cp - cm) / (Scalar(2) * eps);
    Lpp_num.col(ip) = (data->Lp - lpm) / (Scalar(2) * eps);
    Gp_num.col(ip) = (gp - gm) / (Scalar(2) * eps);
    Hp_num.col(ip) = (hp - hm) / (Scalar(2) * eps);
  }

  model->update_p(data, p);
  MatrixXs Lpx_num = MatrixXs::Zero(Lpx.rows(), Lpx.cols());
  for (Eigen::Index ix = 0; ix < Lpx.cols(); ++ix) {
    VectorXs dx = VectorXs::Zero(model->get_state()->get_ndx());
    dx[ix] = eps;
    VectorXs xm(model->get_state()->get_nx());
    VectorXs xp(model->get_state()->get_nx());
    model->get_state()->integrate(x, -dx, xm);
    model->get_state()->integrate(x, dx, xp);
    model->calc(data, xm, u);
    model->calcDiff(data, xm, u);
    const VectorXs lpm = data->Lp;
    model->calc(data, xp, u);
    model->calcDiff(data, xp, u);
    Lpx_num.col(ix) = (data->Lp - lpm) / (Scalar(2) * eps);
  }
  MatrixXs Lpu_num = MatrixXs::Zero(Lpu.rows(), Lpu.cols());
  for (Eigen::Index iu = 0; iu < Lpu.cols(); ++iu) {
    VectorXs um = u;
    VectorXs up = u;
    um[iu] -= eps;
    up[iu] += eps;
    model->calc(data, x, um);
    model->calcDiff(data, x, um);
    const VectorXs lpm = data->Lp;
    model->calc(data, x, up);
    model->calcDiff(data, x, up);
    Lpu_num.col(iu) = (data->Lp - lpm) / (Scalar(2) * eps);
  }

  const Scalar tol =
      std::is_same<Scalar, float>::value ? Scalar(5e-2) : Scalar(5e-5);
  BOOST_CHECK_MESSAGE((Fp - Fp_num).isZero(tol),
                      "Fp error " << (Fp - Fp_num).norm());
  BOOST_CHECK_MESSAGE((Lp - Lp_num).isZero(tol),
                      "Lp error " << (Lp - Lp_num).norm());
  BOOST_CHECK_MESSAGE((Lpp - Lpp_num).isZero(Scalar(4) * tol),
                      "Lpp error " << (Lpp - Lpp_num).norm());
  BOOST_CHECK_MESSAGE((Lpx - Lpx_num).isZero(Scalar(4) * tol),
                      "Lpx error " << (Lpx - Lpx_num).norm());
  BOOST_CHECK_MESSAGE((Lpu - Lpu_num).isZero(Scalar(4) * tol),
                      "Lpu error " << (Lpu - Lpu_num).norm());
  BOOST_CHECK_MESSAGE((Gp - Gp_num).isZero(tol),
                      "Gp error " << (Gp - Gp_num).norm());
  BOOST_CHECK_MESSAGE((Hp - Hp_num).isZero(tol),
                      "Hp error " << (Hp - Hp_num).norm());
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
      // against finite differences of the gradient.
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

  register_action_integration_unit_tests();
  register_discretized_action_unit_tests();
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
