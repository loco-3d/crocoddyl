///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <algorithm>
#include <cmath>
#include <limits>
#include <pinocchio/algorithm/contact-dynamics.hpp>
#include <sstream>
#include <type_traits>

#include "crocoddyl/core/actions/lqr.hpp"
#include "crocoddyl/core/costs/cost-sum.hpp"
#include "crocoddyl/core/costs/residual.hpp"
#include "crocoddyl/core/numdiff/dynamics.hpp"
#include "crocoddyl/core/numdiff/observer.hpp"
#include "crocoddyl/core/observer/discretized.hpp"
#include "crocoddyl/core/observer/euler.hpp"
#include "crocoddyl/core/observer/rk.hpp"
#include "crocoddyl/core/params/parameter-manager.hpp"
#include "crocoddyl/core/states/euclidean.hpp"
#include "crocoddyl/multibody/actuations/joint-friction.hpp"
#include "crocoddyl/multibody/actuations/multibody.hpp"
#include "crocoddyl/multibody/dynamics/constrained-forward.hpp"
#include "crocoddyl/multibody/dynamics/constrained-inverse.hpp"
#include "crocoddyl/multibody/dynamics/impulse-forward.hpp"
#include "crocoddyl/multibody/implicit-constraints/bilateral-contact.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "crocoddyl/multibody/params/actuation.hpp"
#include "crocoddyl/multibody/params/inertial.hpp"
#include "crocoddyl/multibody/residuals/power.hpp"
#include "crocoddyl/multibody/residuals/state.hpp"
#include "factory/observer.hpp"
#include "factory/state.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;

namespace {

using crocoddyl::ActuationModelMultibody;
using crocoddyl::ContactModel;
using crocoddyl::CostModelSum;
using crocoddyl::DynamicsDataConstrainedForward;
using crocoddyl::DynamicsModelConstrainedForward;
using crocoddyl::DynamicsModelConstrainedInverse;
using crocoddyl::ImplicitConstraintModelMultiple;
using crocoddyl::IntegratedObserverDataAbstract;
using crocoddyl::IntegratedObserverDataEuler;
using crocoddyl::IntegratedObserverDataRK;
using crocoddyl::IntegratedObserverModelEuler;
using crocoddyl::IntegratedObserverModelRK;
using crocoddyl::ObserverDataNumDiff;
using crocoddyl::ObserverModelNumDiff;
using crocoddyl::StateMultibody;
using crocoddyl::unittest::IntegratorTypes;
using crocoddyl::unittest::ObserverModelFactory;
using crocoddyl::unittest::StateModelFactory;
using crocoddyl::unittest::StateModelTypes;

template <typename Evaluate>
void check_no_allocation(const Evaluate& evaluate,
                         const std::size_t iterations = 100) {
  // Eigen's parallel matrix multiplication allocates a packing buffer.
  const int eigen_threads = Eigen::nbThreads();
  Eigen::setNbThreads(1);
  const bool malloc_was_allowed = Eigen::internal::is_malloc_allowed();
  Eigen::internal::set_is_malloc_allowed(false);
  try {
    for (std::size_t i = 0; i < iterations; ++i) {
      evaluate();
    }
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
    Eigen::setNbThreads(eigen_threads);
    throw;
  }
  Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
  Eigen::setNbThreads(eigen_threads);
}

void test_observer_euler_matches_manual_discretization() {
  const auto model =
      ObserverModelFactory().create(IntegratorTypes::IntegratorEuler);
  const auto& dynamics = model->get_dynamics();
  const std::shared_ptr<IntegratedObserverDataEuler> data =
      std::dynamic_pointer_cast<IntegratedObserverDataEuler>(
          model->createData());
  BOOST_REQUIRE(data != nullptr);
  BOOST_REQUIRE(data->dynamics != nullptr);
  BOOST_CHECK(data->dynamics->projection != nullptr);
  const crocoddyl::DataCollectorObserver* shared =
      dynamic_cast<const crocoddyl::DataCollectorObserver*>(
          data->dynamics->shared);
  BOOST_REQUIRE(shared != nullptr);
  BOOST_CHECK(shared->hasObserverData());
  BOOST_CHECK(shared->xnext == &data->xnext);
  BOOST_CHECK(shared->int_Fx == &data->Fx);
  BOOST_CHECK(shared->int_Fu == &data->Fu);
  BOOST_CHECK(shared->int_Fp == &data->Fp);
  BOOST_CHECK(shared->dissipative_E == &data->dissipative_E);
  BOOST_CHECK(shared->Ex == &data->Ex);
  BOOST_CHECK(shared->Eu == &data->Eu);
  BOOST_CHECK(shared->Ep == &data->Ep);

  const std::shared_ptr<StateMultibody> state =
      std::dynamic_pointer_cast<StateMultibody>(model->get_state());
  BOOST_REQUIRE(state != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd w = Eigen::VectorXd::Random(model->get_nu());
  model->calc(data, x, w);

  const std::shared_ptr<DynamicsDataConstrainedForward> dyn_data =
      std::dynamic_pointer_cast<DynamicsDataConstrainedForward>(
          dynamics->createData());
  BOOST_REQUIRE(dyn_data != nullptr);
  BOOST_CHECK(dyn_data->projection == nullptr);
  dynamics->calc(dyn_data, x, w.tail(dynamics->get_nu()));

  const std::size_t nv = state->get_nv();
  const std::size_t ndx = state->get_ndx();
  const std::size_t dynamics_nu = dynamics->get_nu();
  const double dt = model->get_dt();
  Eigen::VectorXd expected_dx(state->get_ndx());
  expected_dx.head(nv).noalias() = x.tail(nv) * dt + dyn_data->vdot * dt * dt;
  expected_dx.tail(nv).noalias() = dyn_data->vdot * dt;
  expected_dx += w.head(state->get_ndx());
  Eigen::VectorXd expected_xnext(state->get_nx());
  state->integrate(x, expected_dx, expected_xnext);

  BOOST_CHECK(data->dx.isApprox(expected_dx, 1e-12));
  BOOST_CHECK(data->xnext.isApprox(expected_xnext, 1e-12));
  BOOST_CHECK(
      data->dissipative_E.isApprox(dyn_data->dissipative_P * dt, 1e-12));

  model->calcDiff(data, x, w);
  dynamics->calcDiff(dyn_data, x, w.tail(dynamics_nu));

  Eigen::MatrixXd expected_Fx = Eigen::MatrixXd::Zero(ndx, ndx);
  expected_Fx.topRows(nv).noalias() = dyn_data->Fx * dt * dt;
  expected_Fx.bottomRows(nv).noalias() = dyn_data->Fx * dt;
  expected_Fx.topRightCorner(nv, nv).diagonal().array() += dt;
  state->JintegrateTransport(x, data->dx, expected_Fx, crocoddyl::second);
  state->Jintegrate(x, data->dx, expected_Fx, expected_Fx, crocoddyl::first,
                    crocoddyl::addto);

  Eigen::MatrixXd expected_Fu = Eigen::MatrixXd::Zero(ndx, model->get_nu());
  const Eigen::MatrixXd Jdx =
      state->Jintegrate_Js(x, data->dx, crocoddyl::second)[0];
  expected_Fu.leftCols(ndx) = Jdx;
  Eigen::MatrixXd ddx_du(ndx, dynamics_nu);
  ddx_du.topRows(nv).noalias() = dyn_data->Fu * dt * dt;
  ddx_du.bottomRows(nv).noalias() = dyn_data->Fu * dt;
  expected_Fu.rightCols(dynamics_nu).noalias() = Jdx * ddx_du;

  BOOST_CHECK(data->Fx.isApprox(expected_Fx, 1e-10));
  BOOST_CHECK(data->Fu.isApprox(expected_Fu, 1e-10));
  BOOST_CHECK(data->Fp.isZero(1e-12));
  Eigen::MatrixXd expected_Ex = Eigen::MatrixXd::Zero(1, ndx);
  expected_Ex.rightCols(nv) = dyn_data->dP_dv * dt;
  BOOST_CHECK(data->Ex.isApprox(expected_Ex, 1e-12));
  BOOST_CHECK(data->Eu.isZero(1e-12));
  BOOST_CHECK(data->Ep.isApprox(dyn_data->dP_dp * dt, 1e-12));
}

void test_observer_terminal_path(const IntegratorTypes::Type type) {
  const auto model = ObserverModelFactory().create(type);
  const auto data = std::dynamic_pointer_cast<IntegratedObserverDataAbstract>(
      model->createData());
  BOOST_REQUIRE(data != nullptr);
  const crocoddyl::DataCollectorObserver* shared =
      dynamic_cast<const crocoddyl::DataCollectorObserver*>(
          data->dynamics->shared);
  BOOST_REQUIRE(shared != nullptr);
  BOOST_CHECK_EQUAL(shared->hasObserverData(),
                    type == IntegratorTypes::IntegratorEuler);
  const auto& state = model->get_state();

  const Eigen::VectorXd x = state->rand();
  model->calc(data, x);
  model->calcDiff(data, x);

  BOOST_CHECK(data->xnext.isApprox(x, 1e-12));
  BOOST_CHECK(data->dx.isZero(1e-12));
  BOOST_CHECK(data->Fx.isApprox(
      Eigen::MatrixXd::Identity(state->get_ndx(), state->get_ndx()), 1e-12));
  BOOST_CHECK(data->Fu.isZero(1e-12));
  BOOST_CHECK(data->Fp.isZero(1e-12));
  BOOST_CHECK(data->dissipative_E.isZero(1e-12));
  BOOST_CHECK(data->Ex.isZero(1e-12));
  BOOST_CHECK(data->Eu.isZero(1e-12));
  BOOST_CHECK(data->Ep.isZero(1e-12));
}

void test_observer_euler_power_cost_uses_integrated_energy() {
  const ObserverModelFactory factory;
  const auto state = std::static_pointer_cast<StateMultibody>(
      StateModelFactory().create(StateModelTypes::StateMultibody_TalosArm));
  const auto dynamics = factory.create_free_dynamics(
      state, std::make_shared<ActuationModelMultibody>(state));
  const std::size_t nu = state->get_ndx() + dynamics->get_nu();
  const auto costs = std::make_shared<CostModelSum>(state, nu);
  costs->addCost(
      "power",
      std::make_shared<crocoddyl::CostModelResidual>(
          state, std::make_shared<crocoddyl::ResidualModelPower>(state, nu, 0)),
      1.);
  const auto model =
      factory.create(IntegratorTypes::IntegratorEuler, dynamics, costs);
  ObserverModelNumDiff model_nd(model);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData();
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data_nd =
      model_nd.createData();

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd w = 5e-2 * Eigen::VectorXd::Random(model->get_nu());

  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  model_nd.calc(data_nd, x, w);
  model_nd.calcDiff(data_nd, x, w);

  const std::shared_ptr<IntegratedObserverDataEuler> observer_data =
      std::dynamic_pointer_cast<IntegratedObserverDataEuler>(data);
  BOOST_REQUIRE(observer_data != nullptr);
  const std::shared_ptr<crocoddyl::CostDataAbstract> power_cost =
      observer_data->costs->costs.at("power");
  BOOST_REQUIRE(power_cost != nullptr);
  BOOST_CHECK_GT(std::abs(power_cost->residual->r[0]), 1e-12);
  BOOST_CHECK_SMALL(data->cost - model->get_dt() * power_cost->cost, 1e-12);

  const double tol = std::pow(model_nd.get_disturbance(), 1. / 3.);
  BOOST_CHECK_SMALL(data->cost - data_nd->cost, tol);
  BOOST_CHECK_MESSAGE(
      (data->Lx - data_nd->Lx).isZero(tol),
      "max|Lx-Lx_nd|=" << (data->Lx - data_nd->Lx).cwiseAbs().maxCoeff()
                       << " tol=" << tol);
  BOOST_CHECK_MESSAGE(
      (data->Lu - data_nd->Lu).isZero(tol),
      "max|Lu-Lu_nd|=" << (data->Lu - data_nd->Lu).cwiseAbs().maxCoeff()
                       << " noise_cols="
                       << (data->Lu.head(state->get_ndx()) -
                           data_nd->Lu.head(state->get_ndx()))
                              .cwiseAbs()
                              .maxCoeff()
                       << " control_cols="
                       << (data->Lu.tail(dynamics->get_nu()) -
                           data_nd->Lu.tail(dynamics->get_nu()))
                              .cwiseAbs()
                              .maxCoeff()
                       << " tol=" << tol);
}

void test_observer_parameter_derivatives(const IntegratorTypes::Type type) {
  const auto [model, params] =
      ObserverModelFactory().create_parameterized(type);
  const bool euler = type == IntegratorTypes::IntegratorEuler;

  ObserverModelNumDiff model_nd(model, params);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData(params->createData());
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data_nd =
      model_nd.createData(params->createData());
  model->set_params(data, params);

  const auto& state = model->get_state();

  const Eigen::VectorXd x = state->rand();
  const double noise_scale = euler ? 1. : 1e-2;
  const Eigen::VectorXd w =
      noise_scale * Eigen::VectorXd::Random(model->get_nu());
  const Eigen::VectorXd p = params->rand();
  const Eigen::VectorXd tau = Eigen::VectorXd::Random(model->get_ntau());

  if (euler) {
    BOOST_CHECK(model->get_tau_meas().isZero());
    BOOST_CHECK_THROW(model->update_tau(Eigen::VectorXd::Zero(tau.size() + 1)),
                      crocoddyl::Exception);
  }
  model->update_tau(tau);
  if (euler) {
    BOOST_CHECK(model->get_tau_meas().isApprox(tau));
    BOOST_CHECK(model->get_dynamics()->get_tau_meas().isApprox(tau));
  }
  model_nd.update_tau(tau);
  model->update_p(data, p);
  model_nd.update_p(data_nd, p);

  const double tol = std::pow(model_nd.get_disturbance(), 1. / 3.);
  BOOST_TEST_CONTEXT("running") {
    model->calc(data, x, w);
    model->calcDiff(data, x, w);
    model_nd.calc(data_nd, x, w);
    model_nd.calcDiff(data_nd, x, w);

    BOOST_CHECK(
        (data->xnext - data_nd->xnext)
            .isZero(std::sqrt(2.0 * std::numeric_limits<double>::epsilon())));
    BOOST_CHECK((data->Fx - data_nd->Fx).isZero(tol));
    BOOST_CHECK((data->Fu - data_nd->Fu).isZero(tol));
    BOOST_CHECK((data->Fp - data_nd->Fp).isZero(tol));
    BOOST_CHECK((data->Lx - data_nd->Lx).isZero(tol));
    BOOST_CHECK((data->Lu - data_nd->Lu).isZero(tol));
    BOOST_CHECK((data->Lp - data_nd->Lp).isZero(tol));
    if (euler) {
      const std::shared_ptr<crocoddyl::ObserverDataAbstract> obs_data =
          std::dynamic_pointer_cast<crocoddyl::ObserverDataAbstract>(data);
      const std::shared_ptr<crocoddyl::ObserverDataAbstract> obs_data_nd =
          std::dynamic_pointer_cast<crocoddyl::ObserverDataAbstract>(data_nd);
      BOOST_REQUIRE(obs_data != nullptr);
      BOOST_REQUIRE(obs_data_nd != nullptr);
      BOOST_CHECK((obs_data->Ex - obs_data_nd->Ex).isZero(tol));
      BOOST_CHECK((obs_data->Eu - obs_data_nd->Eu).isZero(tol));
      BOOST_CHECK((obs_data->Ep - obs_data_nd->Ep).isZero(tol));
    }
  }
  BOOST_TEST_CONTEXT("terminal") {
    model->calc(data, x);
    model->calcDiff(data, x);
    model_nd.calc(data_nd, x);
    model_nd.calcDiff(data_nd, x);

    BOOST_CHECK((data->xnext - x).isZero(tol));
    BOOST_CHECK((data->xnext - data_nd->xnext).isZero(tol));
    BOOST_CHECK((data->Lx - data_nd->Lx).isZero(tol));
    BOOST_CHECK((data->Lp - data_nd->Lp).isZero(tol));
  }
}

void test_observer_constraint_parameter_derivatives(
    const IntegratorTypes::Type type) {
  const auto [model, params] = ObserverModelFactory().create_parameterized(
      type, /*with_parameter_constraints=*/true);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData(params->createData());
  model->set_params(data, params);

  const auto& state = model->get_state();

  const Eigen::VectorXd x = state->rand();
  const double noise_scale =
      type == IntegratorTypes::IntegratorEuler ? 1. : 1e-2;
  const Eigen::VectorXd w =
      noise_scale * Eigen::VectorXd::Random(model->get_nu());
  const Eigen::VectorXd p = params->rand();
  model->update_tau(Eigen::VectorXd::Random(model->get_ntau()));
  model->update_p(data, p);
  model->calc(data, x, w);
  data->Gp.setConstant(42.);
  data->Hp.setConstant(42.);
  model->calcDiff(data, x, w);

  const std::size_t np = params->get_np();
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Gp.cols()), np);
  BOOST_CHECK_EQUAL(static_cast<std::size_t>(data->Hp.cols()), np);
  BOOST_CHECK(data->Gp.bottomRows(np).isApprox(
      Eigen::MatrixXd::Identity(np, np), 1e-12));
  BOOST_CHECK(data->Hp.bottomRows(np).isApprox(
      Eigen::MatrixXd::Identity(np, np), 1e-12));
}

template <typename Scalar>
void check_parameter_constraint_no_malloc(
    crocoddyl::IntegratedObserverModelAbstractTpl<Scalar>& model,
    const std::shared_ptr<crocoddyl::ParameterManagerTpl<Scalar>>& params,
    const Scalar noise_scale, const bool test_terminal) {
  using VectorXs = typename crocoddyl::MathBaseTpl<Scalar>::VectorXs;
  const auto data = model.createData(params->createData());
  model.set_params(data, params);
  const VectorXs x = model.get_state()->rand();
  const VectorXs w = noise_scale * VectorXs::Random(model.get_nu());
  model.update_tau(VectorXs::Random(model.get_ntau()));
  model.update_p(data, params->rand());
  const auto evaluate_running = [&] {
    model.calc(data, x, w);
    model.calcDiff(data, x, w);
  };
  evaluate_running();
  check_no_allocation(evaluate_running);
  if (test_terminal) {
    const auto evaluate_terminal = [&] {
      model.calc(data, x);
      model.calcDiff(data, x);
    };
    evaluate_terminal();
    check_no_allocation(evaluate_terminal);
  }
}

template <typename Model>
void test_observer_calc_diff_no_malloc_with_parameter_constraints(
    const IntegratorTypes::Type type, const double noise_scale,
    const bool test_terminal) {
  const auto [model, params] = ObserverModelFactory().create_parameterized(
      type, /*with_parameter_constraints=*/true);
  const auto integrated = std::static_pointer_cast<Model>(model);
  check_parameter_constraint_no_malloc(*integrated, params, noise_scale,
                                       test_terminal);

  auto model_float = integrated->template cast<float>();
  const auto& params_float = model_float.get_params();
  BOOST_REQUIRE(params_float != nullptr);
  const auto inertia_float =
      std::dynamic_pointer_cast<crocoddyl::MultibodyInertialParamsTpl<float>>(
          params_float->get_dynamics_params().at("inertia")->get_param());
  BOOST_REQUIRE(inertia_float != nullptr);
  BOOST_CHECK(inertia_float->get_state() ==
              model_float.get_dynamics()->get_state());
  check_parameter_constraint_no_malloc(model_float, params_float, 1.f,
                                       test_terminal);
}

void test_observer_euler_attaches_parameters_to_existing_data() {
  const ObserverModelFactory factory;
  const auto model = factory.create(IntegratorTypes::IntegratorEuler);
  const auto state =
      std::static_pointer_cast<StateMultibody>(model->get_state());
  const auto data = std::dynamic_pointer_cast<IntegratedObserverDataEuler>(
      model->createData());
  BOOST_REQUIRE(data != nullptr);
  BOOST_REQUIRE_EQUAL(data->Fp.cols(), 0);

  const auto params = factory.create_inertial_params(state);
  model->set_params(data, params);
  BOOST_CHECK_EQUAL(model->get_np(), params->get_np());
  BOOST_CHECK_EQUAL(data->Fp.cols(), params->get_np());
  BOOST_CHECK_EQUAL(data->Ep.cols(), params->get_np());
  BOOST_CHECK_EQUAL(data->dynamics->Fp.cols(), params->get_np());
}

void test_integrated_observer_create_data_reuses_external_params_manager() {
  const auto [model, params] = ObserverModelFactory().create_parameterized(
      IntegratorTypes::IntegratorEuler);
  const auto params_data = params->createData();
  const std::shared_ptr<IntegratedObserverDataEuler> data =
      std::dynamic_pointer_cast<IntegratedObserverDataEuler>(
          model->createData(params_data));
  BOOST_REQUIRE(data != nullptr);

  const std::shared_ptr<DynamicsDataConstrainedForward> dyn =
      std::dynamic_pointer_cast<DynamicsDataConstrainedForward>(data->dynamics);
  BOOST_REQUIRE(dyn != nullptr);
  BOOST_CHECK(dyn->params == params_data);
  BOOST_CHECK(dyn->shared_params == params_data->params);

  model->set_params(data, params);
  BOOST_CHECK(dyn->params == params_data);
  BOOST_CHECK(dyn->shared_params == params_data->params);

  const Eigen::VectorXd p = params->rand();
  model->update_p(data, p);
  BOOST_CHECK(params_data->params->p.isApprox(p, 1e-12));
}

void test_observer_numdiff_create_data_propagates_external_params_manager() {
  const auto [model, params] = ObserverModelFactory().create_parameterized(
      IntegratorTypes::IntegratorEuler);
  const auto params_data = params->createData();

  ObserverModelNumDiff model_nd(model, params);
  const std::shared_ptr<ObserverDataNumDiff> data =
      std::dynamic_pointer_cast<ObserverDataNumDiff>(
          model_nd.createData(params_data));
  BOOST_REQUIRE(data != nullptr);

  auto check_shared =
      [&](const std::shared_ptr<crocoddyl::ActionDataAbstract>& inner) {
        const std::shared_ptr<IntegratedObserverDataEuler> inner_obs =
            std::dynamic_pointer_cast<IntegratedObserverDataEuler>(inner);
        BOOST_REQUIRE(inner_obs != nullptr);
        const std::shared_ptr<DynamicsDataConstrainedForward> inner_dyn =
            std::dynamic_pointer_cast<DynamicsDataConstrainedForward>(
                inner_obs->dynamics);
        BOOST_REQUIRE(inner_dyn != nullptr);
        BOOST_CHECK(inner_dyn->params == params_data);
        BOOST_CHECK(inner_dyn->shared_params == params_data->params);
      };

  check_shared(data->data_0);
  BOOST_REQUIRE(!data->data_x.empty());
  BOOST_REQUIRE(!data->data_w.empty());
  BOOST_REQUIRE(!data->data_p.empty());
  check_shared(data->data_x.front());
  check_shared(data->data_w.front());
  check_shared(data->data_p.front());

  const Eigen::VectorXd p = params->rand();
  model_nd.update_p(data, p);
  BOOST_CHECK(params_data->params->p.isApprox(p, 1e-12));
}

void test_observer_numdiff_cast() {
  const auto [model, params] = ObserverModelFactory().create_parameterized(
      IntegratorTypes::IntegratorEuler);
  ObserverModelNumDiff model_nd(model, params);

  crocoddyl::ObserverModelNumDiffTpl<float> model_float =
      model_nd.cast<float>();
  const std::shared_ptr<crocoddyl::ParameterManagerTpl<float>> params_float =
      model_float.get_params();
  BOOST_REQUIRE(params_float != nullptr);
  BOOST_CHECK_EQUAL(model_float.get_np(), params->get_np());
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<float>> data_float =
      model_float.createData(params_float->createData());
  const std::shared_ptr<crocoddyl::StateMultibodyTpl<float>> state_float =
      std::dynamic_pointer_cast<crocoddyl::StateMultibodyTpl<float>>(
          model_float.get_state());
  BOOST_REQUIRE(state_float != nullptr);
  const Eigen::VectorXf x = state_float->rand();
  const Eigen::VectorXf w = Eigen::VectorXf::Random(model_float.get_nu());
  model_float.update_tau(Eigen::VectorXf::Random(model_float.get_ntau()));
  model_float.update_p(data_float, params_float->rand());
  model_float.calc(data_float, x, w);
  model_float.calcDiff(data_float, x, w);
  BOOST_CHECK(data_float->Fx.allFinite());
  BOOST_CHECK(data_float->Fu.allFinite());
  BOOST_CHECK(data_float->Fp.allFinite());
}

void test_observer_rk_dissipative_energy(const IntegratorTypes::Type type) {
  const ObserverModelFactory factory;
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto& pinocchio = *state->get_pinocchio();
  const auto joint = std::find_if(
      pinocchio.joints.begin() + 1, pinocchio.joints.end(),
      [](const auto& joint_model) { return joint_model.nv() == 1; });
  BOOST_REQUIRE(joint != pinocchio.joints.end());
  const auto id =
      static_cast<pinocchio::JointIndex>(joint - pinocchio.joints.begin());
  const Eigen::Vector2d friction_p(std::log(0.3), std::log(4.0));
  const auto friction = std::make_shared<crocoddyl::JointDynamicsModelFriction>(
      id, joint->nq(), friction_p, crocoddyl::JointFrictionType::Coulomb);
  const auto actuation = std::make_shared<ActuationModelMultibody>(
      state,
      std::vector<std::shared_ptr<crocoddyl::JointDynamicsModelAbstract>>{
          friction});
  const auto dynamics = factory.create_free_dynamics(state, actuation);
  const auto params = std::make_shared<crocoddyl::ParameterManager>(state);
  params->addParam(
      "actuation",
      std::make_shared<crocoddyl::ActuationMultibodyParams>(actuation));
  const auto costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu(), params->get_np());
  const auto model = factory.create(type, dynamics, costs, nullptr, 2e-2);
  ObserverModelNumDiff model_nd(model, params);
  const std::shared_ptr<IntegratedObserverDataRK> data =
      std::dynamic_pointer_cast<IntegratedObserverDataRK>(
          model->createData(params->createData()));
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data_nd =
      model_nd.createData(params->createData());
  BOOST_REQUIRE(data != nullptr);
  model->set_params(data, params);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd w = 5e-2 * Eigen::VectorXd::Random(model->get_nu());
  Eigen::VectorXd p = params->zero();
  p.array() += 0.05;
  model->update_p(data, p);
  model_nd.update_p(data_nd, p);

  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  model_nd.calc(data_nd, x, w);
  model_nd.calcDiff(data_nd, x, w);

  double expected_energy = 0.;
  if (type == IntegratorTypes::IntegratorRK2) {
    expected_energy = data->dynamics_stage[1]->dissipative_P[0];
  } else if (type == IntegratorTypes::IntegratorRK3) {
    expected_energy = (data->dynamics_stage[0]->dissipative_P[0] +
                       3. * data->dynamics_stage[2]->dissipative_P[0]) /
                      4.;
  } else {
    expected_energy = (data->dynamics_stage[0]->dissipative_P[0] +
                       2. * data->dynamics_stage[1]->dissipative_P[0] +
                       2. * data->dynamics_stage[2]->dissipative_P[0] +
                       data->dynamics_stage[3]->dissipative_P[0]) /
                      6.;
  }
  expected_energy *= model->get_dt();

  const double tol = std::pow(model_nd.get_disturbance(), 1. / 3.);
  const double nonzero_tol = 10. * std::numeric_limits<double>::epsilon();
  BOOST_CHECK_SMALL(data->dissipative_E[0] - expected_energy, 1e-12);
  BOOST_CHECK_GT(data->Ex.norm(), nonzero_tol);
  BOOST_CHECK_GT(data->Eu.norm(), nonzero_tol);
  BOOST_CHECK_GT(data->Ep.norm(), nonzero_tol);
  const std::shared_ptr<crocoddyl::ObserverDataAbstract> obs_data_nd =
      std::dynamic_pointer_cast<crocoddyl::ObserverDataAbstract>(data_nd);
  BOOST_REQUIRE(obs_data_nd != nullptr);
  BOOST_CHECK((data->Ex - obs_data_nd->Ex).isZero(tol));
  BOOST_CHECK((data->Eu - obs_data_nd->Eu).isZero(tol));
  BOOST_CHECK((data->Ep - obs_data_nd->Ep).isZero(tol));
}

void test_observer_rk_numdiff(const IntegratorTypes::Type type) {
  const auto model = ObserverModelFactory().create(type);
  ObserverModelNumDiff model_nd(model);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData();
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data_nd =
      model_nd.createData();

  const std::shared_ptr<StateMultibody> state =
      std::dynamic_pointer_cast<StateMultibody>(model->get_state());
  BOOST_REQUIRE(state != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd w = 1e-2 * Eigen::VectorXd::Random(model->get_nu());

  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  model_nd.calc(data_nd, x, w);
  model_nd.calcDiff(data_nd, x, w);

  const double tol = std::pow(model_nd.get_disturbance(), 1. / 3.);
  BOOST_CHECK(
      (data->xnext - data_nd->xnext)
          .isZero(std::sqrt(2.0 * std::numeric_limits<double>::epsilon())));
  BOOST_CHECK((data->Fx - data_nd->Fx).isZero(tol));
  BOOST_CHECK((data->Fu - data_nd->Fu).isZero(tol));
  BOOST_CHECK(data->Fp.isZero(1e-12));
  BOOST_CHECK((data->Lx - data_nd->Lx).isZero(tol));
  BOOST_CHECK((data->Lu - data_nd->Lu).isZero(tol));
  BOOST_CHECK(data->Lp.isZero(1e-12));

  check_no_allocation([&] {
    model->calc(data, x, w);
    model->calcDiff(data, x, w);
  });
}

void test_observer_rk_continuous_estimation_cost_derivatives(
    const IntegratorTypes::Type type) {
  const ObserverModelFactory factory;
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto dynamics = factory.create_free_dynamics(
      state, std::make_shared<ActuationModelMultibody>(state),
      crocoddyl::DynamicsType::ContinuousEstimation);
  const auto params = factory.create_inertial_params(state);
  const std::size_t nu = state->get_ndx();
  const auto costs =
      std::make_shared<CostModelSum>(state, nu, params->get_np());
  costs->addCost("xObs",
                 std::make_shared<crocoddyl::CostModelResidual>(
                     state, std::make_shared<crocoddyl::ResidualModelState>(
                                state, state->rand(), nu)),
                 10.);
  const auto model = factory.create(type, dynamics, costs, nullptr, 1e-2);
  ObserverModelNumDiff model_nd(model, params);
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data =
      model->createData(params->createData());
  const std::shared_ptr<crocoddyl::ActionDataAbstract> data_nd =
      model_nd.createData(params->createData());
  model->set_params(data, params);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd w = 1e-2 * Eigen::VectorXd::Random(model->get_nu());
  const Eigen::VectorXd p = params->rand();
  const Eigen::VectorXd tau =
      Eigen::VectorXd::Random(dynamics->get_actuation()->get_nu());

  model->update_tau(tau);
  model_nd.update_tau(tau);
  model->update_p(data, p);
  model_nd.update_p(data_nd, p);

  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  model_nd.calc(data_nd, x, w);
  model_nd.calcDiff(data_nd, x, w);

  const double tol = std::pow(model_nd.get_disturbance(), 1. / 3.);
  BOOST_CHECK((data->Fx - data_nd->Fx).isZero(tol));
  BOOST_CHECK((data->Fu - data_nd->Fu).isZero(tol));
  BOOST_CHECK((data->Fp - data_nd->Fp).isZero(tol));
  BOOST_CHECK((data->Lx - data_nd->Lx).isZero(tol));
  BOOST_CHECK((data->Lu - data_nd->Lu).isZero(tol));
  BOOST_CHECK((data->Lp - data_nd->Lp).isZero(tol));
}

template <typename Scalar>
void test_discretized_observer_scalar() {
  typedef crocoddyl::DiscretizedObserverModelTpl<Scalar> Model;
  typedef crocoddyl::DiscretizedObserverDataTpl<Scalar> Data;
  typedef crocoddyl::ObserverModelNumDiffTpl<Scalar> NumDiff;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;

  const auto fixture = ObserverModelFactory().create_discretized<Scalar>();
  const auto& model = fixture.model;
  const auto& params = fixture.params;
  const auto& state = model->get_state();
  const std::shared_ptr<Data> data =
      std::dynamic_pointer_cast<Data>(model->createData(params->createData()));
  BOOST_REQUIRE(data != nullptr);
  model->set_params(data, params);

  const VectorXs x = state->rand();
  const VectorXs w =
      VectorXs::LinSpaced(model->get_nu(), Scalar(-0.1), Scalar(0.1));
  const VectorXs p = params->rand();
  model->update_p(data, p);
  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  BOOST_CHECK(data->xnext.isApprox(data->dynamics->vdot));
  BOOST_CHECK(data->Fx.isApprox(data->dynamics->Fx));
  BOOST_CHECK(data->Fu.isZero());
  const std::shared_ptr<Data> second =
      std::dynamic_pointer_cast<Data>(model->createData(params->createData()));
  BOOST_REQUIRE(second != nullptr);
  model->set_params(second, params);
  model->update_p(second, p);
  model->calc(second, x, -w);
  const VectorXs second_xnext = second->xnext;
  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  BOOST_CHECK(second->xnext.isApprox(second_xnext));
  BOOST_CHECK(second->dynamics != data->dynamics);
  BOOST_CHECK(second->costs != data->costs);

  NumDiff numerical(model, params, false);
  numerical.set_disturbance(std::is_same<Scalar, float>::value ? Scalar(2e-3)
                                                               : Scalar(2e-6));
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar>> data_nd =
      numerical.createData(params->createData());
  numerical.update_p(data_nd, p);
  numerical.calc(data_nd, x, w);
  numerical.calcDiff(data_nd, x, w);
  const Scalar tolerance =
      std::is_same<Scalar, float>::value ? Scalar(5e-2) : Scalar(2e-3);
  BOOST_CHECK(data->Fx.isApprox(data_nd->Fx, tolerance));
  BOOST_CHECK(data->Fu.isApprox(data_nd->Fu, tolerance));

  data->Fu.setConstant(Scalar(11));
  data->Lu.setConstant(Scalar(12));
  data->Lxu.setConstant(Scalar(13));
  data->Luu.setConstant(Scalar(14));
  data->Lpu.setConstant(Scalar(15));
  data->Gu.setConstant(Scalar(16));
  data->Hu.setConstant(Scalar(17));
  data->dissipative_E.setConstant(Scalar(18));
  data->Ex.setConstant(Scalar(19));
  data->Eu.setConstant(Scalar(20));
  data->Ep.setConstant(Scalar(21));
  model->calc(data, x);
  model->calcDiff(data, x);
  BOOST_CHECK(data->Fu.isConstant(Scalar(11)));
  BOOST_CHECK(data->Lu.isConstant(Scalar(12)));
  BOOST_CHECK(data->Lxu.isConstant(Scalar(13)));
  BOOST_CHECK(data->Luu.isConstant(Scalar(14)));
  BOOST_CHECK(data->Lpu.isConstant(Scalar(15)));
  BOOST_CHECK(data->Gu.isConstant(Scalar(16)));
  BOOST_CHECK(data->Hu.isConstant(Scalar(17)));
  BOOST_CHECK(data->dissipative_E.isZero());
  BOOST_CHECK(data->Ex.isZero());
  BOOST_CHECK(data->Eu.isZero());
  BOOST_CHECK(data->Ep.isZero());

  typedef typename std::conditional<std::is_same<Scalar, float>::value, double,
                                    float>::type OtherScalar;
  crocoddyl::DiscretizedObserverModelTpl<OtherScalar> casted =
      model->template cast<OtherScalar>();
  BOOST_REQUIRE(casted.get_params() != nullptr);
  const std::shared_ptr<crocoddyl::DynamicsModelImpulseForwardTpl<OtherScalar>>
      casted_dynamics = std::dynamic_pointer_cast<
          crocoddyl::DynamicsModelImpulseForwardTpl<OtherScalar>>(
          casted.get_dynamics());
  const std::shared_ptr<crocoddyl::MultibodyInertialParamsTpl<OtherScalar>>
      casted_inertia = std::dynamic_pointer_cast<
          crocoddyl::MultibodyInertialParamsTpl<OtherScalar>>(
          casted.get_params()
              ->get_dynamics_params()
              .at("inertia")
              ->get_param());
  BOOST_REQUIRE(casted_dynamics != nullptr);
  BOOST_REQUIRE(casted_inertia != nullptr);
  BOOST_CHECK(casted_inertia->get_state() == casted_dynamics->get_state());
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<OtherScalar>>
      casted_data = casted.createData();
  casted.update_p(casted_data, p.template cast<OtherScalar>());
  casted.calc(casted_data, x.template cast<OtherScalar>(),
              w.template cast<OtherScalar>());
  BOOST_CHECK(casted_data->xnext.allFinite());

  model->calc(data, x, w);
  model->calcDiff(data, x, w);
  check_no_allocation([&] {
    model->update_p(data, p);
    model->calc(data, x, w);
    model->calcDiff(data, x, w);
    model->calc(data, x);
    model->calcDiff(data, x);
  });

  BOOST_CHECK_THROW(Data(static_cast<Model*>(nullptr)), crocoddyl::Exception);
}

template <typename _Scalar>
class RestorationObserverTpl
    : public crocoddyl::ObserverModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_BASE_DERIVED_CAST(crocoddyl::ActionModelBase,
                              RestorationObserverTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::ObserverModelAbstractTpl<Scalar> Base;
  typedef typename Base::ActionDataAbstract ActionDataAbstract;
  typedef typename Base::ParameterManager ParameterManager;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;

  explicit RestorationObserverTpl(std::shared_ptr<StateAbstract> state)
      : Base(state, 0, 2, 0, 0, 0, 0, 0, 1),
        current(VectorXs::Zero(1)),
        nominal(VectorXs::Zero(1)),
        reject_perturbed(false) {}

  void calc(const std::shared_ptr<ActionDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>&) override {
    if (reject_perturbed && !current.isApprox(nominal, Scalar(0))) {
      throw_pretty("Deliberate perturbed-parameter failure");
    }
    data->xnext = x;
    data->cost = current.squaredNorm();
  }

  void calcDiff(const std::shared_ptr<ActionDataAbstract>&,
                const Eigen::Ref<const VectorXs>&,
                const Eigen::Ref<const VectorXs>&) override {}

  void set_params(const std::shared_ptr<ActionDataAbstract>&,
                  std::shared_ptr<ParameterManager>) override {}

  void update_p(const std::shared_ptr<ActionDataAbstract>&,
                const Eigen::Ref<const VectorXs>& p) override {
    current = p;
  }

  VectorXs current;
  VectorXs nominal;
  bool reject_perturbed;
};

template <typename Scalar>
void test_observer_numdiff_exception_restoration() {
  typedef crocoddyl::StateVectorTpl<Scalar> State;
  typedef RestorationObserverTpl<Scalar> Observer;
  typedef crocoddyl::ObserverModelAbstractTpl<Scalar> ObserverBase;
  typedef crocoddyl::ObserverModelNumDiffTpl<Scalar> NumDiff;
  typedef crocoddyl::ParameterManagerTpl<Scalar> ParameterManager;
  typedef crocoddyl::LQRParamsTpl<Scalar> LQRParams;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;

  const std::shared_ptr<State> state = std::make_shared<State>(4);
  const std::shared_ptr<Observer> observer = std::make_shared<Observer>(state);
  const std::shared_ptr<ParameterManager> params =
      std::make_shared<ParameterManager>(state);
  params->addParam("parameter", std::make_shared<LQRParams>(state, 1));
  NumDiff numerical(std::static_pointer_cast<ObserverBase>(observer), params,
                    false);
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar>> data =
      numerical.createData(params->createData());
  const VectorXs p = VectorXs::Constant(1, Scalar(0.3));
  observer->nominal = p;
  numerical.update_p(data, p);
  const VectorXs x =
      VectorXs::LinSpaced(state->get_nx(), Scalar(-0.2), Scalar(0.1));
  const VectorXs w =
      VectorXs::LinSpaced(numerical.get_nu(), Scalar(-0.1), Scalar(0.2));
  numerical.calc(data, x, w);
  observer->reject_perturbed = true;
  BOOST_CHECK_THROW(numerical.calcDiff(data, x, w), crocoddyl::Exception);
  BOOST_CHECK(observer->current.isApprox(p));
  observer->reject_perturbed = false;
  numerical.calc(data, x, w);
  numerical.calcDiff(data, x, w);
  BOOST_CHECK(data->Fp.allFinite());
}

ContactModel::MaskArray translation_mask() {
  return ContactModel::MaskArray{{true, true, true, false, false, false}};
}

pinocchio::FrameIndex frame_id(const std::shared_ptr<StateMultibody>& state,
                               const std::string& name) {
  return state->get_pinocchio()->getFrameId(name);
}

std::shared_ptr<ContactModel> create_contact(
    const std::shared_ptr<StateMultibody>& state,
    const pinocchio::FrameIndex id, const std::size_t nu) {
  return std::make_shared<ContactModel>(
      state, id, pinocchio::SE3::Identity(), pinocchio::LOCAL_WORLD_ALIGNED, nu,
      Eigen::Vector2d::Zero(), translation_mask());
}

std::shared_ptr<ImplicitConstraintModelMultiple> create_projection_constraints(
    const std::shared_ptr<StateMultibody>& state, const std::size_t nu) {
  const auto constraints =
      std::make_shared<ImplicitConstraintModelMultiple>(state, nu);
  constraints->addConstraint(
      "rf", create_contact(state, frame_id(state, "rleg6_joint"), nu));
  constraints->addConstraint(
      "lf", create_contact(state, frame_id(state, "lleg6_joint"), nu), false);
  return constraints;
}

Eigen::MatrixXd expected_contact_noise_projector(
    const std::shared_ptr<StateMultibody>& state,
    const pinocchio::Data& pinocchio_data, const Eigen::MatrixXd& Jc,
    const std::size_t nc) {
  const std::size_t nv = state->get_nv();
  Eigen::MatrixXd Kinv = Eigen::MatrixXd::Zero(nv + nc, nv + nc);
  pinocchio::getKKTContactDynamicMatrixInverse(
      *state->get_pinocchio(), pinocchio_data, Jc.topRows(nc), Kinv);

  // Pinocchio's mass factorization uses the upper triangle of M.
  const Eigen::MatrixXd Nc = Kinv.topLeftCorner(nv, nv) *
                             pinocchio_data.M.selfadjointView<Eigen::Upper>();
  Eigen::MatrixXd projector =
      Eigen::MatrixXd::Zero(state->get_ndx(), state->get_ndx());
  projector.topLeftCorner(nv, nv) = Nc;
  projector.bottomRightCorner(nv, nv) = Nc;
  return projector;
}

Eigen::MatrixXd expected_contact_noise_projector_recomputed(
    const std::shared_ptr<StateMultibody>& state,
    pinocchio::Data& pinocchio_data, const Eigen::MatrixXd& Jc,
    const std::size_t nc, const Eigen::Ref<const Eigen::VectorXd>& q) {
  const std::size_t nv = state->get_nv();
  Eigen::MatrixXd Kinv = Eigen::MatrixXd::Zero(nv + nc, nv + nc);
  pinocchio::computeKKTContactDynamicMatrixInverse(
      *state->get_pinocchio(), pinocchio_data, q, Jc.topRows(nc), Kinv, 0.);

  const Eigen::MatrixXd Nc = Kinv.topLeftCorner(nv, nv) *
                             pinocchio_data.M.selfadjointView<Eigen::Upper>();
  Eigen::MatrixXd projector =
      Eigen::MatrixXd::Zero(state->get_ndx(), state->get_ndx());
  projector.topLeftCorner(nv, nv) = Nc;
  projector.bottomRightCorner(nv, nv) = Nc;
  return projector;
}

void check_projection_derivatives(crocoddyl::DynamicsModelAbstract& dynamics,
                                  const Eigen::VectorXd& x,
                                  const Eigen::VectorXd& u,
                                  const Eigen::VectorXd& w,
                                  const Eigen::MatrixXd& jacobian) {
  const auto& state = dynamics.get_state();
  const auto data = dynamics.createData();
  dynamics.allocateNoiseProjectionData(*data);
  const auto& projection = *data->projection;
  constexpr double eps = 1e-6;
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(state->get_ndx());
  Eigen::VectorXd x_perturbed(state->get_nx());
  Eigen::MatrixXd numerical(state->get_ndx(), state->get_ndx());
  for (Eigen::Index i = 0; i < dx.size(); ++i) {
    dx[i] = eps;
    state->integrate(x, dx, x_perturbed);
    dynamics.calc(data, x_perturbed, u);
    dynamics.calcNoiseProjection(*data, x_perturbed, w);
    numerical.col(i) = projection.wc;

    dx[i] = -eps;
    state->integrate(x, dx, x_perturbed);
    dynamics.calc(data, x_perturbed, u);
    dynamics.calcNoiseProjection(*data, x_perturbed, w);
    numerical.col(i) -= projection.wc;
    numerical.col(i) /= 2. * eps;
    dx[i] = 0.;
  }
  BOOST_CHECK_LT((jacobian - numerical).cwiseAbs().maxCoeff(), 1e-5);
}

void test_integrated_observer_base_projector_uses_active_contacts() {
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto actuation = std::make_shared<ActuationModelMultibody>(state);
  const auto constraints =
      create_projection_constraints(state, actuation->get_nu());
  BOOST_REQUIRE_EQUAL(constraints->get_nc(), 3);
  BOOST_REQUIRE_EQUAL(constraints->get_nc_total(), 6);

  const std::shared_ptr<DynamicsModelConstrainedForward> dynamics =
      std::make_shared<DynamicsModelConstrainedForward>(state, actuation,
                                                        constraints);
  dynamics->set_armature(Eigen::VectorXd::Constant(state->get_nv(), 0.2));
  const std::shared_ptr<CostModelSum> costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu());
  const auto model = ObserverModelFactory().create(
      IntegratorTypes::IntegratorEuler, dynamics, costs);
  const std::shared_ptr<IntegratedObserverDataAbstract> data =
      std::dynamic_pointer_cast<IntegratedObserverDataAbstract>(
          model->createData());
  BOOST_REQUIRE(data != nullptr);
  const std::shared_ptr<DynamicsDataConstrainedForward> dyn_data =
      std::dynamic_pointer_cast<DynamicsDataConstrainedForward>(data->dynamics);
  BOOST_REQUIRE(dyn_data != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(dynamics->get_nu());
  const Eigen::VectorXd w = Eigen::VectorXd::Random(state->get_ndx());
  Eigen::VectorXd observer_u(model->get_nu());
  observer_u << w, u;
  model->calc(data, x, observer_u);

  const Eigen::MatrixXd expected_projector = expected_contact_noise_projector(
      state, dyn_data->pinocchio, dyn_data->multibody.constraints->Jc,
      constraints->get_nc());
  const Eigen::VectorXd expected_projected_noise = expected_projector * w;

  const auto dynamics_only =
      std::static_pointer_cast<DynamicsDataConstrainedForward>(
          dynamics->createData());
  dynamics->calc(dynamics_only, x, u);
  BOOST_CHECK(dynamics_only->Kinv.isZero(0.));
  dynamics->calcDiff(dynamics_only, x, u);
  BOOST_CHECK(dyn_data->Kinv.isApprox(dynamics_only->Kinv, 1e-12));

  model->calcDiff(data, x, observer_u);
  BOOST_CHECK(dyn_data->Fx.isApprox(dynamics_only->Fx, 1e-12));
  BOOST_CHECK(dyn_data->Fu.isApprox(dynamics_only->Fu, 1e-12));
  const auto& projection = *dyn_data->projection;
  BOOST_CHECK(projection.N.isApprox(expected_projector, 1e-10));
  BOOST_CHECK(!projection.N.isIdentity(1e-10));
  const Eigen::Index nv = state->get_nv();
  BOOST_CHECK(
      (dyn_data->multibody.constraints->Jc.topRows(constraints->get_nc()) *
       projection.N.topLeftCorner(nv, nv))
          .isZero(1e-10));
  BOOST_CHECK(projection.wc.isApprox(expected_projected_noise, 1e-10));
  BOOST_REQUIRE(projection.dwc_dx.allFinite());
  BOOST_CHECK(!projection.dwc_dx.isZero(1e-12));
  check_projection_derivatives(*dynamics, x, u, w, projection.dwc_dx);

  // In full-layout mode the inactive left-foot rows precede the active rows.
  constraints->setComputeAllConstraints(true);
  auto numdiff = std::make_shared<crocoddyl::DynamicsModelNumDiff>(dynamics);
  const auto wrapped = ObserverModelFactory().create(
      IntegratorTypes::IntegratorRK2, numdiff, costs);
  const auto wrapped_data =
      std::static_pointer_cast<crocoddyl::IntegratedObserverDataRK>(
          wrapped->createData());
  const auto& nominal = static_cast<const crocoddyl::DynamicsDataNumDiff&>(
      *wrapped_data->dynamics);
  BOOST_REQUIRE(nominal.projection != nullptr);
  BOOST_CHECK(nominal.projection == nominal.data_0->projection);
  BOOST_CHECK(nominal.data_x.front()->projection == nullptr);
  BOOST_CHECK(nominal.data_u.front()->projection == nullptr);
  BOOST_CHECK(wrapped_data->dynamics_stage[0] == wrapped_data->dynamics);
  BOOST_CHECK(wrapped_data->dynamics_stage[1]->projection == nullptr);
  wrapped->calc(wrapped_data, x, observer_u);
  wrapped->calcDiff(wrapped_data, x, observer_u);
  BOOST_CHECK(nominal.projection->N.isApprox(expected_projector, 1e-10));
  BOOST_CHECK(nominal.projection->wc.isApprox(expected_projected_noise, 1e-10));
  BOOST_CHECK(nominal.projection->dwc_dx.isApprox(projection.dwc_dx, 1e-10));
  BOOST_CHECK(constraints->getComputeAllConstraints());

  // Re-evaluate the same state with a different contact and the same KKT size.
  constraints->changeConstraintStatus("rf", false);
  constraints->changeConstraintStatus("lf", true);
  model->calc(data, x, observer_u);
  model->calcDiff(data, x, observer_u);
  const auto& left_J =
      dyn_data->multibody.constraints->constraints.at("lf")->Jc;
  BOOST_CHECK((left_J * projection.N.topLeftCorner(nv, nv)).isZero(1e-10));
  BOOST_CHECK(!dyn_data->Kinv.isApprox(dynamics_only->Kinv, 1e-12));
}

void test_integrated_observer_base_inverse_projector_recomputes_kkt() {
  const auto state =
      std::static_pointer_cast<StateMultibody>(StateModelFactory().create(
          StateModelTypes::StateMultibody_RandomHumanoid));
  const auto actuation = std::make_shared<ActuationModelMultibody>(state);
  const std::size_t active_nc = 3;
  const std::size_t dynamics_nu = state->get_nv() + active_nc;
  const auto constraints = create_projection_constraints(state, dynamics_nu);
  BOOST_REQUIRE_EQUAL(constraints->get_nc(), active_nc);
  BOOST_REQUIRE_EQUAL(constraints->get_nc_total(), 2 * active_nc);

  const std::shared_ptr<DynamicsModelConstrainedInverse> dynamics =
      std::make_shared<DynamicsModelConstrainedInverse>(
          state, actuation, constraints, 0,
          crocoddyl::DynamicsType::ContinuousEstimation);
  const std::shared_ptr<CostModelSum> costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu());
  const auto model = ObserverModelFactory().create(
      IntegratorTypes::IntegratorRK4, dynamics, costs);
  const std::shared_ptr<IntegratedObserverDataAbstract> data =
      std::dynamic_pointer_cast<IntegratedObserverDataAbstract>(
          model->createData());
  BOOST_REQUIRE(data != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(dynamics->get_nu());
  const Eigen::VectorXd tau_meas = Eigen::VectorXd::Random(actuation->get_nu());
  const Eigen::VectorXd w = Eigen::VectorXd::Random(state->get_ndx());
  model->update_tau(tau_meas);
  Eigen::VectorXd observer_u(model->get_nu());
  observer_u << w, u;
  model->calc(data, x, observer_u);

  const std::shared_ptr<crocoddyl::DynamicsDataConstrainedInverse> dyn_data =
      std::dynamic_pointer_cast<crocoddyl::DynamicsDataConstrainedInverse>(
          data->dynamics);
  BOOST_REQUIRE(dyn_data != nullptr);

  pinocchio::Data pin_data(*state->get_pinocchio());
  pinocchio::computeAllTerms(*state->get_pinocchio(), pin_data,
                             x.head(state->get_nq()), x.tail(state->get_nv()));
  const Eigen::MatrixXd expected_projector =
      expected_contact_noise_projector_recomputed(
          state, pin_data, dyn_data->multibody.constraints->Jc,
          constraints->get_nc(), x.head(state->get_nq()));
  const Eigen::VectorXd expected_projected_noise = expected_projector * w;

  model->calcDiff(data, x, observer_u);
  const auto& projection = *dyn_data->projection;
  BOOST_CHECK(projection.N.isApprox(expected_projector, 1e-10));
  BOOST_CHECK(projection.wc.isApprox(expected_projected_noise, 1e-10));
  BOOST_REQUIRE(projection.dwc_dx.allFinite());
  check_projection_derivatives(*dynamics, x, u, w, projection.dwc_dx);
}

}  // namespace

bool init_function() {
  auto& master = framework::master_test_suite();

  auto* euler = BOOST_TEST_SUITE("Euler");
  euler->add(
      BOOST_TEST_CASE(&test_observer_euler_matches_manual_discretization));
  euler->add(
      BOOST_TEST_CASE(&test_observer_euler_power_cost_uses_integrated_energy));
  euler->add(BOOST_TEST_CASE(
      &test_observer_euler_attaches_parameters_to_existing_data));
  euler->add(make_test_case(
      [] { test_observer_terminal_path(IntegratorTypes::IntegratorEuler); },
      "terminal_path", __FILE__, __LINE__));
  euler->add(make_test_case(
      [] {
        test_observer_parameter_derivatives(IntegratorTypes::IntegratorEuler);
      },
      "parameter_derivatives", __FILE__, __LINE__));
  euler->add(make_test_case(
      [] {
        test_observer_constraint_parameter_derivatives(
            IntegratorTypes::IntegratorEuler);
      },
      "constraint_parameter_derivatives", __FILE__, __LINE__));
  euler->add(make_test_case(
      [] {
        test_observer_calc_diff_no_malloc_with_parameter_constraints<
            IntegratedObserverModelEuler>(IntegratorTypes::IntegratorEuler, 1.,
                                          true);
      },
      "no_malloc", __FILE__, __LINE__));
  master.add(euler);

  for (const auto type :
       {IntegratorTypes::IntegratorRK2, IntegratorTypes::IntegratorRK3,
        IntegratorTypes::IntegratorRK4}) {
    std::ostringstream name;
    name << type;
    auto* rk = BOOST_TEST_SUITE(name.str());
    rk->add(
        make_test_case([type] { test_observer_rk_dissipative_energy(type); },
                       "dissipative_energy", __FILE__, __LINE__));
    rk->add(make_test_case([type] { test_observer_rk_numdiff(type); },
                           "numdiff", __FILE__, __LINE__));
    rk->add(
        make_test_case([type] { test_observer_parameter_derivatives(type); },
                       "parameter_derivatives", __FILE__, __LINE__));
    rk->add(make_test_case(
        [type] { test_observer_constraint_parameter_derivatives(type); },
        "constraint_parameter_derivatives", __FILE__, __LINE__));
    rk->add(make_test_case(
        [type] {
          test_observer_rk_continuous_estimation_cost_derivatives(type);
        },
        "continuous_estimation", __FILE__, __LINE__));
    if (type == IntegratorTypes::IntegratorRK4) {
      rk->add(make_test_case([type] { test_observer_terminal_path(type); },
                             "terminal_path", __FILE__, __LINE__));
      rk->add(make_test_case(
          [type] {
            test_observer_calc_diff_no_malloc_with_parameter_constraints<
                IntegratedObserverModelRK>(type, 1e-2, false);
          },
          "no_malloc", __FILE__, __LINE__));
    }
    master.add(rk);
  }

  auto* discretized = BOOST_TEST_SUITE("Discretized");
  discretized->add(BOOST_TEST_CASE(&test_discretized_observer_scalar<double>));
  discretized->add(BOOST_TEST_CASE(&test_discretized_observer_scalar<float>));
  master.add(discretized);

  auto* observer_data = BOOST_TEST_SUITE("ObserverData");
  observer_data->add(BOOST_TEST_CASE(
      &test_integrated_observer_create_data_reuses_external_params_manager));
  observer_data->add(BOOST_TEST_CASE(
      &test_observer_numdiff_create_data_propagates_external_params_manager));
  observer_data->add(BOOST_TEST_CASE(&test_observer_numdiff_cast));
  observer_data->add(
      BOOST_TEST_CASE(&test_observer_numdiff_exception_restoration<double>));
  observer_data->add(
      BOOST_TEST_CASE(&test_observer_numdiff_exception_restoration<float>));
  master.add(observer_data);

  auto* projection = BOOST_TEST_SUITE("NoiseProjection");
  projection->add(BOOST_TEST_CASE(
      &test_integrated_observer_base_projector_uses_active_contacts));
  projection->add(BOOST_TEST_CASE(
      &test_integrated_observer_base_inverse_projector_recomputes_kkt));
  master.add(projection);
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
