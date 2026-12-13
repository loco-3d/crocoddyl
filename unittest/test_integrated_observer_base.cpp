///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <pinocchio/algorithm/contact-dynamics.hpp>
#include <pinocchio/multibody/sample-models.hpp>

#include "crocoddyl/core/costs/cost-sum.hpp"
#include "crocoddyl/core/integ-observer-base.hpp"
#include "crocoddyl/core/numdiff/dynamics.hpp"
#include "crocoddyl/core/observer/euler.hpp"
#include "crocoddyl/core/observer/rk.hpp"
#include "crocoddyl/multibody/actuations/multibody.hpp"
#include "crocoddyl/multibody/dynamics/constrained-forward.hpp"
#include "crocoddyl/multibody/dynamics/constrained-inverse.hpp"
#include "crocoddyl/multibody/implicit-constraints/bilateral-contact.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;

namespace {

typedef crocoddyl::StateMultibody StateMultibody;
typedef crocoddyl::ActuationModelMultibody ActuationModelMultibody;
typedef crocoddyl::ActuationModelAbstract ActuationModelAbstract;
typedef crocoddyl::DynamicsModelConstrainedForward
    DynamicsModelConstrainedForward;
typedef crocoddyl::DynamicsDataConstrainedForward
    DynamicsDataConstrainedForward;
typedef crocoddyl::DynamicsModelConstrainedInverse
    DynamicsModelConstrainedInverse;
typedef crocoddyl::ImplicitConstraintModelMultiple
    ImplicitConstraintModelMultiple;
typedef crocoddyl::ContactModel ContactModel;
typedef crocoddyl::IntegratedObserverDataAbstract
    IntegratedObserverDataAbstract;
typedef crocoddyl::CostModelSum CostModelSum;

std::shared_ptr<StateMultibody> create_state() {
  std::shared_ptr<pinocchio::Model> model =
      std::make_shared<pinocchio::Model>();
  pinocchio::buildModels::humanoidRandom(*model, true);
  model->lowerPositionLimit.template segment<7>(0).fill(-1.);
  model->upperPositionLimit.template segment<7>(0).fill(1.);
  return std::make_shared<StateMultibody>(model);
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
  const std::shared_ptr<StateMultibody> state = create_state();
  const std::shared_ptr<ActuationModelAbstract> actuation =
      std::make_shared<ActuationModelMultibody>(state);
  const std::shared_ptr<ImplicitConstraintModelMultiple> constraints =
      std::make_shared<ImplicitConstraintModelMultiple>(state,
                                                        actuation->get_nu());
  constraints->addConstraint(
      "rf", create_contact(state, frame_id(state, "rleg6_joint"),
                           actuation->get_nu()));
  constraints->addConstraint(
      "lf",
      create_contact(state, frame_id(state, "lleg6_joint"),
                     actuation->get_nu()),
      false);
  BOOST_REQUIRE_EQUAL(constraints->get_nc(), 3);
  BOOST_REQUIRE_EQUAL(constraints->get_nc_total(), 6);

  const std::shared_ptr<DynamicsModelConstrainedForward> dynamics =
      std::make_shared<DynamicsModelConstrainedForward>(state, actuation,
                                                        constraints);
  dynamics->set_armature(Eigen::VectorXd::Constant(state->get_nv(), 0.2));
  const std::shared_ptr<CostModelSum> costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu());
  crocoddyl::IntegratedObserverModelEuler model(dynamics, costs);
  const std::shared_ptr<IntegratedObserverDataAbstract> data =
      std::dynamic_pointer_cast<IntegratedObserverDataAbstract>(
          model.createData());
  BOOST_REQUIRE(data != nullptr);
  const std::shared_ptr<DynamicsDataConstrainedForward> dyn_data =
      std::dynamic_pointer_cast<DynamicsDataConstrainedForward>(data->dynamics);
  BOOST_REQUIRE(dyn_data != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(dynamics->get_nu());
  const Eigen::VectorXd w = Eigen::VectorXd::Random(state->get_ndx());
  Eigen::VectorXd observer_u(model.get_nu());
  observer_u << w, u;
  model.calc(data, x, observer_u);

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

  model.calcDiff(data, x, observer_u);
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
  crocoddyl::IntegratedObserverModelRK wrapped(numdiff, costs, nullptr, 1e-3,
                                               crocoddyl::two);
  const auto wrapped_data =
      std::static_pointer_cast<crocoddyl::IntegratedObserverDataRK>(
          wrapped.createData());
  const auto& nominal = static_cast<const crocoddyl::DynamicsDataNumDiff&>(
      *wrapped_data->dynamics);
  BOOST_REQUIRE(nominal.projection != nullptr);
  BOOST_CHECK(nominal.projection == nominal.data_0->projection);
  BOOST_CHECK(nominal.data_x.front()->projection == nullptr);
  BOOST_CHECK(nominal.data_u.front()->projection == nullptr);
  BOOST_CHECK(wrapped_data->dynamics_stage[0] == wrapped_data->dynamics);
  BOOST_CHECK(wrapped_data->dynamics_stage[1]->projection == nullptr);
  wrapped.calc(wrapped_data, x, observer_u);
  wrapped.calcDiff(wrapped_data, x, observer_u);
  BOOST_CHECK(nominal.projection->N.isApprox(expected_projector, 1e-10));
  BOOST_CHECK(nominal.projection->wc.isApprox(expected_projected_noise, 1e-10));
  BOOST_CHECK(nominal.projection->dwc_dx.isApprox(projection.dwc_dx, 1e-10));
  BOOST_CHECK(constraints->getComputeAllConstraints());

  // Re-evaluate the same state with a different contact and the same KKT size.
  constraints->changeConstraintStatus("rf", false);
  constraints->changeConstraintStatus("lf", true);
  model.calc(data, x, observer_u);
  model.calcDiff(data, x, observer_u);
  const auto& left_J =
      dyn_data->multibody.constraints->constraints.at("lf")->Jc;
  BOOST_CHECK((left_J * projection.N.topLeftCorner(nv, nv)).isZero(1e-10));
  BOOST_CHECK(!dyn_data->Kinv.isApprox(dynamics_only->Kinv, 1e-12));
}

void test_integrated_observer_base_inverse_projector_recomputes_kkt() {
  const std::shared_ptr<StateMultibody> state = create_state();
  const std::shared_ptr<ActuationModelAbstract> actuation =
      std::make_shared<ActuationModelMultibody>(state);
  const std::size_t active_nc = 3;
  const std::size_t dynamics_nu = state->get_nv() + active_nc;
  const std::shared_ptr<ImplicitConstraintModelMultiple> constraints =
      std::make_shared<ImplicitConstraintModelMultiple>(state, dynamics_nu);
  constraints->addConstraint(
      "rf", create_contact(state, frame_id(state, "rleg6_joint"), dynamics_nu));
  constraints->addConstraint(
      "lf", create_contact(state, frame_id(state, "lleg6_joint"), dynamics_nu),
      false);
  BOOST_REQUIRE_EQUAL(constraints->get_nc(), active_nc);
  BOOST_REQUIRE_EQUAL(constraints->get_nc_total(), 2 * active_nc);

  const std::shared_ptr<DynamicsModelConstrainedInverse> dynamics =
      std::make_shared<DynamicsModelConstrainedInverse>(
          state, actuation, constraints, 0,
          crocoddyl::DynamicsType::ContinuousEstimation);
  const std::shared_ptr<CostModelSum> costs = std::make_shared<CostModelSum>(
      state, state->get_ndx() + dynamics->get_nu());
  crocoddyl::IntegratedObserverModelRK model(dynamics, costs);
  const std::shared_ptr<IntegratedObserverDataAbstract> data =
      std::dynamic_pointer_cast<IntegratedObserverDataAbstract>(
          model.createData());
  BOOST_REQUIRE(data != nullptr);

  const Eigen::VectorXd x = state->rand();
  const Eigen::VectorXd u = Eigen::VectorXd::Random(dynamics->get_nu());
  const Eigen::VectorXd tau_meas = Eigen::VectorXd::Random(actuation->get_nu());
  const Eigen::VectorXd w = Eigen::VectorXd::Random(state->get_ndx());
  model.update_tau(tau_meas);
  Eigen::VectorXd observer_u(model.get_nu());
  observer_u << w, u;
  model.calc(data, x, observer_u);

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

  model.calcDiff(data, x, observer_u);
  const auto& projection = *dyn_data->projection;
  BOOST_CHECK(projection.N.isApprox(expected_projector, 1e-10));
  BOOST_CHECK(projection.wc.isApprox(expected_projected_noise, 1e-10));
  BOOST_REQUIRE(projection.dwc_dx.allFinite());
  check_projection_derivatives(*dynamics, x, u, w, projection.dwc_dx);
}

}  // namespace

void register_unit_tests() {
  framework::master_test_suite().add(BOOST_TEST_CASE(
      &test_integrated_observer_base_projector_uses_active_contacts));
  framework::master_test_suite().add(BOOST_TEST_CASE(
      &test_integrated_observer_base_inverse_projector_recomputes_kkt));
}

bool init_function() {
  register_unit_tests();
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
