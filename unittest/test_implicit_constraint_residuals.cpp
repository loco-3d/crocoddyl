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

#include "crocoddyl/multibody/actuations/multibody.hpp"
#include "crocoddyl/multibody/data/implicit-constraints.hpp"
#include "crocoddyl/multibody/implicit-constraints/bilateral-contact.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "crocoddyl/multibody/residuals/contact-control-gravity.hpp"
#include "crocoddyl/multibody/residuals/contact-cop-position.hpp"
#include "crocoddyl/multibody/residuals/contact-force.hpp"
#include "crocoddyl/multibody/residuals/contact-friction-cone.hpp"
#include "crocoddyl/multibody/residuals/contact-wrench-cone.hpp"
#include "crocoddyl/multibody/residuals/impulse-com.hpp"
#include "factory/pinocchio_model.hpp"
#include "factory/state.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

namespace {

template <typename Scalar>
void test_generic_residual_collectors() {
  typedef crocoddyl::StateMultibodyTpl<Scalar> State;
  typedef crocoddyl::ContactModelTpl<Scalar> Contact;
  typedef crocoddyl::ImplicitConstraintModelMultipleTpl<Scalar> Multiple;
  typedef crocoddyl::ImplicitConstraintDataMultipleTpl<Scalar> MultipleData;
  typedef crocoddyl::ActuationModelMultibodyTpl<Scalar> Actuation;
  typedef crocoddyl::ResidualModelAbstractTpl<Scalar> Residual;
  typedef crocoddyl::DataCollectorAbstractTpl<Scalar> Collector;
  typedef crocoddyl::MathBaseTpl<Scalar> MathBase;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  const std::shared_ptr<crocoddyl::StateMultibody> state64 =
      std::static_pointer_cast<crocoddyl::StateMultibody>(
          StateModelFactory().create(StateModelTypes::StateMultibody_TalosArm));
  const std::shared_ptr<State> state =
      std::make_shared<State>(state64->template cast<Scalar>());
  const pinocchio::FrameIndex id = 2;
  const std::size_t nu = state->get_nv();
  const typename Contact::MaskArray full_mask = {
      {true, true, true, true, true, true}};
  const typename Contact::SE3 reference =
      state->get_pinocchio()->frames[id].placement;
  const auto add_contact = [&](Multiple& manager,
                               const typename Contact::MaskArray& mask,
                               const pinocchio::ReferenceFrame frame) {
    const auto contact = std::make_shared<Contact>(
        state, id, reference, frame, nu, Contact::Vector2s::Zero(), mask);
    manager.addConstraint("contact", contact);
  };
  Multiple manager(state, nu);
  add_contact(manager, full_mask, pinocchio::LOCAL_WORLD_ALIGNED);
  pinocchio::DataTpl<Scalar> pinocchio_data(*state->get_pinocchio());
  const auto constraints = manager.createData(&pinocchio_data);
  const VectorXs x = state->rand();
  const VectorXs u = VectorXs::LinSpaced(nu, Scalar(-0.6), Scalar(0.8));
  const auto evaluate = [&](Residual& residual, Collector& shared) {
    const auto data = residual.createData(&shared);
    residual.calc(data, x, u);
    residual.calcDiff(data, x, u);
    BOOST_REQUIRE_EQUAL(data->r.size(), residual.get_nr());
    return data;
  };

  crocoddyl::unittest::updateAllPinocchio(state->get_pinocchio().get(),
                                          &pinocchio_data, x);
  manager.calc(constraints, x);
  manager.calcDiff(constraints, x);
  const VectorXs force = VectorXs::LinSpaced(6, Scalar(0.4), Scalar(2.4));
  const MatrixXs df_dx = MatrixXs::Random(6, state->get_ndx());
  const MatrixXs df_du = MatrixXs::Random(6, nu);
  manager.updateForce(constraints, force);
  manager.updateForceDiff(constraints, df_dx, df_du);
  manager.updateVelocity(
      constraints,
      VectorXs::LinSpaced(state->get_nv(), Scalar(-0.2), Scalar(0.3)));
  manager.updateVelocityDiff(
      constraints, MatrixXs::Identity(state->get_nv(), state->get_ndx()));

  Actuation actuation(state);
  const auto actuation_data = actuation.createData();
  actuation.calc(actuation_data, x, u);
  actuation.calcDiff(actuation_data, x, u);

  crocoddyl::DataCollectorImplicitConstraintTpl<Scalar> force_shared(
      constraints);
  crocoddyl::DataCollectorMultibodyInImplicitConstraintTpl<Scalar>
      multibody_shared(&pinocchio_data, constraints);
  crocoddyl::DataCollectorActMultibodyInImplicitConstraintTpl<Scalar>
      actuation_shared(&pinocchio_data, actuation_data, constraints);

  const pinocchio::ForceTpl<Scalar> zero_force =
      pinocchio::ForceTpl<Scalar>::Zero();
  crocoddyl::ResidualModelContactForceTpl<Scalar> force_residual(
      state, id, zero_force, 6, nu, true);
  const auto force_data = evaluate(force_residual, force_shared);
  BOOST_CHECK(force_data->r.isApprox(force));
  BOOST_CHECK(force_data->Rx.isApprox(df_dx));
  BOOST_CHECK(force_data->Ru.isApprox(df_du));

  const typename MathBase::Matrix3s rotation = MathBase::Matrix3s::Identity();
  const typename MathBase::Vector2s box(Scalar(0.1), Scalar(0.2));
  crocoddyl::ResidualModelContactFrictionConeTpl<Scalar> friction_residual(
      state, id, crocoddyl::FrictionConeTpl<Scalar>(rotation, Scalar(0.7)), nu,
      true);
  crocoddyl::ResidualModelContactWrenchConeTpl<Scalar> wrench_residual(
      state, id, crocoddyl::WrenchConeTpl<Scalar>(rotation, Scalar(0.7), box),
      nu, true);
  crocoddyl::ResidualModelContactCoPPositionTpl<Scalar> cop_residual(
      state, id, crocoddyl::CoPSupportTpl<Scalar>(rotation, box), nu, true);

  const auto friction_data = evaluate(friction_residual, force_shared);
  const auto& A = friction_residual.get_reference().get_A();
  BOOST_CHECK(friction_data->r.isApprox(A * force.head(3)));
  BOOST_CHECK(friction_data->Rx.isApprox(A * df_dx.topRows(3)));
  BOOST_CHECK(friction_data->Ru.isApprox(A * df_du.topRows(3)));

  const typename Contact::MaskArray local_masks[] = {
      {{false, false, true, false, false, false}},
      {{true, false, true, false, false, false}},
      {{true, true, true, false, false, false}},
      full_mask};
  for (const auto& contact_mask : local_masks) {
    const auto nc = std::count(contact_mask.begin(), contact_mask.end(), true);
    BOOST_TEST_INFO_SCOPE("Local contact with " << nc << " active axes");
    Multiple local_manager(state, nu);
    add_contact(local_manager, contact_mask, pinocchio::LOCAL);
    const auto local_data = local_manager.createData(&pinocchio_data);
    local_manager.calc(local_data, x);
    local_manager.calcDiff(local_data, x);
    const VectorXs local_force =
        VectorXs::LinSpaced(nc, Scalar(0.4), Scalar(2.4));
    const MatrixXs local_df_dx = MatrixXs::Random(nc, state->get_ndx());
    const MatrixXs local_df_du = MatrixXs::Random(nc, nu);
    local_manager.updateForce(local_data, local_force);
    local_manager.updateForceDiff(local_data, local_df_dx, local_df_du);
    crocoddyl::DataCollectorImplicitConstraintTpl<Scalar> local_shared(
        local_data);

    if (nc != 2) {
      crocoddyl::ResidualModelContactForceTpl<Scalar> local_force_residual(
          state, id, zero_force, nc, nu, true);
      const auto data = evaluate(local_force_residual, local_shared);
      BOOST_REQUIRE_EQUAL(data->r.size(), nc);
      BOOST_CHECK(data->r.isApprox(local_force));
      BOOST_CHECK(data->Rx.isApprox(local_df_dx));
      BOOST_CHECK(data->Ru.isApprox(local_df_du));

      crocoddyl::ResidualModelContactForceTpl<Scalar> wrong_dimension_residual(
          state, id, zero_force, nc == 6 ? 5 : nc + 1, nu, true);
      BOOST_CHECK_THROW(wrong_dimension_residual.createData(&local_shared),
                        crocoddyl::Exception);
    }

    if (nc == 1) {
      continue;
    }
    const auto data = evaluate(friction_residual, local_shared);
    if (nc == 2) {
      BOOST_CHECK(data->r.isApprox(A.col(0) * local_force[0] +
                                   A.col(2) * local_force[1]));
      BOOST_CHECK(data->Rx.isApprox(A.col(0) * local_df_dx.row(0) +
                                    A.col(2) * local_df_dx.row(1)));
      BOOST_CHECK(data->Ru.isApprox(A.col(0) * local_df_du.row(0) +
                                    A.col(2) * local_df_du.row(1)));
    } else {
      BOOST_CHECK(data->r.isApprox(A * local_force.head(3)));
      BOOST_CHECK(data->Rx.isApprox(A * local_df_dx.topRows(3)));
      BOOST_CHECK(data->Ru.isApprox(A * local_df_du.topRows(3)));
    }
  }

  const typename Contact::MaskArray unsupported_masks[] = {
      {{true, false, false, false, false, false}},
      {{true, true, false, false, false, false}},
      {{true, true, false, true, false, false}},
      {{true, true, true, true, false, false}},
      {{true, true, true, true, true, false}}};
  for (const auto& contact_mask : unsupported_masks) {
    const auto nc = std::count(contact_mask.begin(), contact_mask.end(), true);
    BOOST_TEST_INFO_SCOPE("Unsupported contact with " << nc << " active axes");
    Multiple unsupported_manager(state, nu);
    add_contact(unsupported_manager, contact_mask, pinocchio::LOCAL);
    crocoddyl::DataCollectorImplicitConstraintTpl<Scalar> unsupported_shared(
        unsupported_manager.createData(&pinocchio_data));

    crocoddyl::ResidualModelContactForceTpl<Scalar> unsupported_force(
        state, id, zero_force, nc, nu, true);
    BOOST_CHECK_THROW(unsupported_force.createData(&unsupported_shared),
                      crocoddyl::Exception);
    BOOST_CHECK_THROW(friction_residual.createData(&unsupported_shared),
                      crocoddyl::Exception);
    BOOST_CHECK_THROW(wrench_residual.createData(&unsupported_shared),
                      crocoddyl::Exception);
    BOOST_CHECK_THROW(cop_residual.createData(&unsupported_shared),
                      crocoddyl::Exception);
  }

  const auto wrench_data = evaluate(wrench_residual, force_shared);
  const auto& wrench_matrix = wrench_residual.get_reference().get_A();
  BOOST_CHECK(wrench_data->r.isApprox(wrench_matrix * force));
  BOOST_CHECK(wrench_data->Rx.isApprox(wrench_matrix * df_dx));
  BOOST_CHECK(wrench_data->Ru.isApprox(wrench_matrix * df_du));

  const auto cop_data = evaluate(cop_residual, force_shared);
  const auto& cop_matrix = cop_residual.get_reference().get_A();
  BOOST_CHECK(cop_data->r.isApprox(cop_matrix * force));
  BOOST_CHECK(cop_data->Rx.isApprox(cop_matrix * df_dx));
  BOOST_CHECK(cop_data->Ru.isApprox(cop_matrix * df_du));

  crocoddyl::ResidualModelContactControlGravTpl<Scalar> gravity_residual(state,
                                                                         nu);
  const auto gravity_data = evaluate(gravity_residual, actuation_shared);
  BOOST_CHECK(gravity_data->r.allFinite());
  BOOST_CHECK(gravity_data->Rx.allFinite());
  BOOST_CHECK(gravity_data->Ru.isApprox(actuation_data->dtau_du));

  crocoddyl::ResidualModelImpulseCoMTpl<Scalar> com_residual(state);
  const auto com_data = com_residual.createData(&multibody_shared);
  com_residual.calc(com_data, x, VectorXs());
  com_residual.calcDiff(com_data, x, VectorXs());
  BOOST_CHECK_EQUAL(com_data->r.size(), 3);
  BOOST_CHECK(com_data->r.allFinite());
  BOOST_CHECK(com_data->Rx.allFinite());

  crocoddyl::DataCollectorImplicitConstraintTpl<Scalar> copied_force_shared(
      force_shared);
  BOOST_CHECK(copied_force_shared.constraints == constraints);
  crocoddyl::DataCollectorActMultibodyInImplicitConstraintTpl<Scalar>
      copied_actuation_shared(actuation_shared);
  BOOST_CHECK(copied_actuation_shared.constraints == constraints);
  BOOST_CHECK(copied_actuation_shared.actuation == actuation_data);

  Multiple empty_manager(state, state->get_nv());
  const std::shared_ptr<MultipleData> empty_data =
      empty_manager.createData(&pinocchio_data);
  crocoddyl::DataCollectorImplicitConstraintTpl<Scalar> empty_shared(
      empty_data);
  BOOST_CHECK_THROW(force_residual.createData(&empty_shared), std::exception);
}

}  // namespace

bool init_function() {
  test_suite* ts = BOOST_TEST_SUITE("test_implicit_constraint_residuals");
  ts->add(BOOST_TEST_CASE(&test_generic_residual_collectors<double>));
  ts->add(BOOST_TEST_CASE(&test_generic_residual_collectors<float>));
  framework::master_test_suite().add(ts);
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
