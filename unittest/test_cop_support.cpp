///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2021-2025, University of Edinburgh, University of Oxford,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <pinocchio/math/quaternion.hpp>

#include "crocoddyl/core/activations/quadratic-barrier.hpp"
#include "crocoddyl/multibody/cop-support.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

void test_constructor() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const crocoddyl::CoPSupport support(R, box);
  BOOST_CHECK(support.get_R().isApprox(R));
  BOOST_CHECK(support.get_box().isApprox(box));
  BOOST_CHECK_EQUAL(support.get_A().rows(), 4);
  BOOST_CHECK_EQUAL(support.get_lb().size(), 4);
  BOOST_CHECK_EQUAL(support.get_ub().size(), 4);

  const crocoddyl::CoPSupport copied(support);
  crocoddyl::CoPSupport assigned;
  assigned = support;
  const auto casted = support.cast<double>();
  const crocoddyl::CoPSupport* const variants[] = {&copied, &assigned, &casted};
  for (const auto* variant : variants) {
    BOOST_CHECK(variant->get_R().isApprox(R));
    BOOST_CHECK(variant->get_box().isApprox(box));
    BOOST_CHECK(variant->get_A().isApprox(support.get_A()));
    BOOST_CHECK(variant->get_lb() == support.get_lb());
    BOOST_CHECK(variant->get_ub() == support.get_ub());
  }
}

void test_A_matrix_with_rotation_change() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const crocoddyl::CoPSupport aligned(Eigen::Matrix3d::Identity(), box);
  const crocoddyl::CoPSupport rotated(R, box);
  BOOST_CHECK(
      (aligned.get_A().leftCols<3>() - rotated.get_A().leftCols<3>() * R)
          .isZero(1e-9));
  BOOST_CHECK(
      (aligned.get_A().rightCols<3>() - rotated.get_A().rightCols<3>() * R)
          .isZero(1e-9));
}

void test_cop_support_moment_limits() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const Eigen::Vector2d box(0.12, 0.07);
  const crocoddyl::CoPSupport support(R, box);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(support.get_lb(), support.get_ub()));
  const auto data = activation.createData();

  const double normal_force = 20.;
  Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
  wrench.head<3>() = normal_force * R.col(2);
  activation.calc(data, support.get_A() * wrench);
  BOOST_CHECK_EQUAL(data->a_value, 0.);

  for (Eigen::Index axis = 0; axis < 2; ++axis) {
    const double moment_limit = normal_force * box[1 - axis] / 2.;
    wrench.tail<3>() = (0.99 * moment_limit) * R.col(axis);
    activation.calc(data, support.get_A() * wrench);
    BOOST_CHECK_EQUAL(data->a_value, 0.);

    wrench.tail<3>() = (1.01 * moment_limit) * R.col(axis);
    activation.calc(data, support.get_A() * wrench);
    BOOST_CHECK_GT(data->a_value, 0.);
  }
}

bool init_function() {
  auto& suite = framework::master_test_suite();
  suite.add(BOOST_TEST_CASE(&test_constructor));
  suite.add(BOOST_TEST_CASE(&test_A_matrix_with_rotation_change));
  suite.add(BOOST_TEST_CASE(&test_cop_support_moment_limits));
  return true;
}

int main(int argc, char* argv[]) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
