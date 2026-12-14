///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, University of Edinburgh, University of Oxford,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <cmath>
#include <pinocchio/math/quaternion.hpp>

#include "crocoddyl/core/activations/quadratic-barrier.hpp"
#include "crocoddyl/multibody/friction-cone.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

void test_constructor() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone cone(R, mu, nf, false, 0.2, 100.);
  BOOST_CHECK(cone.get_R().isApprox(R));
  BOOST_CHECK_EQUAL(cone.get_mu(), mu);
  BOOST_CHECK_EQUAL(cone.get_nf(), nf);
  BOOST_CHECK(!cone.get_inner_appr());
  BOOST_CHECK_EQUAL(cone.get_A().rows(), nf + 1);
  BOOST_CHECK_EQUAL(cone.get_lb().size(), nf + 1);
  BOOST_CHECK_EQUAL(cone.get_ub().size(), nf + 1);

  const crocoddyl::FrictionCone copied(cone);
  crocoddyl::FrictionCone assigned;
  assigned = cone;
  const auto casted = cone.cast<double>();
  const crocoddyl::FrictionCone* const variants[] = {&copied, &assigned,
                                                     &casted};
  for (const auto* variant : variants) {
    BOOST_CHECK(variant->get_R().isApprox(R));
    BOOST_CHECK_EQUAL(variant->get_mu(), mu);
    BOOST_CHECK_EQUAL(variant->get_nf(), nf);
    BOOST_CHECK(!variant->get_inner_appr());
    BOOST_CHECK_EQUAL(variant->get_min_nforce(), 0.2);
    BOOST_CHECK_EQUAL(variant->get_max_nforce(), 100.);
    BOOST_CHECK(variant->get_A().isApprox(cone.get_A()));
    BOOST_CHECK(variant->get_lb() == cone.get_lb());
    BOOST_CHECK(variant->get_ub() == cone.get_ub());
  }
}

void test_inner_approximation_of_friction_cone() {
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone cone(Eigen::Matrix3d::Identity(), mu, nf, true);
  const double expected =
      -mu * std::cos(crocoddyl::pi<double>() / static_cast<double>(nf));
  BOOST_CHECK(cone.get_A().col(2).head(nf).isConstant(expected, 1e-11));
}

void test_A_matrix_with_rotation_change() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone aligned(Eigen::Matrix3d::Identity(), mu, nf,
                                        false);
  const crocoddyl::FrictionCone rotated(R, mu, nf, false);
  BOOST_CHECK((aligned.get_A() - rotated.get_A() * R).isZero(1e-9));
}

void test_force_along_friction_cone_normal() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone cone(R, mu, nf, false);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  const Eigen::Vector3d force = random_real_in_range(0., 100.) * R.col(2);
  activation.calc(data, cone.get_A() * force);
  BOOST_CHECK_EQUAL(data->a_value, 0.);
}

void test_negative_force_along_friction_cone_normal() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone cone(R, mu, nf, false);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  const Eigen::Vector3d force = -random_real_in_range(0., 100.) * R.col(2);
  const Eigen::VectorXd r = cone.get_A() * force;
  BOOST_CHECK((r.head(nf).array() > 0.).all());
  BOOST_CHECK_CLOSE(r[nf], -force.norm(), 1e-9);
  activation.calc(data, r);
  BOOST_CHECK_GT(data->a_value, 0.);
}

void test_tangential_force_outside_friction_cone() {
  const double mu = random_real_in_range(0.01, 1.);
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::FrictionCone cone(Eigen::Matrix3d::Identity(), mu, nf,
                                     false);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  const Eigen::Vector3d force =
      -random_real_in_range(0., 100.) * Eigen::Vector3d::UnitX();
  const Eigen::VectorXd r = cone.get_A() * force;
  BOOST_CHECK_EQUAL(r[nf], 0.);
  activation.calc(data, r);
  BOOST_CHECK_GT(data->a_value, 0.);
}

bool init_function() {
  auto& suite = framework::master_test_suite();
  suite.add(BOOST_TEST_CASE(&test_constructor));
  suite.add(BOOST_TEST_CASE(&test_inner_approximation_of_friction_cone));
  suite.add(BOOST_TEST_CASE(&test_A_matrix_with_rotation_change));
  suite.add(BOOST_TEST_CASE(&test_force_along_friction_cone_normal));
  suite.add(BOOST_TEST_CASE(&test_negative_force_along_friction_cone_normal));
  suite.add(BOOST_TEST_CASE(&test_tangential_force_outside_friction_cone));
  return true;
}

int main(int argc, char* argv[]) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
