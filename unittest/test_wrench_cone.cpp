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
#include "crocoddyl/multibody/friction-cone.hpp"
#include "crocoddyl/multibody/wrench-cone.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

void test_constructor() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const Eigen::Vector2d center(0.02, -0.03);
  const crocoddyl::WrenchCone cone(R, mu, box, center, nf, false, 0.2, 100.);
  BOOST_CHECK(cone.get_R().isApprox(R));
  BOOST_CHECK(cone.get_box().isApprox(box));
  BOOST_CHECK_EQUAL(cone.get_mu(), mu);
  BOOST_CHECK_EQUAL(cone.get_nf(), nf);
  BOOST_CHECK(!cone.get_inner_appr());
  BOOST_CHECK_EQUAL(cone.get_A().rows(), nf + 13);
  BOOST_CHECK_EQUAL(cone.get_lb().size(), nf + 13);
  BOOST_CHECK_EQUAL(cone.get_ub().size(), nf + 13);

  const crocoddyl::WrenchCone copied(cone);
  crocoddyl::WrenchCone assigned;
  assigned = cone;
  const auto casted = cone.cast<double>();
  const crocoddyl::WrenchCone* const variants[] = {&copied, &assigned, &casted};
  for (const auto* variant : variants) {
    BOOST_CHECK(variant->get_R().isApprox(R));
    BOOST_CHECK(variant->get_box().isApprox(box));
    BOOST_CHECK(variant->get_center().isApprox(center));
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

void test_against_friction_cone() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::WrenchCone wrench(R, mu, box, nf, true, 0., 100.);
  const crocoddyl::FrictionCone friction(R, mu, nf, true, 0., 100.);
  const Eigen::Index rows = friction.get_A().rows();

  BOOST_CHECK(wrench.get_A().topLeftCorner(rows, 3) == friction.get_A());
  BOOST_CHECK(wrench.get_lb().head(rows) == friction.get_lb());
  BOOST_CHECK(wrench.get_ub().head(rows) == friction.get_ub());
}

void test_against_cop_support() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const std::size_t nf = 2 * random_int_in_range(2, 16);
  const crocoddyl::WrenchCone wrench(R, mu, box, nf, true, 0., 100.);
  const crocoddyl::CoPSupport support(R, box);

  BOOST_CHECK(wrench.get_A().middleRows<4>(nf + 1) == support.get_A());
  BOOST_CHECK(wrench.get_lb().segment<4>(nf + 1) == support.get_lb());
  BOOST_CHECK(wrench.get_ub().segment<4>(nf + 1) == support.get_ub());
}

void test_force_along_wrench_cone_normal() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const crocoddyl::WrenchCone cone(R, mu, box);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
  wrench.head<3>() = random_real_in_range(0., 100.) * R.col(2);
  activation.calc(data, cone.get_A() * wrench);
  BOOST_CHECK_EQUAL(data->a_value, 0.);
}

void test_negative_force_along_wrench_cone_normal() {
  Eigen::Quaterniond q;
  pinocchio::quaternion::uniformRandom(q);
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const crocoddyl::WrenchCone cone(R, mu, box);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
  wrench.head<3>() = -random_real_in_range(0., 100.) * R.col(2);
  const Eigen::VectorXd r = cone.get_A() * wrench;
  BOOST_CHECK((r.head(cone.get_nf()).array() > 0.).all());
  activation.calc(data, r);
  BOOST_CHECK_GT(data->a_value, 0.);
}

void test_setter() {
  const Eigen::Vector2d box(0.1, 0.05);
  crocoddyl::WrenchCone cone(Eigen::Matrix3d::Identity(), 0.5, box);
  cone.set_mu(0.7);
  BOOST_CHECK_EQUAL(cone.get_mu(), 0.7);
}

void test_offset_center() {
  const Eigen::Matrix3d R =
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(1., 2., 3.).normalized())
          .toRotationMatrix();
  const Eigen::Vector2d box(0.1, 0.05), center(0.02, -0.03);
  const crocoddyl::WrenchCone centered(R, 0.5, box);
  crocoddyl::WrenchCone shifted(centered);
  BOOST_CHECK(shifted.get_center().isZero());
  shifted.set_center(center);
  shifted.update();

  const Eigen::Vector3d offset = R.leftCols<2>() * center;
  crocoddyl::WrenchCone::Matrix6s transform =
      crocoddyl::WrenchCone::Matrix6s::Identity();
  for (Eigen::Index i = 0; i < 3; ++i) {
    transform.col(i).tail<3>() = Eigen::Vector3d::Unit(i).cross(offset);
  }
  BOOST_CHECK(shifted.get_A().isApprox(centered.get_A() * transform));
  BOOST_CHECK(shifted.get_lb() == centered.get_lb());
  BOOST_CHECK(shifted.get_ub() == centered.get_ub());

  auto casted = shifted.cast<float>();
  casted.update();
  BOOST_CHECK(casted.get_A().isApprox(shifted.get_A().cast<float>()));
}

void test_tangential_force_outside_wrench_cone() {
  const double mu = random_real_in_range(0.01, 1.);
  const Eigen::Vector2d box(random_real_in_range(0.01, 0.1),
                            random_real_in_range(0.01, 0.1));
  const crocoddyl::WrenchCone cone(Eigen::Matrix3d::Identity(), mu, box);
  crocoddyl::ActivationModelQuadraticBarrier activation(
      crocoddyl::ActivationBounds(cone.get_lb(), cone.get_ub()));
  const auto data = activation.createData();

  Eigen::VectorXd wrench = Eigen::VectorXd::Zero(6);
  wrench[0] = -random_real_in_range(0., 100.);
  activation.calc(data, cone.get_A() * wrench);
  BOOST_CHECK_GT(data->a_value, 0.);
}

bool init_function() {
  auto& suite = framework::master_test_suite();
  suite.add(BOOST_TEST_CASE(&test_constructor));
  suite.add(BOOST_TEST_CASE(&test_against_friction_cone));
  suite.add(BOOST_TEST_CASE(&test_against_cop_support));
  suite.add(BOOST_TEST_CASE(&test_force_along_wrench_cone_normal));
  suite.add(BOOST_TEST_CASE(&test_negative_force_along_wrench_cone_normal));
  suite.add(BOOST_TEST_CASE(&test_tangential_force_outside_wrench_cone));
  suite.add(BOOST_TEST_CASE(&test_setter));
  suite.add(BOOST_TEST_CASE(&test_offset_center));
  return true;
}

int main(int argc, char* argv[]) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
