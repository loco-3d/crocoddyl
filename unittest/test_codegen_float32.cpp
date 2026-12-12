///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include "codegen-multibody.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

void test_codegen_4DoFArm() {
  typedef float Scalar;
  typedef CppAD::AD<CppAD::cg::CG<Scalar>> ADScalar;
  typedef crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;
  typedef crocoddyl::MathBaseTpl<Scalar>::Vector3s Vector3s;

  const auto reference = build_arm_action_model<Scalar>();
  crocoddyl::ActionModelCodeGenTpl<Scalar> generated(
      build_arm_action_model<ADScalar>(), "pyrene_arm_running_float32", false,
      3, set_arm_target<ADScalar>);
  const auto reference_data = reference->createData();
  const auto generated_data = generated.createData();

  const Vector3s target = Vector3s::Random();
  set_arm_target(reference, target);
  generated.update_p(generated_data, target);

  const VectorXs x = reference->get_state()->rand();
  const VectorXs u = VectorXs::Random(reference->get_nu());
  reference->calc(reference_data, x, u);
  reference->calcDiff(reference_data, x, u);
  generated.calc(generated_data, x, u);
  generated.calcDiff(generated_data, x, u);
  compare_codegen_action_data(*generated_data, *reference_data, 1e-5f, 1e-4f,
                              1e-3f);
}

void test_codegen_bipedal() {
  typedef float Scalar;
  typedef CppAD::AD<CppAD::cg::CG<Scalar>> ADScalar;
  typedef crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;

  const auto reference = build_bipedal_action_model<Scalar>();
  crocoddyl::ActionModelCodeGenTpl<Scalar> generated(
      build_bipedal_action_model<ADScalar>(), "pyrene_biped_float32", false, 0,
      [](std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADScalar>>,
         const Eigen::Ref<const crocoddyl::MathBaseTpl<ADScalar>::VectorXs>&) {
      },
      crocoddyl::defaultCompilerType(), "-O0");
  const auto reference_data = reference->createData();
  const auto generated_data = generated.createData();

  const VectorXs x = reference->get_state()->rand();
  const VectorXs u = VectorXs::Random(reference->get_nu());
  reference->calc(reference_data, x, u);
  reference->calcDiff(reference_data, x, u);
  generated.calc(generated_data, x, u);
  generated.calcDiff(generated_data, x, u);
  compare_codegen_action_data(*generated_data, *reference_data, 1e-5f, 1e-3f,
                              1e-3f);
}

bool init_function() {
  const std::string test_name = "test_codegen_float32";
  test_suite* ts = BOOST_TEST_SUITE(test_name);
  ts->add(BOOST_TEST_CASE(&test_codegen_4DoFArm));
  ts->add(BOOST_TEST_CASE(&test_codegen_bipedal));
  framework::master_test_suite().add(ts);

  return true;
}

int main(int argc, char* argv[]) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
