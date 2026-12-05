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

#include <pinocchio/algorithm/model.hpp>
#include <pinocchio/container/aligned-vector.hpp>
#include <pinocchio/parsers/srdf.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include "crocoddyl/core/activations/quadratic-barrier.hpp"
#include "crocoddyl/core/activations/weighted-quadratic-barrier.hpp"
#include "crocoddyl/core/codegen/action.hpp"
#include "crocoddyl/core/constraints/constraint-manager.hpp"
#include "crocoddyl/core/costs/cost-sum.hpp"
#include "crocoddyl/core/costs/residual.hpp"
#include "crocoddyl/core/integrator/euler.hpp"
#include "crocoddyl/core/integrator/time.hpp"
#include "crocoddyl/core/residuals/control.hpp"
#include "crocoddyl/core/utils/callbacks.hpp"
#include "crocoddyl/multibody/actuations/floating-base.hpp"
#include "crocoddyl/multibody/actuations/multibody.hpp"
#include "crocoddyl/multibody/dynamics/constrained-forward.hpp"
#include "crocoddyl/multibody/implicit-constraints/bilateral-contact.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "crocoddyl/multibody/residuals/centroidal-momentum.hpp"
#include "crocoddyl/multibody/residuals/com-position.hpp"
#include "crocoddyl/multibody/residuals/contact-force.hpp"
#include "crocoddyl/multibody/residuals/frame-placement.hpp"
#include "crocoddyl/multibody/residuals/frame-rotation.hpp"
#include "crocoddyl/multibody/residuals/frame-translation.hpp"
#include "crocoddyl/multibody/residuals/frame-velocity.hpp"
#include "crocoddyl/multibody/residuals/state.hpp"
#include "crocoddyl/multibody/states/multibody.hpp"
#include "factory/solver.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

template <typename MatrixLike>
void check_codegen_matrix_approx(const MatrixLike& lhs, const MatrixLike& rhs,
                                 const typename MatrixLike::Scalar tol,
                                 const std::string& name) {
  const typename MatrixLike::Scalar max_err = (lhs - rhs).cwiseAbs().maxCoeff();
  BOOST_TEST_MESSAGE(name << " max abs err = " << max_err);
  BOOST_CHECK(lhs.isApprox(rhs, tol));
}

/// \brief Changing the environment variables in a autodiff model. This function
/// needs to be passed to the ActionModelCodeGen in order to make the calc and
/// calcdiff be dependent on
///        some parameter of the action model (like a cost reference). Inside
///        the function definition, set the env_vector where you want it to be
///        defined inside ad_model.
/// \param[in,out] ad_model    the ActionModelCodeGen that needs to be recorded
/// \param[in]     env_vector  the environment vector which would be set in
/// ad_model.
template <typename Scalar>
void change_env(
    std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> > ad_model,
    const Eigen::Ref<const typename crocoddyl::MathBaseTpl<Scalar>::VectorXs>&
        env_vector) {
  typedef typename crocoddyl::ResidualModelFrameTranslationTpl<Scalar>
      ResidualModelFrameTranslation;
  typedef typename crocoddyl::DynamicsModelConstrainedForwardTpl<Scalar>
      DynamicsModelConstrainedForward;

  crocoddyl::IntegratedActionModelEulerTpl<Scalar>* m =
      static_cast<crocoddyl::IntegratedActionModelEulerTpl<Scalar>*>(
          ad_model.get());
  DynamicsModelConstrainedForward* md =
      static_cast<DynamicsModelConstrainedForward*>(m->get_dynamics().get());
  std::shared_ptr<ResidualModelFrameTranslation> residual =
      std::static_pointer_cast<ResidualModelFrameTranslation>(
          m->get_costs()
              ->get_costs()
              .find("gripperTrans")
              ->second->cost->get_residual());
  residual->set_id(md->get_pinocchio().getFrameId("gripper_left_joint"));
  residual->set_reference(env_vector);
}

template <typename Scalar>
const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> >
build_arm_action_model() {
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Vector3s Vector3s;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Matrix3s Matrix3s;
  typedef typename crocoddyl::CostModelAbstractTpl<Scalar> CostModelAbstract;
  typedef typename crocoddyl::CostModelResidualTpl<Scalar> CostModelResidual;
  typedef typename crocoddyl::ResidualModelFramePlacementTpl<Scalar>
      ResidualModelFramePlacement;
  typedef typename crocoddyl::ResidualModelFrameTranslationTpl<Scalar>
      ResidualModelFrameTranslation;
  typedef typename crocoddyl::ResidualModelFrameRotationTpl<Scalar>
      ResidualModelFrameRotation;
  typedef typename crocoddyl::ResidualModelFrameVelocityTpl<Scalar>
      ResidualModelFrameVelocity;
  typedef typename crocoddyl::ResidualModelStateTpl<Scalar> ResidualModelState;
  typedef typename crocoddyl::ResidualModelControlTpl<Scalar>
      ResidualModelControl;
  typedef typename crocoddyl::CostModelSumTpl<Scalar> CostModelSum;
  typedef typename crocoddyl::ActionModelAbstractTpl<Scalar>
      ActionModelAbstract;
  typedef typename crocoddyl::ActuationModelMultibodyTpl<Scalar>
      ActuationModelMultibody;
  typedef typename crocoddyl::ConstraintModelManagerTpl<Scalar>
      ConstraintModelManager;
  typedef typename crocoddyl::DynamicsModelConstrainedForwardTpl<Scalar>
      DynamicsModelConstrainedForward;
  typedef typename crocoddyl::ImplicitConstraintModelMultipleTpl<Scalar>
      ImplicitConstraintModelMultiple;
  typedef typename crocoddyl::IntegratedActionModelEulerTpl<Scalar>
      IntegratedActionModelEuler;
  typedef typename crocoddyl::IntegratorTimeTpl<Scalar> IntegratorTime;

  typedef typename crocoddyl::ActivationBoundsTpl<Scalar> ActivationBounds;
  typedef typename crocoddyl::ActivationModelQuadraticBarrierTpl<Scalar>
      ActivationModelQuadraticBarrier;
  typedef typename crocoddyl::ActivationModelWeightedQuadraticBarrierTpl<Scalar>
      ActivationModelWeightedQuadraticBarrier;

  // because urdf is not supported with all scalar types.
  pinocchio::ModelTpl<double> modeld;
  pinocchio::urdf::buildModel(EXAMPLE_ROBOT_DATA_MODEL_DIR
                              "/talos_data/robots/talos_left_arm.urdf",
                              modeld);
  pinocchio::srdf::loadReferenceConfigurations(
      modeld, EXAMPLE_ROBOT_DATA_MODEL_DIR "/talos_data/srdf/talos.srdf",
      false);

  pinocchio::ModelTpl<Scalar> model_full(modeld.cast<Scalar>()), model;
  std::vector<pinocchio::JointIndex> locked_joints{5, 6, 7};
  pinocchio::buildReducedModel(model_full, locked_joints,
                               VectorXs::Zero(model_full.nq), model);

  std::shared_ptr<crocoddyl::StateMultibodyTpl<Scalar> > state =
      std::make_shared<crocoddyl::StateMultibodyTpl<Scalar> >(
          std::make_shared<pinocchio::ModelTpl<Scalar> >(model));

  std::shared_ptr<CostModelAbstract> goalTrackingCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelFramePlacement>(
                     state, model.getFrameId("gripper_left_joint"),
                     pinocchio::SE3Tpl<Scalar>(
                         Matrix3s::Identity(),
                         Vector3s(Scalar(0), Scalar(0), Scalar(.4)))));
  std::shared_ptr<CostModelAbstract> goalTranslationCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelFrameTranslation>(
                     state, model.getFrameId("gripper_left_joint"),
                     Vector3s(Scalar(0), Scalar(0), Scalar(.4))));
  std::shared_ptr<CostModelAbstract> goalRotationCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelFrameRotation>(
                     state, model.getFrameId("gripper_left_joint"),
                     Matrix3s::Identity()));
  std::shared_ptr<CostModelAbstract> goalVelocityCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelFrameVelocity>(
                     state, model.getFrameId("gripper_left_joint"),
                     pinocchio::MotionTpl<Scalar>(
                         Vector3s(Scalar(0), Scalar(0), Scalar(.4)),
                         Vector3s(Scalar(0), Scalar(0), Scalar(.4))),
                     pinocchio::ReferenceFrame::LOCAL));
  std::shared_ptr<CostModelAbstract> xRegCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelState>(state));
  std::shared_ptr<CostModelAbstract> uRegCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelControl>(state));

  // Create a cost model per the running and terminal action model.
  std::shared_ptr<CostModelSum> runningCostModel =
      std::make_shared<CostModelSum>(state);

  VectorXs lowlim = (model.lowerPositionLimit);
  VectorXs uplim = (model.upperPositionLimit);
  VectorXs xlb(model.nq + model.nv), xub(model.nq + model.nv);
  xlb << lowlim, -VectorXs::Ones(model.nv);
  xub << uplim, VectorXs::Ones(model.nv);

  // xlb.tail(model.nv) *= Scalar(-1) * std::numeric_limits<Scalar>::max();
  // xub.tail(model.nv) *= std::numeric_limits<Scalar>::max();

  VectorXs xweights(model.nv + model.nv);
  xweights.head(model.nv).fill(Scalar(10.));
  xweights.tail(model.nv).fill(Scalar(100.));

  ActivationBounds bounds(xlb, xub);
  std::shared_ptr<ActivationModelQuadraticBarrier> activation_bounded =
      std::make_shared<ActivationModelQuadraticBarrier>(bounds);
  std::shared_ptr<ActivationModelWeightedQuadraticBarrier>
      weighted_activation_bounded =
          std::make_shared<ActivationModelWeightedQuadraticBarrier>(bounds,
                                                                    xweights);

  std::shared_ptr<CostModelAbstract> jointLimitCost =
      std::make_shared<CostModelResidual>(
          state, activation_bounded,
          std::make_shared<ResidualModelState>(state));

  std::shared_ptr<CostModelAbstract> jointLimitCost2 =
      std::make_shared<CostModelResidual>(
          state, weighted_activation_bounded,
          std::make_shared<ResidualModelState>(state));

  // Then let's added the running and terminal cost functions
  runningCostModel->addCost("gripperPose", goalTrackingCost, Scalar(1));
  runningCostModel->addCost("gripperTrans", goalTranslationCost, Scalar(1));
  runningCostModel->addCost("gripperRot", goalRotationCost, Scalar(1));
  runningCostModel->addCost("gripperVel", goalVelocityCost, Scalar(1));
  runningCostModel->addCost("jointLim", jointLimitCost, Scalar(1e3));
  runningCostModel->addCost("jointLim2", jointLimitCost2, Scalar(1e3));
  runningCostModel->addCost("xReg", xRegCost, Scalar(1e-4));
  runningCostModel->addCost("uReg", uRegCost, Scalar(1e-4));

  // We define an actuation model
  std::shared_ptr<ActuationModelMultibody> actuation =
      std::make_shared<ActuationModelMultibody>(state);

  std::shared_ptr<ImplicitConstraintModelMultiple> constraints_dynamics =
      std::make_shared<ImplicitConstraintModelMultiple>(state,
                                                        actuation->get_nu());
  std::shared_ptr<DynamicsModelConstrainedForward> runningDynamics =
      std::make_shared<DynamicsModelConstrainedForward>(state, actuation,
                                                        constraints_dynamics);
  std::shared_ptr<ActionModelAbstract> runningModel =
      std::make_shared<IntegratedActionModelEuler>(
          runningDynamics, runningCostModel,
          std::shared_ptr<ConstraintModelManager>(),
          std::shared_ptr<
              crocoddyl::ControlParametrizationModelAbstractTpl<Scalar> >(),
          std::make_shared<IntegratorTime>(Scalar(1e-3)));
  return runningModel;
}

template <typename Scalar>
const std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> >
build_bipedal_action_model() {
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Vector2s Vector2s;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Vector3s Vector3s;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Vector6s Vector6s;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Matrix3s Matrix3s;
  typedef typename crocoddyl::CostModelAbstractTpl<Scalar> CostModelAbstract;
  typedef typename crocoddyl::CostModelResidualTpl<Scalar> CostModelResidual;
  typedef typename crocoddyl::ResidualModelFramePlacementTpl<Scalar>
      ResidualModelFramePlacement;
  typedef typename crocoddyl::ResidualModelStateTpl<Scalar> ResidualModelState;
  typedef typename crocoddyl::ResidualModelControlTpl<Scalar>
      ResidualModelControl;
  typedef typename crocoddyl::ResidualModelCoMPositionTpl<Scalar>
      ResidualModelCoMPosition;
  typedef typename crocoddyl::ResidualModelContactForceTpl<Scalar>
      ResidualModelContactForce;
  typedef typename crocoddyl::ResidualModelCentroidalMomentumTpl<Scalar>
      ResidualModelCentroidalMomentum;
  typedef typename crocoddyl::ContactModelTpl<Scalar> ContactModel;
  typedef typename crocoddyl::ConstraintModelManagerTpl<Scalar>
      ConstraintModelManager;
  typedef typename crocoddyl::CostModelSumTpl<Scalar> CostModelSum;
  typedef typename crocoddyl::DynamicsModelConstrainedForwardTpl<Scalar>
      DynamicsModelConstrainedForward;
  typedef typename crocoddyl::ImplicitConstraintModelMultipleTpl<Scalar>
      ImplicitConstraintModelMultiple;
  typedef typename crocoddyl::ActionModelAbstractTpl<Scalar>
      ActionModelAbstract;
  typedef typename crocoddyl::ActuationModelFloatingBaseTpl<Scalar>
      ActuationModelFloatingBase;
  typedef typename crocoddyl::IntegratedActionModelEulerTpl<Scalar>
      IntegratedActionModelEuler;
  typedef typename crocoddyl::IntegratorTimeTpl<Scalar> IntegratorTime;

  const std::string RF = "leg_right_6_joint";
  const std::string LF = "leg_left_6_joint";

  pinocchio::ModelTpl<double> modeld;
  pinocchio::urdf::buildModel(EXAMPLE_ROBOT_DATA_MODEL_DIR
                              "/talos_data/robots/talos_reduced.urdf",
                              pinocchio::JointModelFreeFlyer(), modeld);
  modeld.lowerPositionLimit.head<7>().array() = -1;
  modeld.upperPositionLimit.head<7>().array() = 1.;
  pinocchio::srdf::loadReferenceConfigurations(
      modeld, EXAMPLE_ROBOT_DATA_MODEL_DIR "/talos_data/srdf/talos.srdf",
      false);

  pinocchio::ModelTpl<Scalar> model(modeld.cast<Scalar>());
  std::shared_ptr<crocoddyl::StateMultibodyTpl<Scalar> > state =
      std::make_shared<crocoddyl::StateMultibodyTpl<Scalar> >(
          std::make_shared<pinocchio::ModelTpl<Scalar> >(model));

  std::shared_ptr<ActuationModelFloatingBase> actuation =
      std::make_shared<ActuationModelFloatingBase>(state);

  std::shared_ptr<CostModelAbstract> goalTrackingCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelFramePlacement>(
                     state, model.getFrameId("arm_right_7_joint"),
                     pinocchio::SE3Tpl<Scalar>(
                         Matrix3s::Identity(),
                         Vector3s(Scalar(.0), Scalar(.0), Scalar(.4))),
                     actuation->get_nu()));
  std::shared_ptr<CostModelAbstract> centroidalCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelCentroidalMomentum>(
                     state, Vector6s::Zero(), actuation->get_nu()));
  std::shared_ptr<CostModelAbstract> comCost =
      std::make_shared<CostModelResidual>(
          state, std::make_shared<ResidualModelCoMPosition>(
                     state, Vector3s::Zero(), actuation->get_nu()));
  std::shared_ptr<CostModelAbstract> contactForceCost =
      std::make_shared<CostModelResidual>(
          state,
          std::make_shared<ResidualModelContactForce>(
              state, model.getFrameId(RF), pinocchio::ForceTpl<Scalar>::Zero(),
              6, actuation->get_nu()));
  std::shared_ptr<CostModelAbstract> xRegCost =
      std::make_shared<CostModelResidual>(
          state,
          std::make_shared<ResidualModelState>(state, actuation->get_nu()));
  std::shared_ptr<CostModelAbstract> uRegCost =
      std::make_shared<CostModelResidual>(
          state,
          std::make_shared<ResidualModelControl>(state, actuation->get_nu()));

  // Create a cost model per the running and terminal action model.
  std::shared_ptr<CostModelSum> runningCostModel =
      std::make_shared<CostModelSum>(state, actuation->get_nu());

  // Then let's added the running and terminal cost functions
  runningCostModel->addCost("gripperPose", goalTrackingCost, Scalar(1));
  runningCostModel->addCost("xReg", xRegCost, Scalar(1e-4));
  runningCostModel->addCost("uReg", uRegCost, Scalar(1e-4));
  runningCostModel->addCost("contactforce", contactForceCost, Scalar(1e-4));
  runningCostModel->addCost("comcost", comCost, Scalar(1e-4));
  runningCostModel->addCost("centroidal", centroidalCost, Scalar(1e-4));

  std::shared_ptr<ImplicitConstraintModelMultiple> contact_models =
      std::make_shared<ImplicitConstraintModelMultiple>(state,
                                                        actuation->get_nu());
  typename ContactModel::MaskArray mask6d = {
      {true, true, true, true, true, true}};
  std::shared_ptr<ContactModel> support_contact_model6D =
      std::make_shared<ContactModel>(
          state, model.getFrameId(RF), pinocchio::SE3Tpl<Scalar>::Identity(),
          pinocchio::LOCAL_WORLD_ALIGNED, actuation->get_nu(),
          Vector2s(Scalar(0.), Scalar(50.)), mask6d);
  contact_models->addConstraint(
      model.frames[model.getFrameId(RF)].name + "_contact",
      support_contact_model6D);

  typename ContactModel::MaskArray mask3d = {
      {true, true, true, false, false, false}};
  std::shared_ptr<ContactModel> support_contact_model3D =
      std::make_shared<ContactModel>(
          state, model.getFrameId(LF), pinocchio::SE3Tpl<Scalar>::Identity(),
          pinocchio::LOCAL_WORLD_ALIGNED, actuation->get_nu(),
          Vector2s(Scalar(0.), Scalar(50.)), mask3d);
  contact_models->addConstraint(
      model.frames[model.getFrameId(LF)].name + "_contact",
      support_contact_model3D);

  std::shared_ptr<DynamicsModelConstrainedForward> runningDynamics =
      std::make_shared<DynamicsModelConstrainedForward>(state, actuation,
                                                        contact_models);
  std::shared_ptr<ActionModelAbstract> runningModel =
      std::make_shared<IntegratedActionModelEuler>(
          runningDynamics, runningCostModel,
          std::shared_ptr<ConstraintModelManager>(),
          std::shared_ptr<
              crocoddyl::ControlParametrizationModelAbstractTpl<Scalar> >(),
          std::make_shared<IntegratorTime>(Scalar(1e-3)));
  return runningModel;
}

void test_codegen_4DoFArm() {
  typedef float Scalar;
  typedef CppAD::cg::CG<Scalar> CGScalar;
  typedef CppAD::AD<CGScalar> ADScalar;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::Vector3s Vector3s;
  const Scalar tol_x = Scalar(1e-5);
  const Scalar tol_diff = Scalar(1e-4);
  typedef typename crocoddyl::ResidualModelFrameTranslationTpl<Scalar>
      ResidualModelFrameTranslation;

  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> > runningModelD =
      build_arm_action_model<Scalar>();
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADScalar> > runningModelAD =
      build_arm_action_model<ADScalar>();

  // The definition of the ActionModelCodeGen takes the size of the environment
  // variable, and the function setting the environment variable as arguments.
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> > runningModelCG =
      std::make_shared<crocoddyl::ActionModelCodeGenTpl<Scalar> >(
          runningModelAD, "pyrene_arm_running_float32", false, 3,
          change_env<ADScalar>);

  // Check that code-generated action model is the same as original.
  /**************************************************************************/
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> > runningDataCG =
      runningModelCG->createData();
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> > runningDataD =
      runningModelD->createData();

  // Change cost reference
  // ********************************************************/
  const Vector3s new_ref(Vector3s::Random());
  crocoddyl::ActionModelCodeGenTpl<Scalar>* rmcg =
      static_cast<crocoddyl::ActionModelCodeGenTpl<Scalar>*>(
          runningModelCG.get());
  rmcg->update_p(runningDataCG, new_ref);
  crocoddyl::IntegratedActionModelEulerTpl<Scalar>* m =
      static_cast<crocoddyl::IntegratedActionModelEulerTpl<Scalar>*>(
          runningModelD.get());
  crocoddyl::DynamicsModelConstrainedForwardTpl<Scalar>* md =
      static_cast<crocoddyl::DynamicsModelConstrainedForwardTpl<Scalar>*>(
          m->get_dynamics().get());

  std::shared_ptr<ResidualModelFrameTranslation> residual =
      std::static_pointer_cast<ResidualModelFrameTranslation>(
          m->get_costs()
              ->get_costs()
              .find("gripperTrans")
              ->second->cost->get_residual());
  residual->set_id(md->get_pinocchio().getFrameId("gripper_left_joint"));
  residual->set_reference(new_ref);
  /*************************************************************/

  VectorXs x_rand = runningModelCG->get_state()->rand();
  VectorXs u_rand = VectorXs::Random(runningModelCG->get_nu());
  runningModelD->calc(runningDataD, x_rand, u_rand);
  runningModelD->calcDiff(runningDataD, x_rand, u_rand);
  runningModelCG->calc(runningDataCG, x_rand, u_rand);
  runningModelCG->calcDiff(runningDataCG, x_rand, u_rand);

  check_codegen_matrix_approx(runningDataCG->xnext, runningDataD->xnext, tol_x,
                              "arm xnext");
  BOOST_CHECK_CLOSE(runningDataCG->cost, runningDataD->cost, Scalar(1e-3));
  check_codegen_matrix_approx(runningDataCG->Lx, runningDataD->Lx, tol_diff,
                              "arm Lx");
  check_codegen_matrix_approx(runningDataCG->Lu, runningDataD->Lu, tol_diff,
                              "arm Lu");
  check_codegen_matrix_approx(runningDataCG->Lxx, runningDataD->Lxx, tol_diff,
                              "arm Lxx");
  check_codegen_matrix_approx(runningDataCG->Lxu, runningDataD->Lxu, tol_diff,
                              "arm Lxu");
  check_codegen_matrix_approx(runningDataCG->Luu, runningDataD->Luu, tol_diff,
                              "arm Luu");
  check_codegen_matrix_approx(runningDataCG->Fx, runningDataD->Fx, tol_diff,
                              "arm Fx");
  check_codegen_matrix_approx(runningDataCG->Fu, runningDataD->Fu, tol_diff,
                              "arm Fu");
}

void test_codegen_bipedal() {
  typedef float Scalar;
  typedef CppAD::cg::CG<Scalar> CGScalar;
  typedef CppAD::AD<CGScalar> ADScalar;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;
  const Scalar tol_x = Scalar(1e-5);
  const Scalar tol_diff = Scalar(1e-3);
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> > runningModelD =
      build_bipedal_action_model<Scalar>();
  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<ADScalar> > runningModelAD =
      build_bipedal_action_model<ADScalar>();

  std::shared_ptr<crocoddyl::ActionModelAbstractTpl<Scalar> > runningModelCG =
      std::make_shared<crocoddyl::ActionModelCodeGenTpl<Scalar> >(
          runningModelAD, "pyrene_biped_float32");

  // Check that code-generated action model is the same as original.
  /**************************************************************************/
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> > runningDataCG =
      runningModelCG->createData();
  std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> > runningDataD =
      runningModelD->createData();
  VectorXs x_rand = runningModelCG->get_state()->rand();
  VectorXs u_rand = VectorXs::Random(runningModelCG->get_nu());
  runningModelD->calc(runningDataD, x_rand, u_rand);
  runningModelD->calcDiff(runningDataD, x_rand, u_rand);
  runningModelCG->calc(runningDataCG, x_rand, u_rand);
  runningModelCG->calcDiff(runningDataCG, x_rand, u_rand);

  check_codegen_matrix_approx(runningDataCG->xnext, runningDataD->xnext, tol_x,
                              "biped xnext");
  BOOST_CHECK_CLOSE(runningDataCG->cost, runningDataD->cost, Scalar(1e-3));
  check_codegen_matrix_approx(runningDataCG->Lx, runningDataD->Lx, tol_diff,
                              "biped Lx");
  check_codegen_matrix_approx(runningDataCG->Lu, runningDataD->Lu, tol_diff,
                              "biped Lu");
  check_codegen_matrix_approx(runningDataCG->Lxx, runningDataD->Lxx, tol_diff,
                              "biped Lxx");
  check_codegen_matrix_approx(runningDataCG->Lxu, runningDataD->Lxu, tol_diff,
                              "biped Lxu");
  check_codegen_matrix_approx(runningDataCG->Luu, runningDataD->Luu, tol_diff,
                              "biped Luu");
  check_codegen_matrix_approx(runningDataCG->Fx, runningDataD->Fx, tol_diff,
                              "biped Fx");
  check_codegen_matrix_approx(runningDataCG->Fu, runningDataD->Fu, tol_diff,
                              "biped Fu");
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
