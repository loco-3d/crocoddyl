///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_FRICTION_HPP_
#define CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_FRICTION_HPP_

#include <cmath>

#include "crocoddyl/multibody/actuations/joint-dynamics-base.hpp"

namespace crocoddyl {

/** @brief Supported differentiable friction parameterizations */
enum class JointFrictionType {
  Coulomb = 0,                         //!< Coulomb friction
  Viscous = 1,                         //!< Viscous friction
  Stribeck = 2,                        //!< Stribeck friction
  CoulombViscous = 3,                  //!< Coulomb and viscous friction
  CoulombStribeck = 4,                 //!< Coulomb and Stribeck friction
  ViscousStribeck = 5,                 //!< Viscous and Stribeck friction
  Full = 6,                            //!< All friction terms
  CoulombFixedSmoothing = 7,           //!< Coulomb with fixed smoothing
  StribeckFixedSmoothing = 8,          //!< Stribeck with fixed smoothing
  CoulombViscousFixedSmoothing = 9,    //!< Coulomb-viscous, fixed smoothing
  CoulombStribeckFixedSmoothing = 10,  //!< Coulomb-Stribeck, fixed smoothing
  ViscousStribeckFixedSmoothing = 11,  //!< Viscous-Stribeck, fixed smoothing
  FullFixedSmoothing = 12              //!< All terms with fixed smoothing
};

/** @brief Joint-friction data with cached hyperbolic-tangent terms */
template <typename _Scalar>
struct JointDynamicsDataFrictionTpl
    : public JointDynamicsDataAbstractTpl<_Scalar> {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef JointDynamicsDataAbstractTpl<Scalar> Base;

  /**
   * @brief Allocate friction data and initialize its velocity caches
   * @param[in] model Friction model used for sizing; it is not retained
   */
  template <template <typename Scalar> class Model>
  explicit JointDynamicsDataFrictionTpl(Model<Scalar>* const model);

  Scalar tanh1v;  //!< Cached first Stribeck hyperbolic-tangent term
  Scalar tanh2v;  //!< Cached second Stribeck hyperbolic-tangent term
  Scalar tanh4v;  //!< Cached Coulomb hyperbolic-tangent term
};

/**
 * @brief Differentiable one-DoF joint friction dynamics
 *
 * The selected mode combines Coulomb, viscous and Stribeck terms. Optimized
 * coefficients use the model parameterization, while fixed-smoothing modes
 * retain their smoothing coefficients outside \f$p\f$. Passive models have
 * \f$n_u=0\f$; active models map one command to one joint torque.
 */
template <typename _Scalar>
class JointDynamicsModelFrictionTpl
    : public JointDynamicsModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(JointDynamicsModelBase, JointDynamicsModelFrictionTpl)

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef JointDynamicsModelAbstractTpl<Scalar> Base;
  typedef JointDynamicsDataAbstractTpl<Scalar> JointDynamicsDataAbstract;
  typedef JointDynamicsDataFrictionTpl<Scalar> JointDynamicsDataFriction;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;
  typedef Eigen::Matrix<Scalar, 3, 1> Vector3s;
  typedef Eigen::Matrix<Scalar, 6, 1> Vector6s;

  /**
   * @brief Initialize active or passive friction dynamics
   *
   * Smoothing coefficients participate in \f$p\f$ for non-fixed modes.
   * Passive models have no command input and produce only friction torque.
   *
   * @param[in] id Pinocchio joint index
   * @param[in] nq Joint configuration dimension
   * @param[in] mu Unconstrained friction parameterization
   * @param[in] friction_type Friction terms and parameterization mode
   * @param[in] passive Whether the model has no active command
   */
  JointDynamicsModelFrictionTpl(
      const pinocchio::JointIndex id, const std::size_t nq,
      const Eigen::Ref<const VectorXs>& mu,
      const JointFrictionType friction_type = JointFrictionType::Full,
      const bool passive = false);

  /**
   * @brief Initialize active friction dynamics with fixed smoothing
   *
   * @param[in] id Pinocchio joint index
   * @param[in] nq Joint configuration dimension
   * @param[in] mu Unconstrained optimizable parameterization
   * @param[in] friction_type Fixed-smoothing friction mode
   * @param[in] fixed_smoothing Fixed smoothing parameterization
   */
  JointDynamicsModelFrictionTpl(
      const pinocchio::JointIndex id, const std::size_t nq,
      const Eigen::Ref<const VectorXs>& mu,
      const JointFrictionType friction_type,
      const Eigen::Ref<const VectorXs>& fixed_smoothing);

  /**
   * @brief Initialize active or passive friction with fixed smoothing
   *
   * Fixed-smoothing entries are stored separately and excluded from \f$p\f$.
   *
   * @param[in] id Pinocchio joint index
   * @param[in] nq Joint configuration dimension
   * @param[in] mu Unconstrained optimizable parameterization
   * @param[in] friction_type Fixed-smoothing friction mode
   * @param[in] passive Whether the model has no active command
   * @param[in] fixed_smoothing Fixed smoothing parameterization
   */
  JointDynamicsModelFrictionTpl(
      const pinocchio::JointIndex id, const std::size_t nq,
      const Eigen::Ref<const VectorXs>& mu,
      const JointFrictionType friction_type, const bool passive,
      const Eigen::Ref<const VectorXs>& fixed_smoothing);
  ~JointDynamicsModelFrictionTpl() override = default;

  /**
   * @brief Compute \f$\tau=u-\tau_f(v)\f$ and cache friction terms
   *
   * For passive models the command contribution is zero.
   */
  virtual void calc(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                    const Eigen::Ref<const VectorXs>& q,
                    const Eigen::Ref<const VectorXs>& v,
                    const Eigen::Ref<const VectorXs>& u) override;

  /**
   * @brief Compute friction derivatives from terms cached by calc()
   *
   * calc() must be called first with the same data and inputs.
   */
  virtual void calcDiff(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& q,
                        const Eigen::Ref<const VectorXs>& v,
                        const Eigen::Ref<const VectorXs>& u) override;

  /**
   * @brief Compute the command required to balance friction and desired torque
   *
   * Passive models return an empty command.
   */
  virtual void commands(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& q,
                        const Eigen::Ref<const VectorXs>& v,
                        const Eigen::Ref<const VectorXs>& tau) override;

  /**
   * @brief Compute the positive-friction regressor
   *
   * By the established friction convention this is
   * \f$\partial\tau_f/\partial p=-\partial\tau/\partial p\f$.
   *
   * @param[out] joint_dtau_dp Positive-friction parameter regressor
   * @param[in] q Joint configuration
   * @param[in] v Joint velocity
   * @param[in] u Joint command, empty for passive models
   */
  void computeJointTorqueRegressor(
      Eigen::Ref<MatrixXs> joint_dtau_dp, const Eigen::Ref<const VectorXs>& q,
      const Eigen::Ref<const VectorXs>& v,
      const Eigen::Ref<const VectorXs>& u) const override;

  /**
   * @brief Set physical friction coefficients from their parameterization
   * @param[in] p Unconstrained parameter vector of dimension get_np()
   */
  void set_parameters(const Eigen::Ref<const VectorXs>& p) override;

  /** @brief Return the physical optimizable friction coefficients */
  VectorXs get_parameters() const override;
  void get_parameters(Eigen::Ref<VectorXs> parameters) const override;

  /** @brief Return the unconstrained optimizable parameterization */
  VectorXs get_parametrization() const override;

  /**
   * @brief Map unconstrained parameters to physical coefficients
   * @param[in] mu Unconstrained friction parameterization
   */
  VectorXs from_parametrization(const Eigen::Ref<const VectorXs>& mu) const;

  /**
   * @brief Map physical coefficients to unconstrained parameters
   * @param[in] gamma Physical optimizable friction coefficients
   */
  VectorXs to_parametrization(const Eigen::Ref<const VectorXs>& gamma) const;

  /**
   * @brief Compute the physical-parameter Jacobian
   * @param[out] dgamma_dp Jacobian of physical coefficients with respect to
   * the unconstrained parameterization
   */
  void updateParametrizationDerivative(
      Eigen::Ref<MatrixXs> dgamma_dp) const override;

  /** @brief Create specialized data with active command maps when applicable */
  virtual std::shared_ptr<JointDynamicsDataAbstract> createData() override;

  /** @brief Return the selected friction mode */
  JointFrictionType get_friction_type() const;

  /** @brief Return the number of optimizable friction parameters */
  std::size_t get_np() const override;

  /** @brief Return fixed smoothing in its stored parameterization */
  VectorXs get_fixed_smoothing_parametrization() const;

  /** @brief Return whether the model is passive and has no command input */
  bool get_passive() const;

  /** @brief Cast the complete friction model to a different scalar type */
  template <typename NewScalar>
  JointDynamicsModelFrictionTpl<NewScalar> cast() const;

  /** @brief Print the friction joint-dynamics model */
  virtual void print(std::ostream& os) const override;

 protected:
  using Base::id_;
  using Base::nq_;
  using Base::nu_;
  using Base::nv_;

 private:
  void configureDimensions();

  void initialize(const Eigen::Ref<const VectorXs>& mu,
                  const Eigen::Ref<const VectorXs>& fixed_smoothing);

  std::shared_ptr<JointDynamicsDataFriction> castData(
      const std::shared_ptr<JointDynamicsDataAbstract>& data) const;

  void updateFrictionTerms(
      const std::shared_ptr<JointDynamicsDataFriction>& data,
      const Scalar velocity) const;

  JointFrictionType friction_type_;
  std::size_t np_;
  std::size_t ns_;
  Vector6s gamma_;
  Vector3s fixed_smoothing_;
};

}  // namespace crocoddyl

#include "crocoddyl/multibody/actuations/joint-friction.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_STRUCT(
    crocoddyl::JointDynamicsDataFrictionTpl)
CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(
    crocoddyl::JointDynamicsModelFrictionTpl)

#endif  // CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_FRICTION_HPP_
