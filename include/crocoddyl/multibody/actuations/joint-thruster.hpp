///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_THRUSTER_HPP_
#define CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_THRUSTER_HPP_

#include "crocoddyl/multibody/actuations/floating-base-thrusters.hpp"
#include "crocoddyl/multibody/actuations/joint-dynamics-base.hpp"

namespace crocoddyl {

/**
 * @brief Free-flyer joint dynamics driven by a set of thrusters
 *
 * The spatial wrench is \f$\tau_j=W_{\mathrm{thrust}}u\f$ and commands are
 * recovered with its pseudoinverse. The parameter vector contains one torque
 * coefficient per thruster. Thruster pose, direction and bounds remain part
 * of the shared thruster model.
 */
template <typename _Scalar>
class JointDynamicsModelThrusterTpl
    : public JointDynamicsModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(JointDynamicsModelBase, JointDynamicsModelThrusterTpl)

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef JointDynamicsModelAbstractTpl<Scalar> Base;
  typedef JointDynamicsDataAbstractTpl<Scalar> JointDynamicsDataAbstract;
  typedef ThrusterTpl<Scalar> Thruster;
  typedef typename MathBase::Vector3s Vector3s;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  /**
   * @brief Initialize free-flyer dynamics from a set of thrusters
   *
   * The model stores its own thruster descriptors and rebuilds the wrench and
   * pseudoinverse command maps whenever their torque coefficients change.
   *
   * @param[in] thrusters Thruster descriptors in command order
   */
  explicit JointDynamicsModelThrusterTpl(
      const std::vector<Thruster>& thrusters);
  ~JointDynamicsModelThrusterTpl() override = default;

  /**
   * @brief Compute the spatial wrench and prepare the torque/command mappings
   */
  virtual void calc(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                    const Eigen::Ref<const VectorXs>& q,
                    const Eigen::Ref<const VectorXs>& v,
                    const Eigen::Ref<const VectorXs>& u) override;

  /**
   * @brief Compute the constant derivatives using mappings prepared by calc()
   */
  virtual void calcDiff(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& q,
                        const Eigen::Ref<const VectorXs>& v,
                        const Eigen::Ref<const VectorXs>& u) override;

  /** @brief Compute minimum-norm thruster commands for a spatial wrench */
  virtual void commands(const std::shared_ptr<JointDynamicsDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& q,
                        const Eigen::Ref<const VectorXs>& v,
                        const Eigen::Ref<const VectorXs>& tau) override;

  /**
   * @brief Compute \f$\partial\tau/\partial p\f$ for thruster torque
   * coefficients
   * @param[out] joint_dtau_dp Spatial-wrench parameter regressor
   * @param[in] q Free-flyer configuration
   * @param[in] v Free-flyer velocity
   * @param[in] u Thruster commands
   */
  void computeJointTorqueRegressor(
      Eigen::Ref<MatrixXs> joint_dtau_dp, const Eigen::Ref<const VectorXs>& q,
      const Eigen::Ref<const VectorXs>& v,
      const Eigen::Ref<const VectorXs>& u) const override;

  /** @brief Create data initialized with the current wrench mappings */
  virtual std::shared_ptr<JointDynamicsDataAbstract> createData() override;

  /** @brief Return the copied thruster descriptors in command order */
  const std::vector<Thruster>& get_thrusters() const;

  /** @brief Return the number of thrusters */
  std::size_t get_nthrusters() const;

  /** @brief Return the number of torque-coefficient parameters */
  std::size_t get_np() const override;

  /** @brief Return the spatial-wrench mapping */
  const MatrixXs& get_Wthrust() const;

  /**
   * @brief Replace the thruster descriptors without changing their count
   * @param[in] thrusters Thruster descriptors in command order
   */
  void set_thrusters(const std::vector<Thruster>& thrusters);

  /**
   * @brief Set the thruster torque coefficients
   * @param[in] p One torque coefficient per thruster
   */
  void set_parameters(const Eigen::Ref<const VectorXs>& p) override;

  /** @brief Return the thruster torque coefficients */
  VectorXs get_parameters() const override;
  void get_parameters(Eigen::Ref<VectorXs> parameters) const override;

  /** @brief Return the unconstrained torque-coefficient parameterization */
  VectorXs get_parametrization() const override;

  /**
   * @brief Set the physical-parameter Jacobian to identity
   * @param[out] dgamma_dp Torque-coefficient parameter Jacobian
   */
  void updateParametrizationDerivative(
      Eigen::Ref<MatrixXs> dgamma_dp) const override;

  /** @brief Cast the model and its copied thruster descriptors */
  template <typename NewScalar>
  JointDynamicsModelThrusterTpl<NewScalar> cast() const;

  /** @brief Print the thruster joint-dynamics model */
  virtual void print(std::ostream& os) const override;

 protected:
  using Base::id_;
  using Base::nq_;
  using Base::nu_;
  using Base::nv_;

 private:
  void updateMapping();

  std::vector<Thruster> thrusters_;
  std::size_t n_thrusters_;
  MatrixXs W_thrust_;
  MatrixXs Mtau_;
};

}  // namespace crocoddyl

#include "crocoddyl/multibody/actuations/joint-thruster.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(
    crocoddyl::JointDynamicsModelThrusterTpl)

#endif  // CROCODDYL_MULTIBODY_ACTUATIONS_JOINT_THRUSTER_HPP_
