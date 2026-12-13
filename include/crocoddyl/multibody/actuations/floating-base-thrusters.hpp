///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2014-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_ACTUATIONS_PROPELLERS_HPP_
#define CROCODDYL_MULTIBODY_ACTUATIONS_PROPELLERS_HPP_

#include "crocoddyl/core/actuation-base.hpp"
#include "crocoddyl/core/utils/conversions.hpp"
#include "crocoddyl/core/utils/deprecate.hpp"
#include "crocoddyl/multibody/states/multibody.hpp"

namespace crocoddyl {

enum ThrusterType { CW = 0, CCW };

template <typename _Scalar>
struct ThrusterTpl {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef pinocchio::SE3Tpl<Scalar> SE3;
  typedef ThrusterTpl<Scalar> Thruster;

  /**
   * @brief Initialize the thruster in a give pose from the root joint.
   *
   * @param pose[in]     Pose from root joint
   * @param ctorque[in]  Coefficient of generated torque per thrust
   * @param type[in]     Type of thruster (clockwise or counterclockwise,
   * default clockwise)
   * @param[in] min_thrust[in]  Minimum thrust (default 0.)
   * @param[in] max_thrust[in]  Maximum thrust (default inf number))
   */
  ThrusterTpl(const SE3& pose, const Scalar ctorque,
              const ThrusterType type = CW,
              const Scalar min_thrust = Scalar(0.),
              const Scalar max_thrust = std::numeric_limits<Scalar>::infinity())
      : pose(pose),
        ctorque(ctorque),
        type(type),
        min_thrust(min_thrust),
        max_thrust(max_thrust) {}

  /**
   * @brief Initialize the thruster in a pose in the origin of the root joint.
   *
   * @param pose[in]     Pose from root joint
   * @param ctorque[in]  Coefficient of generated torque per thrust
   * @param type[in]     Type of thruster (clockwise or counterclockwise,
   * default clockwise)
   * @param[in] min_thrust[in]  Minimum thrust (default 0.)
   * @param[in] max_thrust[in]  Maximum thrust (default inf number))
   */
  ThrusterTpl(const Scalar ctorque, const ThrusterType type = CW,
              const Scalar min_thrust = Scalar(0.),
              const Scalar max_thrust = std::numeric_limits<Scalar>::infinity())
      : pose(SE3::Identity()),
        ctorque(ctorque),
        type(type),
        min_thrust(min_thrust),
        max_thrust(max_thrust) {}
  ThrusterTpl(const ThrusterTpl<Scalar>& clone)
      : pose(clone.pose),
        ctorque(clone.ctorque),
        type(clone.type),
        min_thrust(clone.min_thrust),
        max_thrust(clone.max_thrust) {}

  template <typename NewScalar>
  ThrusterTpl<NewScalar> cast() const {
    typedef ThrusterTpl<NewScalar> ReturnType;
    ReturnType ret(
        pose.template cast<NewScalar>(), scalar_cast<NewScalar>(ctorque), type,
        scalar_cast<NewScalar>(min_thrust), scalar_cast<NewScalar>(max_thrust));
    return ret;
  }

  ThrusterTpl& operator=(const ThrusterTpl<Scalar>& other) {
    if (this != &other) {
      pose = other.pose;
      ctorque = other.ctorque;
      type = other.type;
      min_thrust = other.min_thrust;
      max_thrust = other.max_thrust;
    }
    return *this;
  }

  template <typename OtherScalar>
  bool operator==(const ThrusterTpl<OtherScalar>& other) const {
    return (pose == other.pose && ctorque == other.ctorque &&
            type == other.type && min_thrust == other.min_thrust &&
            max_thrust == other.max_thrust);
  }

  friend std::ostream& operator<<(std::ostream& os,
                                  const ThrusterTpl<Scalar>& X) {
    typedef typename ScalarSelector<Scalar>::type PrintableScalar;
    os << "      pose:" << std::endl
       << "  R =\n"
       << X.pose.rotation().template cast<PrintableScalar>() << std::endl
       << "  p = "
       << X.pose.translation().template cast<PrintableScalar>().transpose()
       << std::endl
       << "   ctorque: " << scalar_cast<PrintableScalar>(X.ctorque) << std::endl
       << "      type: " << X.type << std::endl
       << "min_thrust: " << scalar_cast<PrintableScalar>(X.min_thrust)
       << std::endl
       << "max_thrust: " << scalar_cast<PrintableScalar>(X.max_thrust)
       << std::endl;
    return os;
  }

  SE3 pose;           //!< Thruster pose
  Scalar ctorque;     //!< Coefficient of generated torque per thrust
  ThrusterType type;  //!< Type of thruster (CW and CCW for clockwise and
                      //!< counterclockwise, respectively)
  Scalar min_thrust;  //!< Minimum thrust
  Scalar max_thrust;  //!< Minimum thrust
};

/**
 * @brief Actuation models for floating base systems actuated with thrusters
 *
 * This actuation model models floating base robots equipped with thrusters,
 * e.g., multicopters or marine robots equipped with manipulators. It control
 * inputs are the thrusters' thrust (i.e., forces) and joint torques.
 *
 * Both actuation and Jacobians are computed analytically by `calc` and
 * `calcDiff`, respectively.
 *
 * We assume the robot velocity to zero for easily related square thruster
 * velocities with thrust and torque generated. This approach is similarly
 * implemented in M. Geisert and N. Mansard, "Trajectory generation for
 * quadrotor based systems using numerical optimal control", (ICRA). See Section
 * III.C.
 *
 * \sa `ActuationModelAbstractTpl`, `calc()`, `calcDiff()`, `createData()`
 */
template <typename _Scalar>
class ActuationModelFloatingBaseThrustersTpl
    : public ActuationModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(ActuationModelBase,
                         ActuationModelFloatingBaseThrustersTpl)

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef ActuationModelAbstractTpl<Scalar> Base;
  typedef ActuationDataAbstractTpl<Scalar> Data;
  typedef StateMultibodyTpl<Scalar> StateMultibody;
  typedef ThrusterTpl<Scalar> Thruster;
  typedef typename MathBase::Vector3s Vector3s;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  /**
   * @brief Initialize the floating base actuation model equipped with
   * thrusters
   *
   * @param[in] state      State of the dynamical system
   * @param[in] thrusters  Vector of thrusters
   */
  DEPRECATED(
      "Use ActuationModelMultibody with JointDynamicsModelThruster for the "
      "multibody actuation backend.",
      ActuationModelFloatingBaseThrustersTpl(
          std::shared_ptr<StateMultibody> state,
          const std::vector<Thruster>& thrusters));
  virtual ~ActuationModelFloatingBaseThrustersTpl() = default;

  /**
   * @brief Compute the actuation signal and actuation set from its thrust
   * and joint torque inputs \f$\mathbf{u}\in\mathbb{R}^{nu}\f$
   *
   * @param[in] data  Floating base thrusters actuation data
   * @param[in] x     State point \f$\mathbf{x}\in\mathbb{R}^{ndx}\f$
   * @param[in] u     Joint-torque input \f$\mathbf{u}\in\mathbb{R}^{nu}\f$
   */
  virtual void calc(const std::shared_ptr<Data>& data,
                    const Eigen::Ref<const VectorXs>&,
                    const Eigen::Ref<const VectorXs>& u) override;

  /**
   * @brief Compute the Jacobians of the floating base thruster actuation
   * function
   *
   * @param[in] data  Floating base thrusters actuation data
   * @param[in] x     State point \f$\mathbf{x}\in\mathbb{R}^{ndx}\f$
   * @param[in] u     Joint-torque input \f$\mathbf{u}\in\mathbb{R}^{nu}\f$
   */
  virtual void calcDiff(const std::shared_ptr<Data>& data,
                        const Eigen::Ref<const VectorXs>&,
                        const Eigen::Ref<const VectorXs>&) override;

  virtual void commands(const std::shared_ptr<Data>& data,
                        const Eigen::Ref<const VectorXs>&,
                        const Eigen::Ref<const VectorXs>& tau) override;

  virtual void torqueTransform(const std::shared_ptr<Data>& data,
                               const Eigen::Ref<const VectorXs>&,
                               const Eigen::Ref<const VectorXs>&) override;

  /**
   * @brief Create the floating base thruster actuation data
   *
   * @return the actuation data
   */
  virtual std::shared_ptr<Data> createData() override;

  template <typename NewScalar>
  ActuationModelFloatingBaseThrustersTpl<NewScalar> cast() const;

  /**
   * @brief Return the vector of thrusters
   */
  const std::vector<Thruster>& get_thrusters() const;

  /**
   * @brief Return the number of thrusters
   */
  std::size_t get_nthrusters() const;

  /**
   * @brief Modify the vector of thrusters
   *
   * Since we don't want to allocate data, we request to pass the same
   * number of thrusters.
   *
   * @param[in] thrusters  Vector of thrusters
   */
  void set_thrusters(const std::vector<Thruster>& thrusters);

  const MatrixXs& get_Wthrust() const;

  const MatrixXs& get_S() const;

  void print(std::ostream& os) const override;

 protected:
  std::vector<Thruster> thrusters_;  //!< Vector of thrusters
  std::size_t n_thrusters_;          //!< Number of thrusters
  MatrixXs W_thrust_;  //!< Matrix from thrusters thrusts to body wrench
  MatrixXs Mtau_;  //!< Constaint torque transform from generalized torques to
                   //!< joint torque inputs
  MatrixXs S_;     //!< Selection matrix for under-actuation part

  bool update_data_;
  using Base::nu_;
  using Base::state_;

 private:
  void updateData(const std::shared_ptr<Data>& data);

  // Use for floating-point types
  template <typename ConditionScalar>
  typename std::enable_if<std::is_floating_point<ConditionScalar>::value,
                          bool>::type
  if_static(const ConditionScalar& condition);

#ifdef CROCODDYL_WITH_CODEGEN
  // Use for CppAD types
  template <typename ConditionScalar>
  typename std::enable_if<!std::is_floating_point<ConditionScalar>::value,
                          bool>::type
  if_static(const ConditionScalar& condition);
#endif
};

}  // namespace crocoddyl

#include "crocoddyl/multibody/actuations/floating-base-thrusters.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_STRUCT(crocoddyl::ThrusterTpl)
CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(
    crocoddyl::ActuationModelFloatingBaseThrustersTpl)

#endif  // CROCODDYL_MULTIBODY_ACTUATIONS_PROPELLERS_HPP_
