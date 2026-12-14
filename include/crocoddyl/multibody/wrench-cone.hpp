///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2020-2026, University of Edinburgh, University of Oxford,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_WRENCH_CONE_HPP_
#define CROCODDYL_MULTIBODY_WRENCH_CONE_HPP_

#include <type_traits>

#include "crocoddyl/core/utils/conversions.hpp"
#include "crocoddyl/core/utils/deprecate.hpp"
#include "crocoddyl/multibody/fwd.hpp"

namespace crocoddyl {

/**
 * @brief This class encapsulates a wrench cone
 *
 * A wrench cone is a 6D polyhedral convex cone that characterizes feasible
 * contact wrench. The wrench cone is derived in the case of rectangular support
 * areas, which is of practical importance since most humanoid robot feet can be
 * adequately approximated by rectangles. For more details read: S. Caron et.
 * al. Stability of surface contacts for humanoid robots: Closed-form formulae
 * of the Contact Wrench Cone for rectangular support areas
 * (https://hal.archives-ouvertes.fr/hal-02108449/document)
 *
 * /sa `FrictionConeTpl`, `CoPSupportTpl`
 */
template <typename _Scalar>
class WrenchConeTpl {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef typename MathBase::Vector2s Vector2s;
  typedef typename MathBase::Vector3s Vector3s;
  typedef typename MathBase::Matrix3s Matrix3s;
  typedef typename MathBase::Matrix6s Matrix6s;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;
  typedef typename MathBase::MatrixX3s MatrixX3s;
  typedef typename MathBase::MatrixX6s MatrixX6s;
  typedef typename MathBase::Quaternions Quaternions;

  template <typename>
  friend class WrenchConeTpl;

  /**
   * @brief Initialize the wrench cone
   *
   * @param[in] R           Rotation matrix that defines the cone orientation
   * w.r.t. the inertial frame
   * @param[in] mu          Friction coefficient
   * @param[in] box         Dimension of the foot surface dim = (length, width)
   * @param[in] nf          Number of facets (default 4)
   * @param[in] inner_appr  Label that describes the type of friction cone
   * approximation (inner/outer)
   * @param[in] min_nforce  Minimum normal force (default 0.)
   * @param[in] max_nforce  Maximum normal force (default inf number))
   */
  WrenchConeTpl(
      const Matrix3s& R, const Scalar mu, const Vector2s& box,
      const std::size_t nf = 4, const bool inner_appr = true,
      const Scalar min_nforce = Scalar(0.),
      const Scalar max_nforce = std::numeric_limits<Scalar>::infinity());
  DEPRECATED("Use constructor that includes inner_appr",
             WrenchConeTpl(const Matrix3s& R, const Scalar mu,
                           const Vector2s& box, std::size_t nf,
                           const Scalar min_nforce,
                           const Scalar max_nforce =
                               std::numeric_limits<Scalar>::infinity());)

  /**
   * @brief Initialize a wrench cone with an offset support rectangle
   *
   * @param[in] R           Rotation of the contact frame in the world frame
   * @param[in] mu          Friction coefficient
   * @param[in] box         Dimensions of the support rectangle (length, width)
   * @param[in] center      Offset of the rectangle center (x, y) in the contact
   * frame
   * @param[in] nf          Number of facets (default 4)
   * @param[in] inner_appr  Use the inner approximation (default true)
   * @param[in] min_nforce  Minimum normal force (default 0)
   * @param[in] max_nforce  Maximum normal force (default infinity)
   */
  WrenchConeTpl(
      const Matrix3s& R, const Scalar mu, const Vector2s& box,
      const Vector2s& center, const std::size_t nf = 4,
      const bool inner_appr = true, const Scalar min_nforce = Scalar(0.),
      const Scalar max_nforce = std::numeric_limits<Scalar>::infinity());

  /**
   * @brief Initialize the wrench cone
   *
   * @param[in] cone  Wrench cone
   */
  WrenchConeTpl(const WrenchConeTpl<Scalar>& cone);

  /**
   * @brief Initialize the wrench cone
   */
  explicit WrenchConeTpl();
  ~WrenchConeTpl();

  /**
   * @brief Update the matrix of wrench cone inequalities in the world frame.
   *
   * The cone satisfies \f$ lb \leq A w \leq ub \f$. The wrench \f$ w \f$
   * is expressed about the contact frame origin, with axes parallel to the
   * world frame. The support rectangle is centered at \c get_center() in the
   * contact frame.
   */
  void update();
  DEPRECATED("Use update().",
             void update(const Matrix3s& R, const Scalar mu,
                         const Vector2s& box,
                         const Scalar min_nforce = Scalar(0.),
                         const Scalar max_nforce =
                             std::numeric_limits<Scalar>::infinity()));

  /**
   * @brief Cast the wrench cone to a different scalar type.
   *
   * It is useful for operations requiring different precision or scalar types.
   *
   * @tparam NewScalar The new scalar type to cast to.
   * @return WrenchConeTpl<NewScalar> A wrench cone with the new scalar type.
   */
  template <typename NewScalar>
  WrenchConeTpl<NewScalar> cast() const;

  /**
   * @brief Return the matrix of wrench cone
   */
  const MatrixX6s& get_A() const;

  /**
   * @brief Return the lower bound of inequalities
   */
  const VectorXs& get_lb() const;

  /**
   * @brief Return the upper bound of inequalities
   */
  const VectorXs& get_ub() const;

  /**
   * @brief Return the number of facets
   */
  std::size_t get_nf() const;

  /**
   * @brief Return the rotation matrix that defines the cone orientation w.r.t.
   * the inertial frame
   */
  const Matrix3s& get_R() const;

  /**
   * @brief Return dimension of the foot surface dim = (length, width)
   */
  const Vector2s& get_box() const;

  /**
   * @brief Return the support rectangle center (x, y) in the contact frame
   */
  const Vector2s& get_center() const;

  /**
   * @brief Return friction coefficient
   */
  const Scalar get_mu() const;

  /**
   * @brief Return the label that describes the type of friction cone
   * approximation (inner/outer)
   */
  bool get_inner_appr() const;

  /**
   * @brief Return the minimum normal force
   */
  const Scalar get_min_nforce() const;

  /**
   * @brief Return the maximum normal force
   */
  const Scalar get_max_nforce() const;

  /**
   * @brief Modify the rotation matrix that defines the cone orientation w.r.t.
   * the inertial frame
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_R(const Matrix3s& R);

  /**
   * @brief Modify dimension of the foot surface dim = (length, width)
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_box(const Vector2s& box);

  /**
   * @brief Set the support rectangle center (x, y) in the contact frame
   *
   * Call \c update() to rebuild the inequality matrix and bounds.
   */
  void set_center(const Vector2s& center);

  /**
   * @brief Modify friction coefficient
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_mu(const Scalar mu);

  /**
   * @brief Modify the label that describes the type of friction cone
   * approximation (inner/outer)
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_inner_appr(const bool inner_appr);

  /**
   * @brief Modify the minium normal force
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_min_nforce(const Scalar min_nforce);

  /**
   * @brief Modify the maximum normal force
   *
   * Note that you need to run `update` for updating the inequality matrix and
   * bounds.
   */
  void set_max_nforce(const Scalar max_nforce);

  WrenchConeTpl<Scalar>& operator=(const WrenchConeTpl<Scalar>& other);

  template <class Scalar>
  friend std::ostream& operator<<(std::ostream& os,
                                  const WrenchConeTpl<Scalar>& X);

 private:
  std::size_t nf_;  //!< Number of facets
  MatrixX6s A_;     //!< Matrix of wrench cone
  VectorXs ub_;     //!< Upper bound of the wrench cone
  VectorXs lb_;     //!< Lower bound of the wrench cone
  Matrix3s R_;      //!< Rotation of the wrench cone w.r.t. the inertial frame
  Vector2s box_;    //!< Dimension of the foot surface (length, width)
  Vector2s center_ = Vector2s::Zero();  //!< Support center in the contact frame
  Scalar mu_;                           //!< Friction coefficient
  bool inner_appr_;    //!< Label that describes the type of friction cone
                       //!< approximation (inner/outer)
  Scalar min_nforce_;  //!< Minimum normal force
  Scalar max_nforce_;  //!< Maximum normal force
};

}  // namespace crocoddyl

#include "crocoddyl/multibody/wrench-cone.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(crocoddyl::WrenchConeTpl)

#endif  // CROCODDYL_MULTIBODY_WRENCH_CONE_HPP_
