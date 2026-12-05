///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, University of Edinburgh, IRI: CSIC-UPC,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_CORE_SQUASHING_BASE_HPP_
#define CROCODDYL_CORE_SQUASHING_BASE_HPP_

#include "crocoddyl/core/fwd.hpp"

namespace crocoddyl {

class SquashingModelBase {
 public:
  virtual ~SquashingModelBase() = default;

  CROCODDYL_BASE_CAST(SquashingModelBase, SquashingModelAbstractTpl)
};

template <typename _Scalar>
class SquashingModelAbstractTpl : public SquashingModelBase {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef SquashingDataAbstractTpl<Scalar> SquashingDataAbstract;
  typedef typename MathBase::VectorXs VectorXs;

  SquashingModelAbstractTpl(const std::size_t ns);
  virtual ~SquashingModelAbstractTpl() = default;

  virtual void calc(const std::shared_ptr<SquashingDataAbstract>& data,
                    const Eigen::Ref<const VectorXs>& s) = 0;
  virtual void calcDiff(const std::shared_ptr<SquashingDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& s) = 0;
  virtual std::shared_ptr<SquashingDataAbstract> createData();

  /**
   * @brief Print information on the actuation model
   */
  template <class Scalar>
  friend std::ostream& operator<<(
      std::ostream& os, const SquashingModelAbstractTpl<Scalar>& model);

  /**
   * @brief Print relevant information of the squashing model
   *
   * @param[out] os  Output stream object
   */
  virtual void print(std::ostream& os) const;

  std::size_t get_ns() const;
  const VectorXs& get_s_lb() const;
  const VectorXs& get_s_ub() const;

  void set_s_lb(const VectorXs& s_lb);
  void set_s_ub(const VectorXs& s_ub);

 protected:
  std::size_t ns_;
  VectorXs u_ub_;  // Squashing function upper bound
  VectorXs u_lb_;  // Squashing function lower bound
  VectorXs
      s_ub_;  // Bound for the s variable (to apply using the Quadratic barrier)
  VectorXs
      s_lb_;  // Bound for the s variable (to apply using the Quadratic barrier)
  SquashingModelAbstractTpl();
};

template <typename _Scalar>
struct SquashingDataAbstractTpl {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef typename MathBase::VectorXs VectorXs;
  typedef typename MathBase::MatrixXs MatrixXs;

  template <template <typename Scalar> class Model>
  explicit SquashingDataAbstractTpl(Model<Scalar>* const model);
  SquashingDataAbstractTpl();
  virtual ~SquashingDataAbstractTpl() = default;

  VectorXs u;
  MatrixXs du_ds;
};

}  // namespace crocoddyl

#include "crocoddyl/core/actuation/squashing-base.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(crocoddyl::SquashingModelAbstractTpl)
CROCODDYL_DECLARE_EXTERN_TEMPLATE_STRUCT(crocoddyl::SquashingDataAbstractTpl)

#endif  // CROCODDYL_CORE_SQUASHING_BASE_HPP_
