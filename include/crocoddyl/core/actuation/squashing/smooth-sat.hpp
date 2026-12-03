///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, University of Edinburgh, IRI: CSIC-UPC,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_CORE_SQUASHING_SMOOTH_SAT_HPP_
#define CROCODDYL_CORE_SQUASHING_SMOOTH_SAT_HPP_

#include "crocoddyl/core/actuation/squashing-base.hpp"
#include "crocoddyl/core/fwd.hpp"

namespace crocoddyl {

template <typename _Scalar>
class SquashingModelSmoothSatTpl : public SquashingModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(SquashingModelBase, SquashingModelSmoothSatTpl)

  typedef _Scalar Scalar;
  typedef MathBaseTpl<Scalar> MathBase;
  typedef SquashingModelAbstractTpl<Scalar> Base;
  typedef SquashingDataAbstractTpl<Scalar> SquashingDataAbstract;
  typedef typename MathBase::VectorXs VectorXs;

  SquashingModelSmoothSatTpl(const Eigen::Ref<const VectorXs>& u_lb,
                             const Eigen::Ref<const VectorXs>& u_ub,
                             const std::size_t ns);

  virtual ~SquashingModelSmoothSatTpl() = default;

  virtual void calc(const std::shared_ptr<SquashingDataAbstract>& data,
                    const Eigen::Ref<const VectorXs>& s) override;

  virtual void calcDiff(const std::shared_ptr<SquashingDataAbstract>& data,
                        const Eigen::Ref<const VectorXs>& s) override;

  template <typename NewScalar>
  SquashingModelSmoothSatTpl<NewScalar> cast() const;

  const Scalar get_smooth() const;
  void set_smooth(const Scalar smooth);

  const VectorXs& get_d() const;

 private:
  VectorXs a_;
  VectorXs d_;

  Scalar smooth_;

  using Base::ns_;
  using Base::s_lb_;
  using Base::s_ub_;
  using Base::u_lb_;
  using Base::u_ub_;
};

}  // namespace crocoddyl

#include "crocoddyl/core/actuation/squashing/smooth-sat.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_CLASS(crocoddyl::SquashingModelSmoothSatTpl)

#endif  // CROCODDYL_CORE_SQUASHING_SMOOTH_SAT_HPP_
