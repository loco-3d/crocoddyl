///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_DYNAMICS_NOISE_PROJECTION_HPP_
#define CROCODDYL_MULTIBODY_DYNAMICS_NOISE_PROJECTION_HPP_

#include <array>

#include "crocoddyl/core/dynamics-base.hpp"
#include "crocoddyl/multibody/implicit-constraints/multiple-implicit-constraints.hpp"
#include "crocoddyl/multibody/states/multibody.hpp"

namespace crocoddyl {
namespace internal {

template <typename Scalar>
struct ContactNoiseProjectionDataTpl : NoiseProjectionDataTpl<Scalar> {
  using MathBase = MathBaseTpl<Scalar>;
  using VectorXs = typename MathBase::VectorXs;
  using MatrixXs = typename MathBase::MatrixXs;
  using ConstraintModel = ImplicitConstraintModelMultipleTpl<Scalar>;
  using ConstraintData = ImplicitConstraintDataMultipleTpl<Scalar>;

  ContactNoiseProjectionDataTpl(const StateMultibodyTpl<Scalar>& state,
                                ConstraintModel& constraints,
                                bool owns_inverse = true);

  Eigen::Block<const MatrixXs> activeJacobian(
      const ConstraintModel& constraints, const ConstraintData& evaluated);

  void calc(const pinocchio::ModelTpl<Scalar>& model,
            const Eigen::Ref<const MatrixXs>& J,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>& w,
            const MatrixXs* shared_inverse = nullptr);

  void calcDiff(const pinocchio::ModelTpl<Scalar>& model,
                const std::shared_ptr<ConstraintModel>& constraints,
                const Eigen::Ref<const VectorXs>& x,
                const Eigen::Ref<const VectorXs>& w,
                const MatrixXs* shared_inverse = nullptr);

 private:
  pinocchio::DataTpl<Scalar> pinocchio;
  std::shared_ptr<ConstraintData> constraint;
  MatrixXs Kinv;
  VectorXs Jw;
  std::array<VectorXs, 2> forces;
  VectorXs x_projected;
  VectorXs v_zero;
  VectorXs dw;
};

}  // namespace internal
}  // namespace crocoddyl

#include "crocoddyl/multibody/dynamics/noise-projection.hxx"

CROCODDYL_DECLARE_EXTERN_TEMPLATE_STRUCT(
    crocoddyl::internal::ContactNoiseProjectionDataTpl)

#endif  // CROCODDYL_MULTIBODY_DYNAMICS_NOISE_PROJECTION_HPP_
