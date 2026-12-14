///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#include <pinocchio/algorithm/compute-all-terms.hpp>
#include <pinocchio/algorithm/contact-dynamics.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>

#include "crocoddyl/multibody/dynamics/dissipative.hpp"

namespace crocoddyl {
namespace internal {

template <typename Scalar>
ContactNoiseProjectionDataTpl<Scalar>::ContactNoiseProjectionDataTpl(
    const StateMultibodyTpl<Scalar>& state, ConstraintModel& constraints,
    bool owns_inverse)
    : NoiseProjectionDataTpl<Scalar>(state.get_ndx()),
      pinocchio(*state.get_pinocchio()),
      constraint(constraints.createData(&pinocchio)),
      Kinv(owns_inverse ? state.get_nv() + constraints.get_nc_total() : 0,
           owns_inverse ? state.get_nv() + constraints.get_nc_total() : 0),
      Jw(constraints.get_nc_total()),
      forces{VectorXs(constraints.get_nc_total()),
             VectorXs(constraints.get_nc_total())},
      x_projected(state.get_nx()),
      v_zero(VectorXs::Zero(state.get_nv())),
      dw(state.get_nv()) {}

template <typename Scalar>
Eigen::Block<const typename ContactNoiseProjectionDataTpl<Scalar>::MatrixXs>
ContactNoiseProjectionDataTpl<Scalar>::activeJacobian(
    const ConstraintModel& constraints, const ConstraintData& evaluated) {
  const std::size_t nc = constraints.get_nc();
  if (nc == 0 || !constraints.getComputeAllConstraints() ||
      nc == constraints.get_nc_total()) {
    return evaluated.Jc.topRows(nc);
  }

  // Full-layout data can have inactive rows between active constraints.
  Eigen::Index row = 0;
  for (const auto& name : constraints.get_active_set()) {
    const auto& jacobian = evaluated.constraints.at(name)->Jc;
    constraint->Jc.middleRows(row, jacobian.rows()) = jacobian;
    row += jacobian.rows();
  }
  const MatrixXs& Jc = constraint->Jc;
  return Jc.topRows(nc);
}

template <typename Scalar>
void ContactNoiseProjectionDataTpl<Scalar>::calc(
    const pinocchio::ModelTpl<Scalar>& model,
    const Eigen::Ref<const MatrixXs>& J, const Eigen::Ref<const VectorXs>& x,
    const Eigen::Ref<const VectorXs>& w, const MatrixXs* shared_inverse) {
  const Eigen::Index nv = model.nv;
  const Eigen::Index nc = J.rows();
  this->N.setIdentity();
  if (nc == 0) {
    this->wc = w;
    return;
  }

  if (shared_inverse == nullptr) {
    const Eigen::Index size = nv + nc;
    pinocchio::computeKKTContactDynamicMatrixInverse(
        model, pinocchio, x.head(model.nq), J, Kinv.topLeftCorner(size, size),
        Scalar(0.));
  }
  const MatrixXs& inverse = shared_inverse != nullptr ? *shared_inverse : Kinv;

  // The upper blocks of K^-1 K = I give Nc = I - Kinv_vc * J.
  auto Nc = this->N.topLeftCorner(nv, nv);
  Nc.noalias() -= inverse.block(0, nv, nv, nc) * J;
  this->N.bottomRightCorner(nv, nv) = Nc;
  this->wc.noalias() = this->N * w;

  // Kinv_cc = -(J M^-1 J^T)^-1, so the projection force is Kinv_cc * J * w.
  for (std::size_t i = 0; i < forces.size(); ++i) {
    Jw.head(nc).noalias() = J * w.segment(i * nv, nv);
    forces[i].head(nc).noalias() = inverse.block(nv, nv, nc, nc) * Jw.head(nc);
  }
}

template <typename Scalar>
void ContactNoiseProjectionDataTpl<Scalar>::calcDiff(
    const pinocchio::ModelTpl<Scalar>& model,
    const std::shared_ptr<ConstraintModel>& constraints,
    const Eigen::Ref<const VectorXs>& x, const Eigen::Ref<const VectorXs>& w,
    const MatrixXs* shared_inverse) {
  const Eigen::Index nv = model.nv;
  const Eigen::Index nc = constraints->get_nc();
  this->dwc_dx.setZero();
  if (nc == 0) {
    return;
  }

  const MatrixXs& inverse = shared_inverse != nullptr ? *shared_inverse : Kinv;
  ActiveConstraintModeGuardTpl<ConstraintModel> active_constraints(constraints);
  const auto q = x.head(model.nq);
  x_projected.head(model.nq) = q;
  for (std::size_t i = 0; i < forces.size(); ++i) {
    const auto w_block = w.segment(i * nv, nv);
    if (w_block.isZero()) {
      continue;
    }
    const auto wc_block = this->wc.segment(i * nv, nv);
    x_projected.tail(nv) = wc_block;
    dw = wc_block - w_block;
    pinocchio::computeAllTerms(model, pinocchio, q, wc_block);
    constraints->calc(constraint, x_projected);
    constraints->updateForce(constraint, forces[i].head(nc));
    pinocchio::computeRNEADerivatives(model, pinocchio, q, v_zero, dw,
                                      constraint->fext);
    auto block = this->dwc_dx.block(i * nv, 0, nv, nv);
    pinocchio::computeGeneralizedGravityDerivatives(model, pinocchio, q, block);
    pinocchio::computeForwardKinematicsDerivatives(model, pinocchio, q,
                                                   wc_block, v_zero);
    constraints->calcDiff(constraint, x_projected);
    constraints->updateRneaDiff(constraint, pinocchio);
    pinocchio.dtau_dq -= block;
    block.noalias() = -inverse.topLeftCorner(nv, nv) * pinocchio.dtau_dq;
    block.noalias() -=
        inverse.block(0, nv, nv, nc) * constraint->dv0_dq.topRows(nc);
  }
}

}  // namespace internal
}  // namespace crocoddyl
