///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2021-2026, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_MULTIBODY_UTILS_PINOCCHIO_COMPAT_HPP_
#define CROCODDYL_MULTIBODY_UTILS_PINOCCHIO_COMPAT_HPP_

#include "crocoddyl/core/macros.hpp"

#ifdef CROCODDYL_WITH_CODEGEN
#include <pinocchio/codegen/cppadcg.hpp>
#endif
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/config.hpp>
#include <pinocchio/spatial/explog.hpp>

namespace crocoddyl {
namespace internal {

template <typename Scalar, typename Vector3Like>
void hlog3(const Eigen::Matrix<Scalar, 3, 3>& R,
           const Eigen::MatrixBase<Vector3Like>& v,
           Eigen::Matrix<Scalar, 3, 3>& vt_Hlog) {
  pinocchio::Hlog3(R, v, vt_Hlog);
}

// Pinocchio #2938 fixes the mixed scalar literals in Hlog3 on devel. Keep the
// fallback through the 4.1 series pending the first release with the fix.
#if defined(CROCODDYL_WITH_CODEGEN) && !PINOCCHIO_VERSION_AT_LEAST(4, 2, 0)
template <typename Vector3Like>
void hlog3(const Eigen::Matrix<ADFloat32, 3, 3>& R,
           const Eigen::MatrixBase<Vector3Like>& v,
           Eigen::Matrix<ADFloat32, 3, 3>& vt_Hlog) {
  typedef ADFloat32 Scalar;
  typedef Eigen::Matrix<Scalar, 3, 1> Vector3s;

  Scalar theta;
  const Vector3s log = pinocchio::log3(R, theta);
  Scalar stheta;
  Scalar ctheta;
  pinocchio::SINCOS(theta, &stheta, &ctheta);

  const Scalar one(1.);
  const Scalar two(2.);
  const Scalar half(0.5);
  const Scalar denom = half / (one - ctheta);
  const Scalar a = theta * stheta * denom;
  const Scalar da_dt = (stheta - theta) * denom;
  const Scalar b = (one - a) / (theta * theta);
  const Scalar db_dt =
      -(two / theta - (theta + stheta) * denom) / (theta * theta);

  const Vector3s dl_dv_v = a * v + half * log.cross(v) + b * log * log.dot(v);
  const Scalar dt_dv_v = log.dot(dl_dv_v) / theta;

  vt_Hlog.noalias() = db_dt * dt_dv_v * log * log.transpose();
  vt_Hlog.noalias() += b * dl_dv_v * log.transpose();
  vt_Hlog.noalias() += b * log * dl_dv_v.transpose();
  pinocchio::addSkew(half * dl_dv_v, vt_Hlog);
  vt_Hlog.diagonal().array() += da_dt * dt_dv_v;
}
#endif

// Pinocchio's in-place transport for coupled Lie groups creates a temporary
// spanning all columns. Apply each joint's fixed-size Jacobian one column at
// a time so the temporary fits on the stack.
template <typename Operation>
struct FixedSizeTransport : Operation {
  using Operation::dIntegrateTransport;

  template <typename Config, typename Tangent, typename Jacobian>
  void dIntegrateTransport(const Eigen::MatrixBase<Config>& q,
                           const Eigen::MatrixBase<Tangent>& dx,
                           const Eigen::MatrixBase<Jacobian>& matrix,
                           const pinocchio::ArgumentPosition arg) const {
    typedef typename Operation::Scalar Scalar;
    constexpr int nv = Operation::NV;
    Eigen::Matrix<Scalar, nv, nv> transform;
    transform.setZero();
    this->dIntegrate(q, dx, transform, arg);

    auto& J = matrix.const_cast_derived();
    Eigen::Matrix<Scalar, nv, 1> column;
    for (Eigen::Index i = 0; i < J.cols(); ++i) {
      column.noalias() = transform * J.col(i);
      J.col(i) = column;
    }
  }
};

template <typename Operation>
struct TransportOperation {
  typedef Operation type;
};

template <int Dim, typename Scalar, int Options>
struct TransportOperation<
    pinocchio::SpecialEuclideanOperationTpl<Dim, Scalar, Options>> {
  typedef FixedSizeTransport<
      pinocchio::SpecialEuclideanOperationTpl<Dim, Scalar, Options>>
      type;
};

template <typename Scalar, int Options>
struct TransportOperation<
    pinocchio::SpecialOrthogonalOperationTpl<3, Scalar, Options>> {
  typedef FixedSizeTransport<
      pinocchio::SpecialOrthogonalOperationTpl<3, Scalar, Options>>
      type;
};

struct TransportLieGroupMap : pinocchio::LieGroupMap {
  template <typename Joint>
  struct operation
      : TransportOperation<
            typename pinocchio::LieGroupMap::operation<Joint>::type> {};
};

}  // namespace internal
}  // namespace crocoddyl

#endif  // CROCODDYL_MULTIBODY_UTILS_PINOCCHIO_COMPAT_HPP_
