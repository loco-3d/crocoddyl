///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
JointDynamicsModelIdentityTpl<Scalar>::JointDynamicsModelIdentityTpl(
    const pinocchio::JointIndex id, const std::size_t nq, const std::size_t nv)
    : Base(id, nq, nv, nv) {}

template <typename Scalar>
void JointDynamicsModelIdentityTpl<Scalar>::calc(
    const std::shared_ptr<JointDynamicsDataAbstract>& data,
    const Eigen::Ref<const VectorXs>& q, const Eigen::Ref<const VectorXs>& v,
    const Eigen::Ref<const VectorXs>& u) {
  if (static_cast<std::size_t>(q.size()) != nq_) {
    throw_pretty(
        "Invalid argument: " << "q has wrong dimension (it should be " +
                                    std::to_string(nq_) + ")");
  }
  if (static_cast<std::size_t>(v.size()) != nv_) {
    throw_pretty(
        "Invalid argument: " << "v has wrong dimension (it should be " +
                                    std::to_string(nv_) + ")");
  }
  if (static_cast<std::size_t>(u.size()) != nu_) {
    throw_pretty(
        "Invalid argument: " << "u has wrong dimension (it should be " +
                                    std::to_string(nu_) + ")");
  }
  data->tau = u;
  data->friction.setZero();
}

template <typename Scalar>
void JointDynamicsModelIdentityTpl<Scalar>::calcDiff(
    const std::shared_ptr<JointDynamicsDataAbstract>& data,
    const Eigen::Ref<const VectorXs>&, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  assert_pretty(data->dtau_dq.isZero(), "dtau_dq has wrong value");
  assert_pretty(data->dtau_dv.isZero(), "dtau_dv has wrong value");
  assert_pretty(MatrixXs(data->dtau_du).isApprox(MatrixXs::Identity(nv_, nu_)),
                "dtau_du has wrong value");
}

template <typename Scalar>
void JointDynamicsModelIdentityTpl<Scalar>::commands(
    const std::shared_ptr<JointDynamicsDataAbstract>& data,
    const Eigen::Ref<const VectorXs>& q, const Eigen::Ref<const VectorXs>& v,
    const Eigen::Ref<const VectorXs>& tau) {
  if (static_cast<std::size_t>(q.size()) != nq_) {
    throw_pretty(
        "Invalid argument: " << "q has wrong dimension (it should be " +
                                    std::to_string(nq_) + ")");
  }
  if (static_cast<std::size_t>(v.size()) != nv_) {
    throw_pretty(
        "Invalid argument: " << "v has wrong dimension (it should be " +
                                    std::to_string(nv_) + ")");
  }
  if (static_cast<std::size_t>(tau.size()) != nv_) {
    throw_pretty(
        "Invalid argument: " << "tau has wrong dimension (it should be " +
                                    std::to_string(nv_) + ")");
  }
  data->u = tau;
  data->friction.setZero();
}

template <typename Scalar>
std::shared_ptr<
    typename JointDynamicsModelIdentityTpl<Scalar>::JointDynamicsDataAbstract>
JointDynamicsModelIdentityTpl<Scalar>::createData() {
  std::shared_ptr<JointDynamicsDataAbstract> data =
      std::allocate_shared<JointDynamicsDataAbstract>(
          Eigen::aligned_allocator<JointDynamicsDataAbstract>(), this);
  data->dtau_du.setIdentity();
  data->Mtau.setIdentity();
  return data;
}

template <typename Scalar>
template <typename NewScalar>
JointDynamicsModelIdentityTpl<NewScalar>
JointDynamicsModelIdentityTpl<Scalar>::cast() const {
  typedef JointDynamicsModelIdentityTpl<NewScalar> ReturnType;
  ReturnType ret(id_, nq_, nv_);
  return ret;
}

template <typename Scalar>
void JointDynamicsModelIdentityTpl<Scalar>::print(std::ostream& os) const {
  os << "JointDynamicsModelIdentity {id=" << id_ << ", nq=" << nq_
     << ", nv=" << nv_ << ", nu=" << nu_ << "}";
}

}  // namespace crocoddyl
