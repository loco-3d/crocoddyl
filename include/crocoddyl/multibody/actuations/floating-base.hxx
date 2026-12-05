///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActuationModelFloatingBaseTpl<Scalar>::ActuationModelFloatingBaseTpl(
    std::shared_ptr<StateMultibody> state)
    : Base(state,
           state->get_nv() -
               state->get_pinocchio()
                   ->joints[(
                       state->get_pinocchio()->existJointName("root_joint")
                           ? state->get_pinocchio()->getJointId("root_joint")
                           : 0)]
                   .nv()) {
  Base::u_lb_ = Scalar(-1.) * state->get_pinocchio()->effortLimit.tail(nu_);
  Base::u_ub_ = state->get_pinocchio()->effortLimit.tail(nu_);
}

template <typename Scalar>
void ActuationModelFloatingBaseTpl<Scalar>::calc(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>& /*x*/,
    const Eigen::Ref<const VectorXs>& u) {
  if (static_cast<std::size_t>(u.size()) != nu_) {
    throw_pretty(
        "Invalid argument: " << "u has wrong dimension (it should be " +
                                    std::to_string(nu_) + ")");
  }
  data->tau.tail(nu_) = u;
}

template <typename Scalar>
void ActuationModelFloatingBaseTpl<Scalar>::calcDiff(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>& /*x*/,
    const Eigen::Ref<const VectorXs>& /*u*/) {
  static_cast<void>(data);
  // The derivatives has constant values which were set in createData.
  assert_pretty(data->dtau_dx.isZero(), "dtau_dx has wrong value");
  assert_pretty(MatrixXs(data->dtau_du).isApprox(dtau_du_),
                "dtau_du has wrong value");
}

template <typename Scalar>
void ActuationModelFloatingBaseTpl<Scalar>::commands(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>& tau) {
  if (static_cast<std::size_t>(tau.size()) != state_->get_nv()) {
    throw_pretty(
        "Invalid argument: " << "tau has wrong dimension (it should be " +
                                    std::to_string(state_->get_nv()) + ")");
  }
  data->u = tau.tail(nu_);
}

template <typename Scalar>
void ActuationModelFloatingBaseTpl<Scalar>::torqueTransform(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  // The torque transform has constant values which were set in createData.
  assert_pretty(MatrixXs(data->Mtau).isApprox(Mtau_), "Mtau has wrong value");
}

template <typename Scalar>
std::shared_ptr<typename ActuationModelFloatingBaseTpl<Scalar>::Data>
ActuationModelFloatingBaseTpl<Scalar>::createData() {
  typedef StateMultibodyTpl<Scalar> StateMultibody;
  std::shared_ptr<StateMultibody> state =
      std::static_pointer_cast<StateMultibody>(state_);
  std::shared_ptr<Data> data =
      std::allocate_shared<Data>(Eigen::aligned_allocator<Data>(), this);
  const std::size_t root_joint_id =
      state->get_pinocchio()->existJointName("root_joint")
          ? state->get_pinocchio()->getJointId("root_joint")
          : 0;
  const std::size_t nfb = state->get_pinocchio()->joints[root_joint_id].nv();
  data->dtau_du.diagonal(-nfb).setOnes();
  data->Mtau.diagonal(nfb).setOnes();
  for (std::size_t i = 0; i < nfb; ++i) {
    data->tau_set[i] = false;
  }
#ifndef NDEBUG
  dtau_du_ = data->dtau_du;
  Mtau_ = data->Mtau;
#endif
  return data;
}

template <typename Scalar>
template <typename NewScalar>
ActuationModelFloatingBaseTpl<NewScalar>
ActuationModelFloatingBaseTpl<Scalar>::cast() const {
  typedef ActuationModelFloatingBaseTpl<NewScalar> ReturnType;
  typedef StateMultibodyTpl<NewScalar> StateType;
  ReturnType ret(
      std::static_pointer_cast<StateType>(state_->template cast<NewScalar>()));
  return ret;
}

template <typename Scalar>
void ActuationModelFloatingBaseTpl<Scalar>::print(std::ostream& os) const {
  os << "ActuationModelFloatingBase {nu=" << nu_ << ", nv=" << state_->get_nv()
     << "}";
}

}  // namespace crocoddyl
