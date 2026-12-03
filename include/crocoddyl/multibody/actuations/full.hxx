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
ActuationModelFullTpl<Scalar>::ActuationModelFullTpl(
    std::shared_ptr<StateAbstract> state)
    : Base(state, state->get_nv()) {
  StateMultibodyTpl<Scalar>* s =
      dynamic_cast<StateMultibodyTpl<Scalar>*>(state.get());
  if (s != NULL) {
    Base::u_lb_ = Scalar(-1.) * s->get_pinocchio()->effortLimit;
    Base::u_ub_ = s->get_pinocchio()->effortLimit;
  }
}

template <typename Scalar>
void ActuationModelFullTpl<Scalar>::calc(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>& /*x*/,
    const Eigen::Ref<const VectorXs>& u) {
  if (static_cast<std::size_t>(u.size()) != nu_) {
    throw_pretty(
        "Invalid argument: " << "u has wrong dimension (it should be " +
                                    std::to_string(nu_) + ")");
  }
  data->tau = u;
}

template <typename Scalar>
void ActuationModelFullTpl<Scalar>::calcDiff(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>& /*x*/,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  // The derivatives has constant values which were set in createData.
  assert_pretty(data->dtau_dx.isZero(), "dtau_dx has wrong value");
  assert_pretty(MatrixXs(data->dtau_du)
                    .isApprox(MatrixXs::Identity(state_->get_nv(), nu_)),
                "dtau_du has wrong value");
}

template <typename Scalar>
void ActuationModelFullTpl<Scalar>::commands(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>& tau) {
  if (static_cast<std::size_t>(tau.size()) != nu_) {
    throw_pretty(
        "Invalid argument: " << "tau has wrong dimension (it should be " +
                                    std::to_string(nu_) + ")");
  }
  data->u = tau;
}

template <typename Scalar>
void ActuationModelFullTpl<Scalar>::torqueTransform(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  // The torque transform has constant values which were set in createData.
  assert_pretty(MatrixXs(data->Mtau).isApprox(MatrixXs::Identity(nu_, nu_)),
                "Mtau has wrong value");
}

template <typename Scalar>
std::shared_ptr<typename ActuationModelFullTpl<Scalar>::Data>
ActuationModelFullTpl<Scalar>::createData() {
  std::shared_ptr<Data> data =
      std::allocate_shared<Data>(Eigen::aligned_allocator<Data>(), this);
  data->dtau_du.diagonal().setOnes();
  data->Mtau.setIdentity();
  return data;
}

template <typename Scalar>
template <typename NewScalar>
ActuationModelFullTpl<NewScalar> ActuationModelFullTpl<Scalar>::cast() const {
  typedef ActuationModelFullTpl<NewScalar> ReturnType;
  ReturnType ret(state_->template cast<NewScalar>());
  return ret;
}

template <typename Scalar>
void ActuationModelFullTpl<Scalar>::print(std::ostream& os) const {
  os << "ActuationModelFull {nu=" << nu_ << ", nv=" << state_->get_nv() << "}";
}

}  // namespace crocoddyl
