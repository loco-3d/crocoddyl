///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2014-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActuationModelFloatingBaseThrustersTpl<Scalar>::
    ActuationModelFloatingBaseThrustersTpl(
        std::shared_ptr<StateMultibody> state,
        const std::vector<Thruster>& thrusters)
    : Base(state,
           state->get_nv() -
               state->get_pinocchio()
                   ->joints[(
                       state->get_pinocchio()->existJointName("root_joint")
                           ? state->get_pinocchio()->getJointId("root_joint")
                           : 0)]
                   .nv() +
               thrusters.size()),
      thrusters_(thrusters),
      n_thrusters_(thrusters.size()),
      W_thrust_(state_->get_nv(), nu_),
      update_data_(true) {
  if (!state->get_pinocchio()->existJointName("root_joint")) {
    throw_pretty(
        "Invalid argument: "
        << "the first joint has to be a root one (e.g., free-flyer joint)");
  }
  // Update the joint actuation part
  const std::size_t nv_f =
      state->get_pinocchio()
          ->joints[(state->get_pinocchio()->existJointName("root_joint")
                        ? state->get_pinocchio()->getJointId("root_joint")
                        : 0)]
          .nv();
  W_thrust_.setZero();
  if (nu_ > n_thrusters_) {
    W_thrust_.bottomRightCorner(nu_ - n_thrusters_, nu_ - n_thrusters_)
        .diagonal()
        .setOnes();
    Base::u_lb_.tail(nu_ - n_thrusters_) =
        Scalar(-1.) *
        state->get_pinocchio()->effortLimit.segment(nv_f, nu_ - n_thrusters_);
    Base::u_ub_.tail(nu_ - n_thrusters_) =
        state->get_pinocchio()->effortLimit.segment(nv_f, nu_ - n_thrusters_);
  }
  // Update the floating base actuation part
  set_thrusters(thrusters_);
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::calc(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>& u) {
  if (static_cast<std::size_t>(u.size()) != nu_) {
    throw_pretty(
        "Invalid argument: " << "u has wrong dimension (it should be " +
                                    std::to_string(nu_) + ")");
  }
  if (update_data_) {
    updateData(data);
  }
  data->tau.noalias() = data->dtau_du * u;
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::calcDiff(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  // The derivatives has constant values which were set in createData.
  assert_pretty(MatrixXs(data->dtau_du).isApprox(W_thrust_),
                "dtau_du has wrong value");
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::commands(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>& tau) {
  data->u.noalias() = data->Mtau * tau;
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::torqueTransform(
    const std::shared_ptr<Data>& data, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  static_cast<void>(data);
  // The torque transform has constant values which were set in createData.
  assert_pretty(MatrixXs(data->Mtau).isApprox(Mtau_), "Mtau has wrong value");
}

template <typename Scalar>
std::shared_ptr<typename ActuationModelFloatingBaseThrustersTpl<Scalar>::Data>
ActuationModelFloatingBaseThrustersTpl<Scalar>::createData() {
  std::shared_ptr<Data> data =
      std::allocate_shared<Data>(Eigen::aligned_allocator<Data>(), this);
  updateData(data);
  return data;
}

template <typename Scalar>
template <typename NewScalar>
ActuationModelFloatingBaseThrustersTpl<NewScalar>
ActuationModelFloatingBaseThrustersTpl<Scalar>::cast() const {
  typedef ActuationModelFloatingBaseThrustersTpl<NewScalar> ReturnType;
  typedef StateMultibodyTpl<NewScalar> StateType;
  typedef ThrusterTpl<NewScalar> ThrusterType;
  std::vector<ThrusterType> thrusters = vector_cast<NewScalar>(thrusters_);
  ReturnType ret(
      std::static_pointer_cast<StateType>(state_->template cast<NewScalar>()),
      thrusters);
  return ret;
}

template <typename Scalar>
const std::vector<
    typename ActuationModelFloatingBaseThrustersTpl<Scalar>::Thruster>&
ActuationModelFloatingBaseThrustersTpl<Scalar>::get_thrusters() const {
  return thrusters_;
}

template <typename Scalar>
std::size_t ActuationModelFloatingBaseThrustersTpl<Scalar>::get_nthrusters()
    const {
  return n_thrusters_;
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::set_thrusters(
    const std::vector<Thruster>& thrusters) {
  if (static_cast<std::size_t>(thrusters.size()) != n_thrusters_) {
    throw_pretty("Invalid argument: "
                 << "the number of thrusters is wrong (it should be " +
                        std::to_string(n_thrusters_) + ")");
  }
  thrusters_ = thrusters;
  // Update the mapping matrix from thrusters thrust to body force/moments
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    const Thruster& p = thrusters_[i];
    const Vector3s& f_z = p.pose.rotation() * Vector3s::UnitZ();
    W_thrust_.template topRows<3>().col(i) += f_z;
    W_thrust_.template middleRows<3>(3).col(i).noalias() +=
        p.pose.translation().cross(f_z);
    switch (p.type) {
      case CW:
        W_thrust_.template middleRows<3>(3).col(i) += p.ctorque * f_z;
        break;
      case CCW:
        W_thrust_.template middleRows<3>(3).col(i) -= p.ctorque * f_z;
        break;
    }
    Base::u_lb_(i) = p.min_thrust;
    Base::u_ub_(i) = p.max_thrust;
  }
  // Compute the torque transform matrix from generalized torques to joint
  // torque inputs
  Mtau_ = pseudoInverse(W_thrust_);
  S_.noalias() = W_thrust_ * Mtau_;
  update_data_ = true;
}

template <typename Scalar>
const typename ActuationModelFloatingBaseThrustersTpl<Scalar>::MatrixXs&
ActuationModelFloatingBaseThrustersTpl<Scalar>::get_Wthrust() const {
  return W_thrust_;
}

template <typename Scalar>
const typename ActuationModelFloatingBaseThrustersTpl<Scalar>::MatrixXs&
ActuationModelFloatingBaseThrustersTpl<Scalar>::get_S() const {
  return S_;
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::print(
    std::ostream& os) const {
  os << "ActuationModelFloatingBaseThrusters {nu=" << nu_
     << ", nthrusters=" << n_thrusters_ << ", thrusters=" << std::endl;
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    os << std::to_string(i) << ": " << thrusters_[i];
  }
  os << "}";
}

template <typename Scalar>
void ActuationModelFloatingBaseThrustersTpl<Scalar>::updateData(
    const std::shared_ptr<Data>& data) {
  data->dtau_du = W_thrust_;
  data->Mtau = Mtau_;
  const std::size_t nv = state_->get_nv();
  for (std::size_t k = 0; k < nv; ++k) {
    data->tau_set[k] = if_static(S_(k, k));
  }
  update_data_ = false;
}

template <typename _Scalar>
template <typename ConditionScalar>
typename std::enable_if<std::is_floating_point<ConditionScalar>::value,
                        bool>::type
ActuationModelFloatingBaseThrustersTpl<_Scalar>::if_static(
    const ConditionScalar& condition) {
  return !(fabs(condition) < std::numeric_limits<ConditionScalar>::epsilon());
}

#ifdef CROCODDYL_WITH_CODEGEN
template <typename _Scalar>
template <typename ConditionScalar>
typename std::enable_if<!std::is_floating_point<ConditionScalar>::value,
                        bool>::type
ActuationModelFloatingBaseThrustersTpl<_Scalar>::if_static(
    const ConditionScalar& condition) {
  return CppAD::Value(CppAD::fabs(condition)) >=
         CppAD::numeric_limits<ConditionScalar>::epsilon();
}
#endif

}  // namespace crocoddyl
