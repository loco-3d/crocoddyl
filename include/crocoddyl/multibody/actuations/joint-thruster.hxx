///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
JointDynamicsModelThrusterTpl<Scalar>::JointDynamicsModelThrusterTpl(
    const std::vector<Thruster>& thrusters)
    : Base(1, 7, 6, thrusters.size()),
      thrusters_(thrusters),
      n_thrusters_(thrusters.size()),
      W_thrust_(6, n_thrusters_),
      Mtau_(n_thrusters_, 6) {
  set_thrusters(thrusters_);
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::calc(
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
  data->dtau_du = W_thrust_;
  data->Mtau = Mtau_;
  data->tau.noalias() = data->dtau_du * u;
  data->friction.setZero();
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::calcDiff(
    const std::shared_ptr<JointDynamicsDataAbstract>& data,
    const Eigen::Ref<const VectorXs>&, const Eigen::Ref<const VectorXs>&,
    const Eigen::Ref<const VectorXs>&) {
  data->dtau_dq.setZero();
  data->dtau_dv.setZero();
#ifndef NDEBUG
  assert_pretty(data->dtau_du.isApprox(W_thrust_), "dtau_du has wrong value");
  assert_pretty(data->Mtau.isApprox(Mtau_), "Mtau has wrong value");
#endif
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::commands(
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
  data->dtau_du = W_thrust_;
  data->Mtau = Mtau_;
  data->u.noalias() = data->Mtau * tau;
  data->friction.setZero();
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::computeJointTorqueRegressor(
    Eigen::Ref<MatrixXs> joint_dtau_dp, const Eigen::Ref<const VectorXs>& q,
    const Eigen::Ref<const VectorXs>& v,
    const Eigen::Ref<const VectorXs>& u) const {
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
  if (static_cast<std::size_t>(joint_dtau_dp.rows()) != nv_ ||
      static_cast<std::size_t>(joint_dtau_dp.cols()) != n_thrusters_) {
    throw_pretty("Invalid argument: joint_dtau_dp has wrong dimensions");
  }

  joint_dtau_dp.setZero();
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    const Vector3s f_z = thrusters_[i].pose.rotation() * Vector3s::UnitZ();
    const Scalar sign = thrusters_[i].type == CW ? Scalar(1.) : Scalar(-1.);
    joint_dtau_dp.template middleRows<3>(3).col(i).noalias() =
        sign * u[i] * f_z;
  }
}

template <typename Scalar>
std::shared_ptr<
    typename JointDynamicsModelThrusterTpl<Scalar>::JointDynamicsDataAbstract>
JointDynamicsModelThrusterTpl<Scalar>::createData() {
  std::shared_ptr<JointDynamicsDataAbstract> data =
      std::allocate_shared<JointDynamicsDataAbstract>(
          Eigen::aligned_allocator<JointDynamicsDataAbstract>(), this);
  data->dtau_du = W_thrust_;
  data->Mtau = Mtau_;
  return data;
}

template <typename Scalar>
const std::vector<typename JointDynamicsModelThrusterTpl<Scalar>::Thruster>&
JointDynamicsModelThrusterTpl<Scalar>::get_thrusters() const {
  return thrusters_;
}

template <typename Scalar>
std::size_t JointDynamicsModelThrusterTpl<Scalar>::get_nthrusters() const {
  return n_thrusters_;
}

template <typename Scalar>
std::size_t JointDynamicsModelThrusterTpl<Scalar>::get_np() const {
  return n_thrusters_;
}

template <typename Scalar>
const typename JointDynamicsModelThrusterTpl<Scalar>::MatrixXs&
JointDynamicsModelThrusterTpl<Scalar>::get_Wthrust() const {
  return W_thrust_;
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::set_thrusters(
    const std::vector<Thruster>& thrusters) {
  if (static_cast<std::size_t>(thrusters.size()) != n_thrusters_) {
    throw_pretty("Invalid argument: "
                 << "the number of thrusters is wrong (it should be " +
                        std::to_string(n_thrusters_) + ")");
  }
  thrusters_ = thrusters;
  updateMapping();
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::set_parameters(
    const Eigen::Ref<const VectorXs>& p) {
  if (static_cast<std::size_t>(p.size()) != n_thrusters_) {
    throw_pretty("Invalid argument: p has wrong dimension (it should be " +
                 std::to_string(n_thrusters_) + ")");
  }
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    thrusters_[i].ctorque = p[i];
  }
  updateMapping();
}

template <typename Scalar>
typename JointDynamicsModelThrusterTpl<Scalar>::VectorXs
JointDynamicsModelThrusterTpl<Scalar>::get_parameters() const {
  VectorXs parameters(n_thrusters_);
  get_parameters(parameters);
  return parameters;
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::get_parameters(
    Eigen::Ref<VectorXs> parameters) const {
  if (static_cast<std::size_t>(parameters.size()) != n_thrusters_) {
    throw_pretty("Invalid argument: parameters has wrong dimension");
  }
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    parameters[i] = thrusters_[i].ctorque;
  }
}

template <typename Scalar>
typename JointDynamicsModelThrusterTpl<Scalar>::VectorXs
JointDynamicsModelThrusterTpl<Scalar>::get_parametrization() const {
  return get_parameters();
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::updateParametrizationDerivative(
    Eigen::Ref<MatrixXs> dgamma_dp) const {
  if (static_cast<std::size_t>(dgamma_dp.rows()) != n_thrusters_ ||
      static_cast<std::size_t>(dgamma_dp.cols()) != n_thrusters_) {
    throw_pretty("Invalid argument: dgamma_dp has wrong dimensions");
  }
  dgamma_dp.setIdentity();
}

template <typename Scalar>
template <typename NewScalar>
JointDynamicsModelThrusterTpl<NewScalar>
JointDynamicsModelThrusterTpl<Scalar>::cast() const {
  typedef JointDynamicsModelThrusterTpl<NewScalar> ReturnType;
  ReturnType ret(vector_cast<NewScalar>(thrusters_));
  return ret;
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::print(std::ostream& os) const {
  os << "JointDynamicsModelThruster {id=" << id_ << ", nq=" << nq_
     << ", nv=" << nv_ << ", nu=" << nu_ << ", nthrusters=" << n_thrusters_
     << "}";
}

template <typename Scalar>
void JointDynamicsModelThrusterTpl<Scalar>::updateMapping() {
  W_thrust_.setZero();
  for (std::size_t i = 0; i < n_thrusters_; ++i) {
    const Thruster& thruster = thrusters_[i];
    const Vector3s f_z = thruster.pose.rotation() * Vector3s::UnitZ();
    W_thrust_.template topRows<3>().col(i) = f_z;
    W_thrust_.template middleRows<3>(3).col(i).noalias() =
        thruster.pose.translation().cross(f_z);
    switch (thruster.type) {
      case CW:
        W_thrust_.template middleRows<3>(3).col(i) += thruster.ctorque * f_z;
        break;
      case CCW:
        W_thrust_.template middleRows<3>(3).col(i) -= thruster.ctorque * f_z;
        break;
    }
  }
  Mtau_ = pseudoInverse(W_thrust_);
}

}  // namespace crocoddyl
