///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename _Scalar>
template <template <typename Scalar> class Model>
JointDynamicsDataFrictionTpl<_Scalar>::JointDynamicsDataFrictionTpl(
    Model<Scalar>* const model)
    : Base(model), tanh1v(Scalar(0.)), tanh2v(Scalar(0.)), tanh4v(Scalar(0.)) {}

template <typename Scalar>
JointDynamicsModelFrictionTpl<Scalar>::JointDynamicsModelFrictionTpl(
    const pinocchio::JointIndex id, const std::size_t nq,
    const Eigen::Ref<const VectorXs>& mu, const JointFrictionType friction_type,
    const bool passive)
    : Base(id, nq, 1, passive ? 0 : 1),
      friction_type_(friction_type),
      np_(0),
      ns_(0),
      gamma_(Vector6s::Zero()),
      fixed_smoothing_(Vector3s::Zero()) {
  const VectorXs fixed_smoothing;
  initialize(mu, fixed_smoothing);
}

template <typename Scalar>
JointDynamicsModelFrictionTpl<Scalar>::JointDynamicsModelFrictionTpl(
    const pinocchio::JointIndex id, const std::size_t nq,
    const Eigen::Ref<const VectorXs>& mu, const JointFrictionType friction_type,
    const Eigen::Ref<const VectorXs>& fixed_smoothing)
    : JointDynamicsModelFrictionTpl(id, nq, mu, friction_type, false,
                                    fixed_smoothing) {}

template <typename Scalar>
JointDynamicsModelFrictionTpl<Scalar>::JointDynamicsModelFrictionTpl(
    const pinocchio::JointIndex id, const std::size_t nq,
    const Eigen::Ref<const VectorXs>& mu, const JointFrictionType friction_type,
    const bool passive, const Eigen::Ref<const VectorXs>& fixed_smoothing)
    : Base(id, nq, 1, passive ? 0 : 1),
      friction_type_(friction_type),
      np_(0),
      ns_(0),
      gamma_(Vector6s::Zero()),
      fixed_smoothing_(Vector3s::Zero()) {
  initialize(mu, fixed_smoothing);
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::calc(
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
  const std::shared_ptr<JointDynamicsDataFriction> d = castData(data);
  updateFrictionTerms(d, v[0]);
  const Scalar control = nu_ == 0 ? Scalar(0.) : u[0];
  d->tau[0] = control - d->friction[0];
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::calcDiff(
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
  const std::shared_ptr<JointDynamicsDataFriction> d = castData(data);
  d->dtau_dq.setZero();
  d->dtau_dv.setZero();
  d->dtau_dv(0, 0) =
      -gamma_[0] * gamma_[1] * (Scalar(1.) - d->tanh1v * d->tanh1v) +
      gamma_[0] * gamma_[2] * (Scalar(1.) - d->tanh2v * d->tanh2v) -
      gamma_[3] * gamma_[4] * (Scalar(1.) - d->tanh4v * d->tanh4v) - gamma_[5];
  if (nu_ != 0) {
    d->dtau_du.setIdentity();
  } else {
    d->dtau_du.setZero();
  }
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::commands(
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
  const std::shared_ptr<JointDynamicsDataFriction> d = castData(data);
  updateFrictionTerms(d, v[0]);
  if (nu_ != 0) {
    d->u[0] = tau[0] + d->friction[0];
  } else {
    d->u.setZero();
  }
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::computeJointTorqueRegressor(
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
      static_cast<std::size_t>(joint_dtau_dp.cols()) != np_) {
    throw_pretty("Invalid argument: joint_dtau_dp has wrong dimensions");
  }

  joint_dtau_dp.setZero();
  const Scalar velocity = v[0];
  using std::tanh;
  const Scalar tanh1v = tanh(gamma_[1] * velocity);
  const Scalar tanh2v = tanh(gamma_[2] * velocity);
  const Scalar tanh4v = tanh(gamma_[4] * velocity);
  const Scalar sech21v = Scalar(1.) - tanh1v * tanh1v;
  const Scalar sech22v = Scalar(1.) - tanh2v * tanh2v;
  const Scalar sech24v = Scalar(1.) - tanh4v * tanh4v;

  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      joint_dtau_dp(0, 0) = gamma_[3] * tanh4v;
      joint_dtau_dp(0, 1) = gamma_[3] * sech24v * gamma_[4] * velocity;
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      joint_dtau_dp(0, 0) = gamma_[3] * tanh4v;
      break;
    case JointFrictionType::Viscous:
      joint_dtau_dp(0, 0) = gamma_[5] * velocity;
      break;
    case JointFrictionType::Stribeck:
      joint_dtau_dp(0, 0) = sech21v * velocity;
      joint_dtau_dp(0, 1) = -sech22v * velocity;
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      break;
    case JointFrictionType::CoulombViscous:
      joint_dtau_dp(0, 0) = gamma_[3] * tanh4v;
      joint_dtau_dp(0, 1) = gamma_[3] * sech24v * gamma_[4] * velocity;
      joint_dtau_dp(0, 2) = gamma_[5] * velocity;
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      joint_dtau_dp(0, 0) = gamma_[3] * tanh4v;
      joint_dtau_dp(0, 1) = gamma_[5] * velocity;
      break;
    case JointFrictionType::CoulombStribeck:
      joint_dtau_dp(0, 0) = sech21v * velocity;
      joint_dtau_dp(0, 1) = -sech22v * velocity;
      joint_dtau_dp(0, 2) = tanh4v;
      joint_dtau_dp(0, 3) = gamma_[3] * sech24v * velocity;
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      joint_dtau_dp(0, 0) = tanh4v;
      break;
    case JointFrictionType::ViscousStribeck:
      joint_dtau_dp(0, 0) = sech21v * velocity;
      joint_dtau_dp(0, 1) = -sech22v * velocity;
      joint_dtau_dp(0, 2) = gamma_[5] * velocity;
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      joint_dtau_dp(0, 0) = gamma_[5] * velocity;
      break;
    case JointFrictionType::Full:
      joint_dtau_dp(0, 0) = tanh1v - tanh2v;
      joint_dtau_dp(0, 1) = gamma_[0] * sech21v * velocity;
      joint_dtau_dp(0, 2) = -gamma_[0] * sech22v * velocity;
      joint_dtau_dp(0, 3) = tanh4v;
      joint_dtau_dp(0, 4) = gamma_[3] * sech24v * velocity;
      joint_dtau_dp(0, 5) = gamma_[5] * velocity;
      break;
    case JointFrictionType::FullFixedSmoothing:
      joint_dtau_dp(0, 0) = tanh1v - tanh2v;
      joint_dtau_dp(0, 1) = tanh4v;
      joint_dtau_dp(0, 2) = gamma_[5] * velocity;
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::set_parameters(
    const Eigen::Ref<const VectorXs>& p) {
  if (static_cast<std::size_t>(p.size()) != np_) {
    throw_pretty("Invalid argument: p has wrong dimension (it should be " +
                 std::to_string(np_) + ")");
  }
  gamma_.setZero();
  using std::exp;
  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      gamma_[3] = exp(p[0]);
      gamma_[4] = exp(p[1]);
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      gamma_[3] = exp(p[0]);
      gamma_[4] = exp(fixed_smoothing_[0]);
      break;
    case JointFrictionType::Viscous:
      gamma_[5] = exp(p[0]);
      break;
    case JointFrictionType::Stribeck:
      gamma_[0] = Scalar(1.);
      gamma_[1] = p[0];
      gamma_[2] = p[1];
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      gamma_[0] = Scalar(1.);
      gamma_[1] = fixed_smoothing_[0];
      gamma_[2] = fixed_smoothing_[1];
      break;
    case JointFrictionType::CoulombViscous:
      gamma_[3] = exp(p[0]);
      gamma_[4] = exp(p[1]);
      gamma_[5] = exp(p[2]);
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      gamma_[3] = exp(p[0]);
      gamma_[4] = exp(fixed_smoothing_[0]);
      gamma_[5] = exp(p[1]);
      break;
    case JointFrictionType::CoulombStribeck:
      gamma_[0] = Scalar(1.);
      gamma_[1] = p[0];
      gamma_[2] = p[1];
      gamma_[3] = p[2];
      gamma_[4] = p[3];
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      gamma_[0] = Scalar(1.);
      gamma_[1] = fixed_smoothing_[0];
      gamma_[2] = fixed_smoothing_[1];
      gamma_[3] = p[0];
      gamma_[4] = fixed_smoothing_[2];
      break;
    case JointFrictionType::ViscousStribeck:
      gamma_[0] = Scalar(1.);
      gamma_[1] = p[0];
      gamma_[2] = p[1];
      gamma_[5] = exp(p[2]);
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      gamma_[0] = Scalar(1.);
      gamma_[1] = fixed_smoothing_[0];
      gamma_[2] = fixed_smoothing_[1];
      gamma_[5] = exp(p[0]);
      break;
    case JointFrictionType::Full:
      gamma_.template head<5>() = p.template head<5>();
      gamma_[5] = exp(p[5]);
      break;
    case JointFrictionType::FullFixedSmoothing:
      gamma_[0] = p[0];
      gamma_[1] = fixed_smoothing_[0];
      gamma_[2] = fixed_smoothing_[1];
      gamma_[3] = p[1];
      gamma_[4] = fixed_smoothing_[2];
      gamma_[5] = exp(p[2]);
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
}

template <typename Scalar>
typename JointDynamicsModelFrictionTpl<Scalar>::VectorXs
JointDynamicsModelFrictionTpl<Scalar>::get_parameters() const {
  VectorXs parameters(np_);
  get_parameters(parameters);
  return parameters;
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::get_parameters(
    Eigen::Ref<VectorXs> parameters) const {
  if (static_cast<std::size_t>(parameters.size()) != np_) {
    throw_pretty("Invalid argument: parameters has wrong dimension");
  }
  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      parameters[0] = gamma_[3];
      parameters[1] = gamma_[4];
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      parameters[0] = gamma_[3];
      break;
    case JointFrictionType::Viscous:
      parameters[0] = gamma_[5];
      break;
    case JointFrictionType::Stribeck:
      parameters[0] = gamma_[1];
      parameters[1] = gamma_[2];
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      break;
    case JointFrictionType::CoulombViscous:
      parameters[0] = gamma_[3];
      parameters[1] = gamma_[4];
      parameters[2] = gamma_[5];
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      parameters[0] = gamma_[3];
      parameters[1] = gamma_[5];
      break;
    case JointFrictionType::CoulombStribeck:
      parameters[0] = gamma_[1];
      parameters[1] = gamma_[2];
      parameters[2] = gamma_[3];
      parameters[3] = gamma_[4];
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      parameters[0] = gamma_[3];
      break;
    case JointFrictionType::ViscousStribeck:
      parameters[0] = gamma_[1];
      parameters[1] = gamma_[2];
      parameters[2] = gamma_[5];
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      parameters[0] = gamma_[5];
      break;
    case JointFrictionType::Full:
      parameters = gamma_;
      break;
    case JointFrictionType::FullFixedSmoothing:
      parameters[0] = gamma_[0];
      parameters[1] = gamma_[3];
      parameters[2] = gamma_[5];
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
}

template <typename Scalar>
typename JointDynamicsModelFrictionTpl<Scalar>::VectorXs
JointDynamicsModelFrictionTpl<Scalar>::get_parametrization() const {
  return to_parametrization(get_parameters());
}

template <typename Scalar>
typename JointDynamicsModelFrictionTpl<Scalar>::VectorXs
JointDynamicsModelFrictionTpl<Scalar>::from_parametrization(
    const Eigen::Ref<const VectorXs>& mu) const {
  if (static_cast<std::size_t>(mu.size()) != np_) {
    throw_pretty("Invalid argument: mu has wrong dimension (it should be " +
                 std::to_string(np_) + ")");
  }
  VectorXs gamma(np_);
  using std::exp;
  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      gamma[0] = exp(mu[0]);
      gamma[1] = exp(mu[1]);
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      gamma[0] = exp(mu[0]);
      break;
    case JointFrictionType::Viscous:
      gamma[0] = exp(mu[0]);
      break;
    case JointFrictionType::Stribeck:
      gamma[0] = mu[0];
      gamma[1] = mu[1];
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      break;
    case JointFrictionType::CoulombViscous:
      gamma[0] = exp(mu[0]);
      gamma[1] = exp(mu[1]);
      gamma[2] = exp(mu[2]);
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      gamma[0] = exp(mu[0]);
      gamma[1] = exp(mu[1]);
      break;
    case JointFrictionType::CoulombStribeck:
      gamma[0] = mu[0];
      gamma[1] = mu[1];
      gamma[2] = mu[2];
      gamma[3] = mu[3];
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      gamma[0] = mu[0];
      break;
    case JointFrictionType::ViscousStribeck:
      gamma[0] = mu[0];
      gamma[1] = mu[1];
      gamma[2] = exp(mu[2]);
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      gamma[0] = exp(mu[0]);
      break;
    case JointFrictionType::Full:
      gamma.template head<5>() = mu.template head<5>();
      gamma[5] = exp(mu[5]);
      break;
    case JointFrictionType::FullFixedSmoothing:
      gamma[0] = mu[0];
      gamma[1] = mu[1];
      gamma[2] = exp(mu[2]);
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
  return gamma;
}

template <typename Scalar>
typename JointDynamicsModelFrictionTpl<Scalar>::VectorXs
JointDynamicsModelFrictionTpl<Scalar>::to_parametrization(
    const Eigen::Ref<const VectorXs>& gamma) const {
  if (static_cast<std::size_t>(gamma.size()) != np_) {
    throw_pretty("Invalid argument: gamma has wrong dimension (it should be " +
                 std::to_string(np_) + ")");
  }
  VectorXs mu(np_);
  using std::log;
  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      mu[0] = log(gamma[0]);
      mu[1] = log(gamma[1]);
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      mu[0] = log(gamma[0]);
      break;
    case JointFrictionType::Viscous:
      mu[0] = log(gamma[0]);
      break;
    case JointFrictionType::Stribeck:
      mu[0] = gamma[0];
      mu[1] = gamma[1];
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      break;
    case JointFrictionType::CoulombViscous:
      mu[0] = log(gamma[0]);
      mu[1] = log(gamma[1]);
      mu[2] = log(gamma[2]);
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      mu[0] = log(gamma[0]);
      mu[1] = log(gamma[1]);
      break;
    case JointFrictionType::CoulombStribeck:
      mu[0] = gamma[0];
      mu[1] = gamma[1];
      mu[2] = gamma[2];
      mu[3] = gamma[3];
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      mu[0] = gamma[0];
      break;
    case JointFrictionType::ViscousStribeck:
      mu[0] = gamma[0];
      mu[1] = gamma[1];
      mu[2] = log(gamma[2]);
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      mu[0] = log(gamma[0]);
      break;
    case JointFrictionType::Full:
      mu.template head<5>() = gamma.template head<5>();
      mu[5] = log(gamma[5]);
      break;
    case JointFrictionType::FullFixedSmoothing:
      mu[0] = gamma[0];
      mu[1] = gamma[1];
      mu[2] = log(gamma[2]);
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
  return mu;
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::updateParametrizationDerivative(
    Eigen::Ref<MatrixXs> dgamma_dp) const {
  if (static_cast<std::size_t>(dgamma_dp.rows()) != np_ ||
      static_cast<std::size_t>(dgamma_dp.cols()) != np_) {
    throw_pretty("Invalid argument: dgamma_dp has wrong dimensions");
  }
  dgamma_dp.setZero();
  dgamma_dp.diagonal().setOnes();
  if (friction_type_ == JointFrictionType::Viscous ||
      friction_type_ == JointFrictionType::Full ||
      friction_type_ == JointFrictionType::ViscousStribeck ||
      friction_type_ == JointFrictionType::ViscousStribeckFixedSmoothing) {
    dgamma_dp(np_ - 1, np_ - 1) = gamma_[5];
  } else if (friction_type_ == JointFrictionType::CoulombViscous ||
             friction_type_ == JointFrictionType::Coulomb ||
             friction_type_ ==
                 JointFrictionType::CoulombViscousFixedSmoothing ||
             friction_type_ == JointFrictionType::CoulombFixedSmoothing) {
    Eigen::Matrix<Scalar, 3, 1> parameters;
    get_parameters(parameters.head(np_));
    dgamma_dp.diagonal() = parameters.head(np_);
  } else if (friction_type_ == JointFrictionType::FullFixedSmoothing) {
    dgamma_dp(np_ - 1, np_ - 1) = gamma_[5];
  }
}

template <typename Scalar>
std::shared_ptr<
    typename JointDynamicsModelFrictionTpl<Scalar>::JointDynamicsDataAbstract>
JointDynamicsModelFrictionTpl<Scalar>::createData() {
  std::shared_ptr<JointDynamicsDataFriction> data =
      std::allocate_shared<JointDynamicsDataFriction>(
          Eigen::aligned_allocator<JointDynamicsDataFriction>(), this);
  if (nu_ != 0) {
    data->dtau_du.setIdentity();
    data->Mtau.setIdentity();
  }
  return data;
}

template <typename Scalar>
JointFrictionType JointDynamicsModelFrictionTpl<Scalar>::get_friction_type()
    const {
  return friction_type_;
}

template <typename Scalar>
std::size_t JointDynamicsModelFrictionTpl<Scalar>::get_np() const {
  return np_;
}

template <typename Scalar>
typename JointDynamicsModelFrictionTpl<Scalar>::VectorXs
JointDynamicsModelFrictionTpl<Scalar>::get_fixed_smoothing_parametrization()
    const {
  VectorXs smoothing(ns_);
  for (std::size_t i = 0; i < ns_; ++i) {
    smoothing[static_cast<Eigen::Index>(i)] =
        fixed_smoothing_[static_cast<Eigen::Index>(i)];
  }
  return smoothing;
}

template <typename Scalar>
bool JointDynamicsModelFrictionTpl<Scalar>::get_passive() const {
  return nu_ == 0;
}

template <typename Scalar>
template <typename NewScalar>
JointDynamicsModelFrictionTpl<NewScalar>
JointDynamicsModelFrictionTpl<Scalar>::cast() const {
  typedef JointDynamicsModelFrictionTpl<NewScalar> ReturnType;
  ReturnType ret(
      id_, nq_, get_parametrization().template cast<NewScalar>(),
      friction_type_, get_passive(),
      get_fixed_smoothing_parametrization().template cast<NewScalar>());
  return ret;
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::print(std::ostream& os) const {
  os << "JointDynamicsModelFriction {id=" << id_ << ", nq=" << nq_
     << ", nv=" << nv_ << ", nu=" << nu_ << ", np=" << np_ << "}";
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::configureDimensions() {
  switch (friction_type_) {
    case JointFrictionType::Coulomb:
      np_ = 2;
      ns_ = 0;
      break;
    case JointFrictionType::CoulombFixedSmoothing:
      np_ = 1;
      ns_ = 1;
      break;
    case JointFrictionType::Viscous:
      np_ = 1;
      ns_ = 0;
      break;
    case JointFrictionType::Stribeck:
      np_ = 2;
      ns_ = 0;
      break;
    case JointFrictionType::StribeckFixedSmoothing:
      np_ = 0;
      ns_ = 2;
      break;
    case JointFrictionType::CoulombViscous:
      np_ = 3;
      ns_ = 0;
      break;
    case JointFrictionType::CoulombViscousFixedSmoothing:
      np_ = 2;
      ns_ = 1;
      break;
    case JointFrictionType::CoulombStribeck:
      np_ = 4;
      ns_ = 0;
      break;
    case JointFrictionType::CoulombStribeckFixedSmoothing:
      np_ = 1;
      ns_ = 3;
      break;
    case JointFrictionType::ViscousStribeck:
      np_ = 3;
      ns_ = 0;
      break;
    case JointFrictionType::ViscousStribeckFixedSmoothing:
      np_ = 1;
      ns_ = 2;
      break;
    case JointFrictionType::Full:
      np_ = 6;
      ns_ = 0;
      break;
    case JointFrictionType::FullFixedSmoothing:
      np_ = 3;
      ns_ = 3;
      break;
    default:
      throw_pretty("Invalid argument: unsupported friction type");
      break;
  }
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::initialize(
    const Eigen::Ref<const VectorXs>& mu,
    const Eigen::Ref<const VectorXs>& fixed_smoothing) {
  configureDimensions();
  if (static_cast<std::size_t>(mu.size()) != np_) {
    throw_pretty("Invalid argument: mu has wrong dimension (it should be " +
                 std::to_string(np_) + ")");
  }
  if (static_cast<std::size_t>(fixed_smoothing.size()) != ns_) {
    throw_pretty(
        "Invalid argument: fixed_smoothing has wrong dimension (it should "
        "be " +
        std::to_string(ns_) + ")");
  }
  fixed_smoothing_.setZero();
  for (std::size_t i = 0; i < ns_; ++i) {
    fixed_smoothing_[static_cast<Eigen::Index>(i)] =
        fixed_smoothing[static_cast<Eigen::Index>(i)];
  }
  set_parameters(mu);
}

template <typename Scalar>
std::shared_ptr<
    typename JointDynamicsModelFrictionTpl<Scalar>::JointDynamicsDataFriction>
JointDynamicsModelFrictionTpl<Scalar>::castData(
    const std::shared_ptr<JointDynamicsDataAbstract>& data) const {
  std::shared_ptr<JointDynamicsDataFriction> d =
      std::dynamic_pointer_cast<JointDynamicsDataFriction>(data);
  if (d == nullptr) {
    throw_pretty("Invalid argument: data is not a JointDynamicsDataFriction");
  }
  return d;
}

template <typename Scalar>
void JointDynamicsModelFrictionTpl<Scalar>::updateFrictionTerms(
    const std::shared_ptr<JointDynamicsDataFriction>& data,
    const Scalar velocity) const {
  using std::tanh;
  data->tanh1v = tanh(gamma_[1] * velocity);
  data->tanh2v = tanh(gamma_[2] * velocity);
  data->tanh4v = tanh(gamma_[4] * velocity);
  data->friction[0] = gamma_[0] * data->tanh1v - gamma_[0] * data->tanh2v +
                      gamma_[3] * data->tanh4v + gamma_[5] * velocity;
}

}  // namespace crocoddyl
