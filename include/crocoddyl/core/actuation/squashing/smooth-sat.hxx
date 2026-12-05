///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, University of Edinburgh, IRI: CSIC-UPC,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
SquashingModelSmoothSatTpl<Scalar>::SquashingModelSmoothSatTpl(
    const Eigen::Ref<const VectorXs>& u_lb,
    const Eigen::Ref<const VectorXs>& u_ub, const std::size_t ns)
    : Base(ns) {
  u_lb_ = u_lb;
  u_ub_ = u_ub;

  s_lb_ = u_lb_;
  s_ub_ = u_ub_;

  smooth_ = Scalar(0.1);

  d_ = (u_ub_ - u_lb_) * smooth_;
  a_ = d_.array() * d_.array();
}

template <typename Scalar>
void SquashingModelSmoothSatTpl<Scalar>::calc(
    const std::shared_ptr<SquashingDataAbstract>& data,
    const Eigen::Ref<const VectorXs>& s) {
  // Squashing function used: "Smooth abs":
  // s(u) = 0.5*(lb + ub + sqrt(smooth + (u - lb)^2) - sqrt(smooth + (u -
  // ub)^2))
  data->u =
      Scalar(0.5) * (Eigen::sqrt((s - u_lb_).array().square() + a_.array()) -
                     Eigen::sqrt((s - u_ub_).array().square() + a_.array()) +
                     u_lb_.array() + u_ub_.array());
}

template <typename Scalar>
void SquashingModelSmoothSatTpl<Scalar>::calcDiff(
    const std::shared_ptr<SquashingDataAbstract>& data,
    const Eigen::Ref<const VectorXs>& s) {
  data->du_ds.diagonal() =
      Scalar(0.5) *
      ((s - u_lb_).array() /
           Eigen::sqrt(a_.array() + (s - u_lb_).array().square()) -
       (s - u_ub_).array() /
           Eigen::sqrt(a_.array() + (s - u_ub_).array().square()));
}

template <typename Scalar>
template <typename NewScalar>
SquashingModelSmoothSatTpl<NewScalar> SquashingModelSmoothSatTpl<Scalar>::cast()
    const {
  typedef SquashingModelSmoothSatTpl<NewScalar> ReturnType;
  ReturnType ret(u_lb_.template cast<NewScalar>(),
                 u_ub_.template cast<NewScalar>(), ns_);
  ret.set_smooth(scalar_cast<NewScalar>(smooth_));
  return ret;
}

template <typename Scalar>
const Scalar SquashingModelSmoothSatTpl<Scalar>::get_smooth() const {
  return smooth_;
}

template <typename Scalar>
void SquashingModelSmoothSatTpl<Scalar>::set_smooth(const Scalar smooth) {
  if (smooth < 0.) {
    throw_pretty("Invalid argument: " << "Smooth value has to be positive");
  }
  smooth_ = smooth;

  d_ = (u_ub_ - u_lb_) * smooth_;
  a_ = d_.array() * d_.array();

  s_lb_ = u_lb_;
  s_ub_ = u_ub_;
}

template <typename Scalar>
const typename SquashingModelSmoothSatTpl<Scalar>::VectorXs&
SquashingModelSmoothSatTpl<Scalar>::get_d() const {
  return d_;
}

}  // namespace crocoddyl
