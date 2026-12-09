///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2021-2025, LAAS-CNRS, Airbus, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModel2NormBarrierTpl<Scalar>::ActivationModel2NormBarrierTpl(
    const std::size_t nr, const Scalar alpha, const bool true_hessian)
    : Base(nr), alpha_(alpha), true_hessian_(true_hessian) {
  if (alpha < Scalar(0.)) {
    throw_pretty("Invalid argument: " << "alpha should be a positive value");
  }
}

}  // namespace crocoddyl
