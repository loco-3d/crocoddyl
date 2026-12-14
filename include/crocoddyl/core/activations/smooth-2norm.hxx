///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2020-2026, LAAS-CNRS, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelSmooth2NormTpl<Scalar>::ActivationModelSmooth2NormTpl(
    const std::size_t nr, const Scalar eps)
    : Base(nr), eps_(eps) {
  if (eps < Scalar(0.)) {
    throw_pretty("Invalid argument: " << "eps should be a positive value");
  }
}

}  // namespace crocoddyl
