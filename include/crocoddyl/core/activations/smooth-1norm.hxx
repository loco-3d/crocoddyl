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
ActivationModelSmooth1NormTpl<Scalar>::ActivationModelSmooth1NormTpl(
    const std::size_t nr, const Scalar delta)
    : Base(nr), delta_(delta) {
  if (delta_ <= Scalar(0.)) {
    throw_pretty("Invalid argument: delta should be a strictly positive value");
  }
}

}  // namespace crocoddyl
