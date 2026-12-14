///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2020-2025, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelQuadFlatLogTpl<Scalar>::ActivationModelQuadFlatLogTpl(
    const std::size_t nr, const Scalar alpha)
    : Base(nr), alpha_(alpha) {
  if (alpha < Scalar(0.)) {
    throw_pretty("Invalid argument: " << "alpha should be a positive value");
  }
}

}  // namespace crocoddyl
