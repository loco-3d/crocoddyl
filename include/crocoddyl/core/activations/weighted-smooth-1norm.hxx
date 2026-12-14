///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelWeightedSmooth1NormTpl<
    Scalar>::ActivationModelWeightedSmooth1NormTpl(const VectorXs& weights,
                                                   const Scalar delta)
    : Base(weights.size()), weights_(weights), delta_(delta) {
  checkWeights(weights_);
  if (delta_ <= Scalar(0.)) {
    throw_pretty("Invalid argument: delta should be a strictly positive value");
  }
}

}  // namespace crocoddyl
