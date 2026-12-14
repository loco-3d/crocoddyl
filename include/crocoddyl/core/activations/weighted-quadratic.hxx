///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, LAAS-CNRS, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelWeightedQuadTpl<Scalar>::ActivationModelWeightedQuadTpl(
    const VectorXs& weights)
    : Base(weights.size()), weights_(weights), new_weights_(false) {}

}  // namespace crocoddyl
