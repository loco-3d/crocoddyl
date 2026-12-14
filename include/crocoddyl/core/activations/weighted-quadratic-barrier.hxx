///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, University of Edinburgh, LAAS-CNRS,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelWeightedQuadraticBarrierTpl<Scalar>::
    ActivationModelWeightedQuadraticBarrierTpl(const ActivationBounds& bounds,
                                               const VectorXs& weights)
    : Base(bounds.lb.size()), bounds_(bounds), weights_(weights) {}

}  // namespace crocoddyl
