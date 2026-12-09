///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, LAAS-CNRS, University of Edinburgh,
//                          University of Oxford, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files. All
// rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelQuadraticBarrierTpl<Scalar>::ActivationModelQuadraticBarrierTpl(
    const ActivationBounds& bounds)
    : Base(bounds.lb.size()), bounds_(bounds) {}

}  // namespace crocoddyl
