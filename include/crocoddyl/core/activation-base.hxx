///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelAbstractTpl<Scalar>::ActivationModelAbstractTpl(
    const std::size_t nr)
    : nr_(nr) {}

template <typename Scalar>
ActivationModelAbstractTpl<Scalar>::ActivationModelAbstractTpl() : nr_(0) {}

}  // namespace crocoddyl
