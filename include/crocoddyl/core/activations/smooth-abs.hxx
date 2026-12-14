///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2020, University of Edinburgh
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
ActivationModelSmoothAbsTpl<Scalar>::ActivationModelSmoothAbsTpl(
    const std::size_t nr, const Scalar delta)
    : Base(nr, delta) {}

}  // namespace crocoddyl
