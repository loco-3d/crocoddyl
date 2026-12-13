///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_UNITTEST_DYNAMICS_CONSTRAINT_LAYOUT_HPP_
#define CROCODDYL_UNITTEST_DYNAMICS_CONSTRAINT_LAYOUT_HPP_

#include <memory>

#include "unittest_common.hpp"

namespace crocoddyl {
namespace unittest {

// The fixture has a two-row inactive contact followed by a three-row active
// contact in the constraint manager's ordering.
template <typename Model>
void checkDynamicsConstraintLayout(Model& model,
                                   const typename Model::VectorXs& x) {
  typedef typename Model::Data Data;
  typedef typename Model::VectorXs VectorXs;
  const auto& constraints = model.get_constraints();
  const VectorXs u = VectorXs::Zero(model.get_nu());

  for (const bool compute_all : {false, true}) {
    BOOST_TEST_INFO_SCOPE(model << ", compute_all=" << compute_all);
    constraints->setComputeAllConstraints(compute_all);
    const auto data = std::static_pointer_cast<Data>(model.createData());
    model.calc(data, x, u);
    model.calcDiff(data, x, u);
    const auto& Jc = data->multibody.constraints->Jc;
    BOOST_REQUIRE_EQUAL(Jc.rows(), 5);
    BOOST_CHECK(!Jc.middleRows(compute_all ? 2 : 0, 3).isZero());
    BOOST_CHECK(Jc.middleRows(compute_all ? 0 : 3, 2).isZero());
    BOOST_CHECK_EQUAL(constraints->getComputeAllConstraints(), compute_all);

    const auto invalid = std::static_pointer_cast<Data>(model.createData());
    invalid->multibody.constraints->constraints.erase("a_inactive");
    BOOST_CHECK_THROW(model.calc(invalid, x, u), crocoddyl::Exception);
    BOOST_CHECK_EQUAL(constraints->getComputeAllConstraints(), compute_all);
  }
}

}  // namespace unittest
}  // namespace crocoddyl

#endif  // CROCODDYL_UNITTEST_DYNAMICS_CONSTRAINT_LAYOUT_HPP_
