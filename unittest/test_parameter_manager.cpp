///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026-2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#define BOOST_TEST_NO_MAIN
#define BOOST_TEST_ALTERNATIVE_INIT_API

#include <array>
#include <type_traits>
#include <utility>

#include "crocoddyl/core/actions/lqr.hpp"
#include "crocoddyl/core/integrator/euler.hpp"
#include "crocoddyl/core/params/parameter-manager.hpp"
#include "crocoddyl/core/states/euclidean.hpp"
#include "factory/dynamics.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;
using namespace crocoddyl::unittest;

using crocoddyl::Exception;
using crocoddyl::ParameterDataManager;
using crocoddyl::ParameterManager;

namespace {

template <typename _Scalar>
class ActionParamsProbeTpl
    : public crocoddyl::ActionModelParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ParamsModelBase, ActionParamsProbeTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::ActionModelParamsAbstractTpl<Scalar> Base;
  typedef typename Base::ActionDataAbstract ActionDataAbstract;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;
  typedef typename Base::MatrixXs MatrixXs;

  ActionParamsProbeTpl(std::shared_ptr<StateAbstract> state,
                       const std::size_t np, const Scalar scale)
      : Base(state, np),
        scale(scale),
        check_calls(0),
        update_calls(0),
        sensitivity_calls(0) {}

  bool checkData(
      const std::shared_ptr<ParamsDataAbstract>& data) const override {
    ++check_calls;
    return Base::checkData(data);
  }

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    if (data == nullptr || static_cast<std::size_t>(p.size()) != this->np_) {
      throw_pretty("Invalid argument: action parameter update is inconsistent");
    }
    data->p = p;
    ++update_calls;
  }

  void computeParamSensitivity(
      const std::shared_ptr<ActionDataAbstract>&,
      const std::shared_ptr<ParamsDataAbstract>& params,
      Eigen::Ref<MatrixXs> dx_dp, const Eigen::Ref<const VectorXs>&,
      const Eigen::Ref<const VectorXs>&) override {
    if (params == nullptr) {
      throw_pretty("Invalid argument: action parameter data is null");
    }
    for (std::size_t j = 0; j < this->np_; ++j) {
      dx_dp.col(static_cast<Eigen::Index>(j)).setConstant(scale + Scalar(j));
    }
    ++sensitivity_calls;
  }

  template <typename NewScalar>
  ActionParamsProbeTpl<NewScalar> cast() const {
    ActionParamsProbeTpl<NewScalar> model(
        this->state_->template cast<NewScalar>(), this->np_,
        crocoddyl::scalar_cast<NewScalar>(scale));
    model.set_lb(this->lb_.template cast<NewScalar>());
    model.set_ub(this->ub_.template cast<NewScalar>());
    return model;
  }

  Scalar scale;
  mutable std::size_t check_calls;
  std::size_t update_calls;
  std::size_t sensitivity_calls;
};

template <typename _Scalar>
class DynamicsParamsProbeTpl
    : public crocoddyl::DynamicsParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ParamsModelBase, DynamicsParamsProbeTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::DynamicsParamsAbstractTpl<Scalar> Base;
  typedef typename Base::DynamicsDataAbstract DynamicsDataAbstract;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;
  typedef typename Base::MatrixXs MatrixXs;

  DynamicsParamsProbeTpl(std::shared_ptr<StateAbstract> state,
                         const std::size_t np, const Scalar scale)
      : Base(state, np),
        scale(scale),
        check_calls(0),
        update_calls(0),
        regressor_calls(0) {}

  bool checkData(
      const std::shared_ptr<ParamsDataAbstract>& data) const override {
    ++check_calls;
    return Base::checkData(data);
  }

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    if (data == nullptr || static_cast<std::size_t>(p.size()) != this->np_) {
      throw_pretty(
          "Invalid argument: dynamics parameter update is inconsistent");
    }
    data->p = p;
    ++update_calls;
  }

  void computeJointTorqueRegressor(
      const std::shared_ptr<DynamicsDataAbstract>&,
      const std::shared_ptr<ParamsDataAbstract>& params,
      Eigen::Ref<MatrixXs> dtau_dp, const Eigen::Ref<const VectorXs>&,
      const Eigen::Ref<const VectorXs>&) override {
    if (params == nullptr) {
      throw_pretty("Invalid argument: dynamics parameter data is null");
    }
    for (std::size_t j = 0; j < this->np_; ++j) {
      dtau_dp.col(static_cast<Eigen::Index>(j)).setConstant(scale + Scalar(j));
    }
    ++regressor_calls;
  }

  template <typename NewScalar>
  DynamicsParamsProbeTpl<NewScalar> cast() const {
    DynamicsParamsProbeTpl<NewScalar> model(
        this->state_->template cast<NewScalar>(), this->np_,
        crocoddyl::scalar_cast<NewScalar>(scale));
    model.set_lb(this->lb_.template cast<NewScalar>());
    model.set_ub(this->ub_.template cast<NewScalar>());
    return model;
  }

  Scalar scale;
  mutable std::size_t check_calls;
  std::size_t update_calls;
  std::size_t regressor_calls;
};

template <typename _Scalar>
class NodeDependentActionParamsTpl
    : public crocoddyl::ActionModelParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef crocoddyl::ActionModelParamsAbstractTpl<Scalar> Base;
  typedef typename Base::ActionDataAbstract ActionDataAbstract;
  typedef typename Base::MatrixXs MatrixXs;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;

  NodeDependentActionParamsTpl(std::shared_ptr<StateAbstract> state,
                               const std::size_t np)
      : Base(state, np) {}

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    data->p = p;
  }

  void computeParamSensitivity(
      const std::shared_ptr<ActionDataAbstract>&,
      const std::shared_ptr<ParamsDataAbstract>& params,
      Eigen::Ref<MatrixXs> dx_dp, const Eigen::Ref<const VectorXs>& x,
      const Eigen::Ref<const VectorXs>& u) override {
    for (std::size_t j = 0; j < this->np_; ++j) {
      dx_dp.col(static_cast<Eigen::Index>(j))
          .setConstant(x[0] + u[0] + params->p[static_cast<Eigen::Index>(j)]);
    }
  }
};

template <typename _Scalar>
class NodeDependentDynamicsParamsTpl
    : public crocoddyl::DynamicsParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef _Scalar Scalar;
  typedef crocoddyl::DynamicsParamsAbstractTpl<Scalar> Base;
  typedef typename Base::DynamicsDataAbstract DynamicsDataAbstract;
  typedef typename Base::MatrixXs MatrixXs;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;

  NodeDependentDynamicsParamsTpl(std::shared_ptr<StateAbstract> state,
                                 const std::size_t np)
      : Base(state, np) {}

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    data->p = p;
  }

  void computeJointTorqueRegressor(
      const std::shared_ptr<DynamicsDataAbstract>& data,
      const std::shared_ptr<ParamsDataAbstract>& params,
      Eigen::Ref<MatrixXs> dtau_dp, const Eigen::Ref<const VectorXs>& x,
      const Eigen::Ref<const VectorXs>& u) override {
    for (std::size_t j = 0; j < this->np_; ++j) {
      dtau_dp.col(static_cast<Eigen::Index>(j))
          .setConstant(x[0] + data->vdot[0] + u[0] +
                       params->p[static_cast<Eigen::Index>(j)]);
    }
  }
};

template <typename Scalar>
class DynamicsDataModelStubTpl {
 public:
  typedef crocoddyl::StateAbstractTpl<Scalar> StateAbstract;

  DynamicsDataModelStubTpl(std::shared_ptr<StateAbstract> state,
                           const std::size_t nu)
      : state_(state), nu_(nu) {}

  const std::shared_ptr<StateAbstract>& get_state() const { return state_; }
  std::size_t get_np() const { return 0; }
  std::size_t get_nu() const { return nu_; }
  std::size_t get_ng() const { return 0; }
  std::size_t get_nh() const { return 0; }
  crocoddyl::DynamicsType get_dyn_type() const {
    return crocoddyl::DynamicsType::ContinuousControl;
  }

 private:
  std::shared_ptr<StateAbstract> state_;
  std::size_t nu_;
};

template <typename Scalar>
struct ParameterManagerFixtureTpl {
  typedef crocoddyl::ParameterManagerTpl<Scalar> Manager;
  typedef typename Manager::StateAbstract State;
  typedef ActionParamsProbeTpl<Scalar> ActionParams;
  typedef DynamicsParamsProbeTpl<Scalar> DynamicsParams;
  typedef typename Manager::VectorXs VectorXs;

  explicit ParameterManagerFixtureTpl(
      std::shared_ptr<State> state =
          std::make_shared<crocoddyl::StateVectorTpl<Scalar> >(4))
      : state(state), manager(state) {
    action_zeta = std::make_shared<ActionParams>(state, 1, Scalar(30));
    dynamics_zulu = std::make_shared<DynamicsParams>(state, 2, Scalar(50));
    action_alpha = std::make_shared<ActionParams>(state, 2, Scalar(10));
    dynamics_idle = std::make_shared<DynamicsParams>(state, 1, Scalar(70));
    dynamics_beta = std::make_shared<DynamicsParams>(state, 1, Scalar(40));
    action_middle = std::make_shared<ActionParams>(state, 1, Scalar(20));
    action_alpha->set_lb(VectorXs::Constant(2, Scalar(-2)));
    action_alpha->set_ub(VectorXs::Constant(2, Scalar(2)));
    dynamics_zulu->set_lb(VectorXs::Constant(2, Scalar(-5)));
    dynamics_zulu->set_ub(VectorXs::Constant(2, Scalar(5)));

    manager.addParam("zeta", action_zeta);
    manager.addParam("zulu", dynamics_zulu);
    manager.addParam("alpha", action_alpha);
    manager.addParam("idle", dynamics_idle, false);
    manager.addParam("beta", dynamics_beta);
    manager.addParam("middle", action_middle, false);
  }

  std::shared_ptr<State> state;
  Manager manager;
  std::shared_ptr<ActionParams> action_alpha;
  std::shared_ptr<ActionParams> action_middle;
  std::shared_ptr<ActionParams> action_zeta;
  std::shared_ptr<DynamicsParams> dynamics_beta;
  std::shared_ptr<DynamicsParams> dynamics_idle;
  std::shared_ptr<DynamicsParams> dynamics_zulu;
};

typedef ParameterManagerFixtureTpl<double> ParameterManagerFixture;
typedef ParameterManager::ParameterItem ParameterItem;

static_assert(
    std::is_same<decltype(std::declval<const ParameterItem&>().get_name()),
                 const std::string&>::value,
    "ParameterItem name must be read-only");
static_assert(
    std::is_same<decltype(std::declval<const ParameterItem&>().get_param()),
                 const std::shared_ptr<crocoddyl::ParamsAbstract>&>::value,
    "ParameterItem pointer must be read-only");
static_assert(
    std::is_same<decltype(std::declval<const ParameterItem&>().get_active()),
                 bool>::value,
    "ParameterItem activity must be returned by value");
static_assert(std::is_copy_constructible<ParameterItem>::value,
              "ParameterItem must remain copy constructible");
static_assert(!std::is_copy_assignable<ParameterItem>::value &&
                  !std::is_move_assignable<ParameterItem>::value,
              "ParameterItem metadata must not be replaced by assignment");

void test_constructor(StateModelTypes::Type state_type) {
  const auto state = StateModelFactory().create(state_type);
  ParameterManager model(state);
  BOOST_CHECK(model.get_state() == state);
  BOOST_CHECK_EQUAL(model.get_np(), 0u);
  BOOST_CHECK(model.get_action_params().empty());
  BOOST_CHECK(model.get_dynamics_params().empty());
  BOOST_CHECK(model.get_active_set().empty());
  BOOST_CHECK(model.get_inactive_set().empty());

  std::ostringstream stream;
  stream << model;
  BOOST_CHECK(!stream.str().empty());
}

void test_addParam(StateModelTypes::Type state_type) {
  const auto state = StateModelFactory().create(state_type);
  ParameterManager model(state);
  model.addParam(
      "action",
      std::make_shared<ParameterManagerFixture::ActionParams>(state, 2, 10.));
  BOOST_CHECK_EQUAL(model.get_np_action(), 2u);
  BOOST_CHECK_EQUAL(model.get_np_dynamics(), 0u);

  model.addParam(
      "dynamics",
      std::make_shared<ParameterManagerFixture::DynamicsParams>(state, 3, 20.));
  model.addParam(
      "inactive",
      std::make_shared<ParameterManagerFixture::DynamicsParams>(state, 1, 30.),
      false);
  BOOST_CHECK_EQUAL(model.get_np(), 5u);
  BOOST_CHECK_EQUAL(model.get_np_action(), 2u);
  BOOST_CHECK_EQUAL(model.get_np_dynamics(), 3u);
  BOOST_CHECK_EQUAL(model.get_active_set().size(), 2u);
  BOOST_CHECK_EQUAL(model.get_inactive_set().count("inactive"), 1u);
}

void test_addParam_error_message(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  const auto original = fixture.manager.get_action_params().at("alpha");
  const std::shared_ptr<ParameterManagerFixture::ActionParams> null_param;
  CaptureIOStream capture;
  capture.beginCapture();
  fixture.manager.addParam("alpha", null_param);
  capture.endCapture();
  BOOST_CHECK_EQUAL(capture.str(),
                    "Warning: we couldn't add the alpha parameter item, it "
                    "already existed.\n");
  BOOST_CHECK(fixture.manager.get_action_params().at("alpha") == original);
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 6u);
  BOOST_CHECK_EQUAL(fixture.manager.get_active_set().size(), 4u);
}

void test_removeParam(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  fixture.manager.removeParam("middle");
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 6u);
  BOOST_CHECK_EQUAL(fixture.manager.get_action_params().count("middle"), 0u);
  BOOST_CHECK_EQUAL(fixture.manager.get_inactive_set().count("middle"), 0u);

  fixture.manager.removeParam("beta");
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 5u);
  BOOST_CHECK_EQUAL(fixture.manager.get_np_dynamics(), 2u);
  BOOST_CHECK_EQUAL(fixture.manager.get_dynamics_params().count("beta"), 0u);
  BOOST_CHECK_EQUAL(fixture.manager.get_active_set().count("beta"), 0u);
}

void test_removeParam_error_message(StateModelTypes::Type state_type) {
  ParameterManager model(StateModelFactory().create(state_type));
  CaptureIOStream capture;
  capture.beginCapture();
  model.removeParam("missing");
  capture.endCapture();
  BOOST_CHECK_EQUAL(capture.str(),
                    "Warning: we couldn't remove the missing parameter item, "
                    "it doesn't exist.\n");
}

void test_changeParamStatus(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  const auto alpha = fixture.manager.get_action_params().at("alpha");
  BOOST_CHECK_EQUAL(alpha->get_name(), "alpha");
  BOOST_CHECK(alpha->get_param() == fixture.action_alpha);
  BOOST_CHECK(alpha->get_active());
  const Eigen::VectorXd lb = Eigen::VectorXd::Constant(2, -3.);
  alpha->get_param()->set_lb(lb);
  BOOST_CHECK(fixture.action_alpha->get_lb().isApprox(lb));

  fixture.manager.changeParamStatus("alpha", false);
  BOOST_CHECK(!fixture.manager.getParamStatus("alpha"));
  BOOST_CHECK(!alpha->get_active());
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 4u);
  BOOST_CHECK_EQUAL(fixture.manager.get_np_action(), 1u);
  BOOST_CHECK_EQUAL(fixture.manager.get_active_set().count("alpha"), 0u);
  BOOST_CHECK_EQUAL(fixture.manager.get_inactive_set().count("alpha"), 1u);

  fixture.manager.changeParamStatus("alpha", true);
  BOOST_CHECK(fixture.manager.getParamStatus("alpha"));
  BOOST_CHECK(alpha->get_active());
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 6u);
  BOOST_CHECK_EQUAL(fixture.manager.get_np_action(), 3u);
  BOOST_CHECK_EQUAL(fixture.manager.get_active_set().count("alpha"), 1u);
  BOOST_CHECK_EQUAL(fixture.manager.get_inactive_set().count("alpha"), 0u);
}

void test_status_error_message(StateModelTypes::Type state_type) {
  ParameterManager model(StateModelFactory().create(state_type));
  CaptureIOStream capture;
  capture.beginCapture();
  model.changeParamStatus("missing", true);
  const bool active = model.getParamStatus("missing");
  capture.endCapture();
  BOOST_CHECK_EQUAL(
      capture.str(),
      "Warning: we couldn't change the status of the missing parameter item, "
      "it doesn't exist.\n"
      "Warning: we couldn't get the status of the missing parameter item, "
      "it doesn't exist.\n");
  BOOST_CHECK(!active);
}

void test_shareMemory(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  const auto data = fixture.manager.createData();
  BOOST_REQUIRE(data != nullptr);
  BOOST_CHECK(data->parameter_data == data.get());
  BOOST_CHECK_EQUAL(data->action_params.size(), 3u);
  BOOST_CHECK_EQUAL(data->dynamics_params.size(), 3u);
  for (const auto& item : data->action_params) {
    BOOST_CHECK(
        std::dynamic_pointer_cast<crocoddyl::ActionModelParamsDataAbstract>(
            item.second) != nullptr);
  }
  for (const auto& item : data->dynamics_params) {
    BOOST_CHECK(
        std::dynamic_pointer_cast<crocoddyl::DynamicsParamsDataAbstract>(
            item.second) != nullptr);
  }

  ParameterDataManager copied_data(*data);
  BOOST_CHECK(copied_data.parameter_data == &copied_data);
  BOOST_CHECK(copied_data.params == data->params);
  BOOST_CHECK(copied_data.action_params == data->action_params);
  BOOST_CHECK(copied_data.dynamics_params == data->dynamics_params);
}

void test_update(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  const auto data = fixture.manager.createData();
  const Eigen::VectorXd p = Eigen::VectorXd::LinSpaced(6, 1., 6.);
  const auto inactive_action_checks = fixture.action_middle->check_calls;
  const auto inactive_dynamics_checks = fixture.dynamics_idle->check_calls;
  fixture.manager.update(data, p);

  BOOST_CHECK(data->params->p.isApprox(p));
  BOOST_CHECK(data->action_params.at("alpha")->p.isApprox(p.segment(0, 2)));
  BOOST_CHECK(data->action_params.at("zeta")->p.isApprox(p.segment(2, 1)));
  BOOST_CHECK(data->dynamics_params.at("beta")->p.isApprox(p.segment(3, 1)));
  BOOST_CHECK(data->dynamics_params.at("zulu")->p.isApprox(p.segment(4, 2)));
  BOOST_CHECK(data->action_params.at("middle")->p.isZero());
  BOOST_CHECK(data->dynamics_params.at("idle")->p.isZero());
  BOOST_CHECK_EQUAL(fixture.action_alpha->update_calls, 1u);
  BOOST_CHECK_EQUAL(fixture.action_zeta->update_calls, 1u);
  BOOST_CHECK_EQUAL(fixture.action_middle->update_calls, 0u);
  BOOST_CHECK_EQUAL(fixture.dynamics_beta->update_calls, 1u);
  BOOST_CHECK_EQUAL(fixture.dynamics_zulu->update_calls, 1u);
  BOOST_CHECK_EQUAL(fixture.dynamics_idle->update_calls, 0u);
  BOOST_CHECK_EQUAL(fixture.action_middle->check_calls,
                    inactive_action_checks + 1u);
  BOOST_CHECK_EQUAL(fixture.dynamics_idle->check_calls,
                    inactive_dynamics_checks + 1u);

  BOOST_CHECK_THROW(fixture.manager.update(data, Eigen::VectorXd::Zero(5)),
                    Exception);
  BOOST_CHECK_THROW(fixture.manager.update(nullptr, p), Exception);
}

void test_calcDiff(StateModelTypes::Type state_type) {
  const auto models = DynamicsModelFactory().create_freeFwdDynamics(
      state_type, ActuationModelTypes::ActuationModelMultibody, false);
  const auto& state = models.dynamics->get_state();
  crocoddyl::IntegratedActionModelEuler action(models.dynamics, models.costs);
  ParameterManagerFixture fixture(state);
  const auto data = fixture.manager.createData();
  const auto action_data = action.createData();
  const auto dynamics_data = models.dynamics->createData();
  const Eigen::VectorXd x = state->zero();
  const Eigen::VectorXd u = Eigen::VectorXd::Ones(action.get_nu());
  Eigen::MatrixXd dx_dp = Eigen::MatrixXd::Constant(
      state->get_ndx(), fixture.manager.get_np_action(), 999.);
  Eigen::MatrixXd dtau_dp = Eigen::MatrixXd::Constant(
      state->get_nv(), fixture.manager.get_np_dynamics(), 999.);
  const auto action_checks = fixture.action_alpha->check_calls;
  const auto dynamics_checks = fixture.dynamics_beta->check_calls;

  fixture.manager.calcDiff_action(data, action_data, dx_dp, x, u);
  BOOST_CHECK_EQUAL(fixture.action_alpha->check_calls, action_checks + 1u);
  BOOST_CHECK_EQUAL(fixture.dynamics_beta->check_calls, dynamics_checks);
  BOOST_CHECK(dx_dp.col(0).isConstant(10.));
  BOOST_CHECK(dx_dp.col(1).isConstant(11.));
  BOOST_CHECK(dx_dp.col(2).isConstant(30.));

  fixture.manager.calcDiff_dynamics(data, dynamics_data, dtau_dp, x, u);
  BOOST_CHECK_EQUAL(fixture.action_alpha->check_calls, action_checks + 1u);
  BOOST_CHECK_EQUAL(fixture.dynamics_beta->check_calls, dynamics_checks + 1u);
  BOOST_CHECK(dtau_dp.col(0).isConstant(40.));
  BOOST_CHECK(dtau_dp.col(1).isConstant(50.));
  BOOST_CHECK(dtau_dp.col(2).isConstant(51.));

  BOOST_CHECK(fixture.manager.calcDiff_action_x(data, action_data, x, u)
                  .isApprox(dx_dp));
  BOOST_CHECK(fixture.manager.calcDiff_dynamics_x(data, dynamics_data, x, u)
                  .isApprox(dtau_dp));
  BOOST_CHECK_EQUAL(fixture.action_alpha->sensitivity_calls, 2u);
  BOOST_CHECK_EQUAL(fixture.action_zeta->sensitivity_calls, 2u);
  BOOST_CHECK_EQUAL(fixture.action_middle->sensitivity_calls, 0u);
  BOOST_CHECK_EQUAL(fixture.dynamics_beta->regressor_calls, 2u);
  BOOST_CHECK_EQUAL(fixture.dynamics_zulu->regressor_calls, 2u);
  BOOST_CHECK_EQUAL(fixture.dynamics_idle->regressor_calls, 0u);

  BOOST_CHECK_THROW(fixture.manager.calcDiff_action(data, nullptr, dx_dp, x, u),
                    Exception);
  BOOST_CHECK_THROW(
      fixture.manager.calcDiff_dynamics(data, nullptr, dtau_dp, x, u),
      Exception);
  BOOST_CHECK_THROW(
      fixture.manager.calcDiff_action(data, action_data, dx_dp,
                                      Eigen::VectorXd::Zero(x.size() - 1), u),
      Exception);
  BOOST_CHECK_THROW(
      fixture.manager.calcDiff_dynamics(data, dynamics_data, dtau_dp, x,
                                        Eigen::VectorXd::Zero(u.size() + 1)),
      Exception);
  Eigen::MatrixXd wrong_dx_dp(dx_dp.rows() + 1, dx_dp.cols());
  Eigen::MatrixXd wrong_dtau_dp(dtau_dp.rows(), dtau_dp.cols() + 1);
  BOOST_CHECK_THROW(
      fixture.manager.calcDiff_action(data, action_data, wrong_dx_dp, x, u),
      Exception);
  BOOST_CHECK_THROW(fixture.manager.calcDiff_dynamics(data, dynamics_data,
                                                      wrong_dtau_dp, x, u),
                    Exception);
}

void test_setZero(StateModelTypes::Type state_type) {
  ParameterManagerFixture fixture(StateModelFactory().create(state_type));
  const auto data = fixture.manager.createData();
  BOOST_CHECK(fixture.manager.zero().isZero());
  const Eigen::VectorXd p = fixture.manager.rand();
  BOOST_CHECK_EQUAL(p.size(), 6);
  BOOST_CHECK((p.array() >= 0.).all());
  BOOST_CHECK((p.array() <= 1.).all());

  data->params->p.setOnes();
  data->params->active = false;
  for (const auto& item : data->action_params) {
    item.second->p.setOnes();
  }
  for (const auto& item : data->dynamics_params) {
    item.second->p.setOnes();
  }
  data->action_params.at("middle")->active = false;
  data->setZero();
  BOOST_CHECK(data->params->p.isZero());
  BOOST_CHECK(!data->params->active);
  BOOST_CHECK(!data->action_params.at("middle")->active);
  for (const auto& item : data->action_params) {
    BOOST_CHECK(item.second->p.isZero());
  }
  for (const auto& item : data->dynamics_params) {
    BOOST_CHECK(item.second->p.isZero());
  }
}

template <typename Scalar>
void test_resize_after_status_change() {
  typedef ParameterManagerFixtureTpl<Scalar> Fixture;
  typedef typename Fixture::Manager Manager;
  typedef typename Manager::VectorXs VectorXs;
  typedef crocoddyl::internal::ParameterDataManagerAccessTpl<Scalar>
      ParameterDataAccess;

  Fixture fixture;
  const std::shared_ptr<typename Manager::ParameterDataManager> data =
      fixture.manager.createData();
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "alpha"), 0u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "zeta"), 2u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "beta"), 3u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "zulu"), 4u);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(*data, "middle"),
                    Exception);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(*data, "idle"),
                    Exception);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(*data, "missing"),
                    Exception);
  typename Manager::ParameterDataManager copied_data(*data);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(copied_data, "zulu"),
                    4u);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(copied_data, "middle"),
                    Exception);
  data->action_params.at("alpha")->active = false;
  data->action_params.at("middle")->active = true;
  fixture.manager.changeParamStatus("alpha", false);
  BOOST_CHECK_EQUAL(fixture.manager.get_np_action(), 1u);
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 4u);
  BOOST_CHECK_THROW(fixture.manager.update(data, VectorXs::Zero(4)), Exception);
  data->resize(&fixture.manager);
  BOOST_CHECK_EQUAL(data->params->np_action, 1u);
  BOOST_CHECK_EQUAL(data->params->np_dynamics, 3u);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(*data, "alpha"),
                    Exception);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "zeta"), 0u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "beta"), 1u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "zulu"), 2u);
  BOOST_CHECK(!data->action_params.at("alpha")->active);
  BOOST_CHECK(data->action_params.at("middle")->active);
  fixture.manager.update(data, VectorXs::LinSpaced(4, Scalar(1), Scalar(4)));
  fixture.manager.changeParamStatus("alpha", false);
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 4u);
  fixture.manager.changeParamStatus("alpha", true);
  data->resize(&fixture.manager);
  BOOST_CHECK_EQUAL(data->params->np, 6u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "alpha"), 0u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "zeta"), 2u);

  fixture.manager.changeParamStatus("middle", true);
  fixture.manager.changeParamStatus("zeta", false);
  data->resize(&fixture.manager);
  copied_data.resize(&fixture.manager);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "alpha"), 0u);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(*data, "middle"), 2u);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(*data, "zeta"),
                    Exception);
  BOOST_CHECK_EQUAL(ParameterDataAccess::getActiveOffset(copied_data, "middle"),
                    2u);
  BOOST_CHECK_THROW(ParameterDataAccess::getActiveOffset(copied_data, "zeta"),
                    Exception);
  BOOST_CHECK(!data->action_params.at("alpha")->active);
  BOOST_CHECK(data->action_params.at("middle")->active);
}

template <typename Scalar>
void test_stale_data_after_add_remove() {
  ParameterManagerFixtureTpl<Scalar> fixture;
  typedef typename ParameterManagerFixtureTpl<Scalar>::VectorXs VectorXs;

  auto data = fixture.manager.createData();
  fixture.manager.removeParam("middle");
  BOOST_CHECK_THROW(data->resize(&fixture.manager), Exception);
  BOOST_CHECK_THROW(fixture.manager.update(data, VectorXs::Zero(6)), Exception);

  data = fixture.manager.createData();
  fixture.manager.removeParam("beta");
  BOOST_CHECK_THROW(data->resize(&fixture.manager), Exception);

  data = fixture.manager.createData();
  fixture.manager.addParam("aardvark",
                           std::make_shared<ActionParamsProbeTpl<Scalar> >(
                               fixture.state, 1, Scalar(5)));
  BOOST_CHECK_THROW(data->resize(&fixture.manager), Exception);
  BOOST_CHECK_THROW(
      fixture.manager.update(data, VectorXs::Zero(fixture.manager.get_np())),
      Exception);
}

template <typename Scalar>
void test_invalid_model() {
  typedef ParameterManagerFixtureTpl<Scalar> Fixture;
  typedef typename Fixture::Manager Manager;
  typedef crocoddyl::StateVectorTpl<Scalar> State;

  BOOST_CHECK_THROW(Manager(std::shared_ptr<State>()), Exception);
  BOOST_CHECK_THROW(
      typename Manager::ParameterItem(
          "null", std::shared_ptr<crocoddyl::ParamsAbstractTpl<Scalar> >()),
      Exception);
  BOOST_CHECK_THROW(typename Manager::ParameterDataManager(
                        static_cast<const Manager*>(nullptr)),
                    Exception);

  Fixture fixture;
  std::shared_ptr<typename Fixture::ActionParams> null_action;
  std::shared_ptr<typename Fixture::DynamicsParams> null_dynamics;
  BOOST_CHECK_THROW(fixture.manager.addParam("null_action", null_action),
                    Exception);
  BOOST_CHECK_THROW(fixture.manager.addParam("null_dynamics", null_dynamics),
                    Exception);
  const std::shared_ptr<State> other_state = std::make_shared<State>(5);
  BOOST_CHECK_THROW(
      fixture.manager.addParam("wrong_state",
                               std::make_shared<typename Fixture::ActionParams>(
                                   other_state, 1, Scalar(1))),
      Exception);
}

template <typename Scalar>
void test_invalid_data() {
  ParameterManagerFixtureTpl<Scalar> fixture;
  typedef typename ParameterManagerFixtureTpl<Scalar>::Manager Manager;
  typedef typename Manager::VectorXs VectorXs;

  const VectorXs p = VectorXs::Zero(fixture.manager.get_np());
  std::shared_ptr<typename Manager::ParameterDataManager> data =
      fixture.manager.createData();
  data->parameter_data = nullptr;
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);

  data = fixture.manager.createData();
  data->action_params.erase("alpha");
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);
  BOOST_CHECK_THROW(data->resize(static_cast<const Manager*>(nullptr)),
                    Exception);

  data = fixture.manager.createData();
  data->action_params.at("alpha").reset();
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);
  BOOST_CHECK_THROW(data->setZero(), Exception);

  data = fixture.manager.createData();
  data->action_params.at("alpha")->resize(3, 0);
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);

  data = fixture.manager.createData();
  data->params->p.resize(fixture.manager.get_np() + 1);
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);

  data = fixture.manager.createData();
  data->params.reset();
  BOOST_CHECK_THROW(fixture.manager.update(data, p), Exception);
  BOOST_CHECK_THROW(data->resize(&fixture.manager), Exception);
  BOOST_CHECK_THROW(data->setZero(), Exception);
}

template <typename Scalar>
void test_manager_copy_and_nonempty_scalar_cast() {
  typedef ParameterManagerFixtureTpl<Scalar> Fixture;
  typedef typename Fixture::Manager Manager;
  typedef typename std::conditional<std::is_same<Scalar, double>::value, float,
                                    double>::type OtherScalar;
  typedef ActionParamsProbeTpl<OtherScalar> OtherActionParams;
  typedef DynamicsParamsProbeTpl<OtherScalar> OtherDynamicsParams;

  Fixture fixture;
  Manager copied(fixture.manager);
  BOOST_CHECK_EQUAL(copied.get_np(), fixture.manager.get_np());
  BOOST_CHECK_EQUAL(copied.get_np_action(), fixture.manager.get_np_action());
  BOOST_CHECK_EQUAL(copied.get_np_dynamics(),
                    fixture.manager.get_np_dynamics());
  BOOST_CHECK(copied.get_action_params().at("alpha") !=
              fixture.manager.get_action_params().at("alpha"));
  BOOST_CHECK(copied.get_action_params().at("alpha")->get_param() ==
              fixture.manager.get_action_params().at("alpha")->get_param());
  copied.changeParamStatus("alpha", false);
  BOOST_CHECK(!copied.getParamStatus("alpha"));
  BOOST_CHECK(fixture.manager.getParamStatus("alpha"));
  BOOST_CHECK_EQUAL(copied.get_np(), 4u);
  BOOST_CHECK_EQUAL(fixture.manager.get_np(), 6u);

  const crocoddyl::ParameterManagerTpl<OtherScalar> casted =
      fixture.manager.template cast<OtherScalar>();
  BOOST_CHECK_EQUAL(casted.get_np(), fixture.manager.get_np());
  BOOST_CHECK_EQUAL(casted.get_np_action(), fixture.manager.get_np_action());
  BOOST_CHECK_EQUAL(casted.get_np_dynamics(),
                    fixture.manager.get_np_dynamics());
  BOOST_CHECK(casted.get_active_set() == fixture.manager.get_active_set());
  BOOST_CHECK(casted.get_inactive_set() == fixture.manager.get_inactive_set());
  BOOST_CHECK_EQUAL(casted.get_action_params().begin()->first, "alpha");
  BOOST_CHECK_EQUAL(casted.get_dynamics_params().begin()->first, "beta");
  const std::shared_ptr<OtherActionParams> action =
      std::dynamic_pointer_cast<OtherActionParams>(
          casted.get_action_params().at("alpha")->get_param());
  const std::shared_ptr<OtherDynamicsParams> dynamics =
      std::dynamic_pointer_cast<OtherDynamicsParams>(
          casted.get_dynamics_params().at("zulu")->get_param());
  BOOST_REQUIRE(action != nullptr);
  BOOST_REQUIRE(dynamics != nullptr);
  BOOST_CHECK_EQUAL(action->scale, OtherScalar(10));
  BOOST_CHECK_EQUAL(dynamics->scale, OtherScalar(50));
  BOOST_CHECK(action->get_lb().isApprox(
      fixture.action_alpha->get_lb().template cast<OtherScalar>()));
  BOOST_CHECK(dynamics->get_ub().isApprox(
      fixture.dynamics_zulu->get_ub().template cast<OtherScalar>()));
}

template <typename Scalar>
void test_parameter_manager_no_allocation() {
  typedef ParameterManagerFixtureTpl<Scalar> Fixture;
  typedef typename Fixture::Manager Manager;
  typedef typename Manager::VectorXs VectorXs;
  typedef crocoddyl::ActionModelLQRTpl<Scalar> ActionModel;
  typedef crocoddyl::DynamicsDataAbstractTpl<Scalar> DynamicsData;

  Fixture fixture;
  const std::shared_ptr<typename Manager::ParameterDataManager> data =
      fixture.manager.createData();
  const std::size_t nu = 2;
  ActionModel action_model(4, nu);
  const std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> > action_data =
      action_model.createData();
  DynamicsDataModelStubTpl<Scalar> dynamics_model(fixture.state, nu);
  const std::shared_ptr<DynamicsData> dynamics_data =
      std::make_shared<DynamicsData>(&dynamics_model);
  const VectorXs p = VectorXs::LinSpaced(6, Scalar(1), Scalar(6));
  const VectorXs x = VectorXs::LinSpaced(4, Scalar(0.1), Scalar(0.4));
  const VectorXs u = VectorXs::LinSpaced(nu, Scalar(0.5), Scalar(0.6));
  typename Manager::MatrixXs dx_dp(fixture.state->get_ndx(),
                                   fixture.manager.get_np_action());
  typename Manager::MatrixXs dtau_dp(fixture.state->get_nv(),
                                     fixture.manager.get_np_dynamics());
  fixture.manager.update(data, p);
  fixture.manager.calcDiff_action(data, action_data, dx_dp, x, u);
  fixture.manager.calcDiff_dynamics(data, dynamics_data, dtau_dp, x, u);
  data->setZero();
  data->resize(&fixture.manager);
  const Scalar* const p_ptr = data->params->p.data();
  const Scalar* const dx_dp_ptr = dx_dp.data();
  const Scalar* const dtau_dp_ptr = dtau_dp.data();

  const bool malloc_was_allowed = Eigen::internal::is_malloc_allowed();
  Eigen::internal::set_is_malloc_allowed(false);
  try {
    for (std::size_t i = 0; i < 100; ++i) {
      fixture.manager.update(data, p);
      fixture.manager.calcDiff_action(data, action_data, dx_dp, x, u);
      fixture.manager.calcDiff_dynamics(data, dynamics_data, dtau_dp, x, u);
      data->setZero();
      data->resize(&fixture.manager);
    }
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
    throw;
  }

  BOOST_CHECK_EQUAL(data->params->p.data(), p_ptr);
  BOOST_CHECK_EQUAL(dx_dp.data(), dx_dp_ptr);
  BOOST_CHECK_EQUAL(dtau_dp.data(), dtau_dp_ptr);
}

template <typename Scalar>
void test_shared_parameter_context_with_parallel_node_workspaces() {
  typedef crocoddyl::ActionModelLQRTpl<Scalar> ActionModel;
  typedef crocoddyl::DynamicsDataAbstractTpl<Scalar> DynamicsData;
  typedef crocoddyl::ParameterManagerTpl<Scalar> Manager;
  typedef crocoddyl::StateVectorTpl<Scalar> State;
  typedef typename Manager::MatrixXs MatrixXs;
  typedef typename Manager::VectorXs VectorXs;

  const std::shared_ptr<State> state = std::make_shared<State>(4);
  Manager manager(state);
  manager.addParam(
      "node",
      std::make_shared<NodeDependentActionParamsTpl<Scalar> >(state, 2));
  manager.addParam(
      "node_dynamics",
      std::make_shared<NodeDependentDynamicsParamsTpl<Scalar> >(state, 2));
  const std::shared_ptr<typename Manager::ParameterDataManager> params_data =
      manager.createData();
  VectorXs p(4);
  p << Scalar(0.2), Scalar(0.6), Scalar(1.2), Scalar(1.6);
  manager.update(params_data, p);

  ActionModel action(4, 1);
  std::array<std::shared_ptr<crocoddyl::ActionDataAbstractTpl<Scalar> >, 2>
      action_data = {{action.createData(), action.createData()}};
  std::array<VectorXs, 2> x = {
      {VectorXs::Constant(4, Scalar(1.)), VectorXs::Constant(4, Scalar(3.))}};
  const VectorXs u = VectorXs::Constant(1, Scalar(0.5));
  DynamicsDataModelStubTpl<Scalar> dynamics_model(state, 1);
  std::array<std::shared_ptr<DynamicsData>, 2> dynamics_data = {
      {std::make_shared<DynamicsData>(&dynamics_model),
       std::make_shared<DynamicsData>(&dynamics_model)}};
  dynamics_data[0]->vdot.setConstant(Scalar(2.));
  dynamics_data[1]->vdot.setConstant(Scalar(4.));
  std::array<MatrixXs, 2> dx_dp = {
      {MatrixXs(state->get_ndx(), 2), MatrixXs(state->get_ndx(), 2)}};
  std::array<MatrixXs, 2> dtau_dp = {
      {MatrixXs(state->get_nv(), 2), MatrixXs(state->get_nv(), 2)}};

  for (std::size_t repeat = 0; repeat < 100; ++repeat) {
#ifdef CROCODDYL_WITH_MULTITHREADING
#pragma omp parallel for num_threads(2)
#endif
    for (std::size_t i = 0; i < 2; ++i) {
      manager.calcDiff_action(params_data, action_data[i], dx_dp[i], x[i], u);
      manager.calcDiff_dynamics(params_data, dynamics_data[i], dtau_dp[i], x[i],
                                u);
    }
  }

  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      BOOST_CHECK(
          dx_dp[i]
              .col(static_cast<Eigen::Index>(j))
              .isConstant(x[i][0] + u[0] + p[static_cast<Eigen::Index>(j)]));
      BOOST_CHECK(dtau_dp[i]
                      .col(static_cast<Eigen::Index>(j))
                      .isConstant(x[i][0] + dynamics_data[i]->vdot[0] + u[0] +
                                  p[static_cast<Eigen::Index>(2 + j)]));
    }
  }
}

void register_unit_tests(StateModelTypes::Type state_type) {
  std::ostringstream test_name;
  test_name << "test_ParameterManager_" << state_type;
  std::cout << "Running " << test_name.str() << std::endl;
  test_suite* ts = BOOST_TEST_SUITE(test_name.str());
  ts->add(BOOST_TEST_CASE(boost::bind(&test_constructor, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_addParam, state_type)));
  ts->add(
      BOOST_TEST_CASE(boost::bind(&test_addParam_error_message, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_removeParam, state_type)));
  ts->add(BOOST_TEST_CASE(
      boost::bind(&test_removeParam_error_message, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_changeParamStatus, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_status_error_message, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_shareMemory, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_update, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_calcDiff, state_type)));
  ts->add(BOOST_TEST_CASE(boost::bind(&test_setZero, state_type)));
  framework::master_test_suite().add(ts);
}

}  // namespace

bool init_function() {
  test_suite& ts = framework::master_test_suite();
  ts.add(BOOST_TEST_CASE(&test_resize_after_status_change<double>));
  ts.add(BOOST_TEST_CASE(&test_resize_after_status_change<float>));
  ts.add(BOOST_TEST_CASE(&test_stale_data_after_add_remove<double>));
  ts.add(BOOST_TEST_CASE(&test_stale_data_after_add_remove<float>));
  ts.add(BOOST_TEST_CASE(&test_invalid_model<double>));
  ts.add(BOOST_TEST_CASE(&test_invalid_model<float>));
  ts.add(BOOST_TEST_CASE(&test_invalid_data<double>));
  ts.add(BOOST_TEST_CASE(&test_invalid_data<float>));
  ts.add(BOOST_TEST_CASE(&test_manager_copy_and_nonempty_scalar_cast<double>));
  ts.add(BOOST_TEST_CASE(&test_manager_copy_and_nonempty_scalar_cast<float>));
  ts.add(BOOST_TEST_CASE(&test_parameter_manager_no_allocation<double>));
  ts.add(BOOST_TEST_CASE(&test_parameter_manager_no_allocation<float>));
  ts.add(BOOST_TEST_CASE(
      &test_shared_parameter_context_with_parallel_node_workspaces<double>));
  ts.add(BOOST_TEST_CASE(
      &test_shared_parameter_context_with_parallel_node_workspaces<float>));

  register_unit_tests(StateModelTypes::StateMultibody_TalosArm);
  register_unit_tests(StateModelTypes::StateMultibody_HyQ);
  register_unit_tests(StateModelTypes::StateMultibody_Talos);
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
