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
#include <limits>
#include <string>
#include <type_traits>

#include "crocoddyl/core/actions/lqr.hpp"
#include "crocoddyl/core/constraints/residual.hpp"
#include "crocoddyl/core/costs/cost-sum.hpp"
#include "crocoddyl/core/costs/residual.hpp"
#include "crocoddyl/core/observer/discretized.hpp"
#include "crocoddyl/core/optctrl/observation.hpp"
#include "crocoddyl/core/optctrl/shooting.hpp"
#include "crocoddyl/core/residuals/control.hpp"
#include "crocoddyl/core/residuals/parameters.hpp"
#include "crocoddyl/core/states/euclidean.hpp"
#include "unittest_common.hpp"

using namespace boost::unit_test;

namespace {

using crocoddyl::Exception;

template <typename _Scalar>
class CountingActionParamsTpl
    : public crocoddyl::ActionModelParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ParamsModelBase, CountingActionParamsTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::ActionModelParamsAbstractTpl<Scalar> Base;
  typedef typename Base::ActionDataAbstract ActionDataAbstract;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;
  typedef typename Base::MatrixXs MatrixXs;

  CountingActionParamsTpl(std::shared_ptr<StateAbstract> state,
                          const std::size_t np)
      : Base(state, np), update_calls(0) {}

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    data->p = p;
    ++update_calls;
  }

  void computeParamSensitivity(const std::shared_ptr<ActionDataAbstract>&,
                               const std::shared_ptr<ParamsDataAbstract>&,
                               Eigen::Ref<MatrixXs> dx_dp,
                               const Eigen::Ref<const VectorXs>&,
                               const Eigen::Ref<const VectorXs>&) override {
    dx_dp.setZero();
  }

  template <typename NewScalar>
  CountingActionParamsTpl<NewScalar> cast() const {
    return CountingActionParamsTpl<NewScalar>(
        this->state_->template cast<NewScalar>(), this->np_);
  }

  std::size_t update_calls;
};

template <typename _Scalar>
class CountingDynamicsParamsTpl
    : public crocoddyl::DynamicsParamsAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::ParamsModelBase, CountingDynamicsParamsTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::DynamicsParamsAbstractTpl<Scalar> Base;
  typedef typename Base::DynamicsDataAbstract DynamicsDataAbstract;
  typedef typename Base::ParamsDataAbstract ParamsDataAbstract;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;
  typedef typename Base::MatrixXs MatrixXs;

  CountingDynamicsParamsTpl(std::shared_ptr<StateAbstract> state,
                            const std::size_t np)
      : Base(state, np), update_calls(0) {}

  void update(const std::shared_ptr<ParamsDataAbstract>& data,
              const Eigen::Ref<const VectorXs>& p) override {
    data->p = p;
    ++update_calls;
  }

  void computeJointTorqueRegressor(const std::shared_ptr<DynamicsDataAbstract>&,
                                   const std::shared_ptr<ParamsDataAbstract>&,
                                   Eigen::Ref<MatrixXs> dtau_dp,
                                   const Eigen::Ref<const VectorXs>&,
                                   const Eigen::Ref<const VectorXs>&) override {
    dtau_dp.setZero();
  }

  template <typename NewScalar>
  CountingDynamicsParamsTpl<NewScalar> cast() const {
    return CountingDynamicsParamsTpl<NewScalar>(
        this->state_->template cast<NewScalar>(), this->np_);
  }

  std::size_t update_calls;
};

template <typename _Scalar>
class DiscreteDynamicsProblemProbeTpl
    : public crocoddyl::DynamicsModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(crocoddyl::DynamicsModelBase,
                         DiscreteDynamicsProblemProbeTpl)

  typedef _Scalar Scalar;
  typedef crocoddyl::DynamicsModelAbstractTpl<Scalar> Base;
  typedef typename Base::DynamicsDataAbstract DynamicsDataAbstract;
  typedef typename Base::ParameterDataManager ParameterDataManager;
  typedef typename Base::ParameterManager ParameterManager;
  typedef typename Base::StateAbstract StateAbstract;
  typedef typename Base::VectorXs VectorXs;
  using Base::calc;
  using Base::calcDiff;

  DiscreteDynamicsProblemProbeTpl(std::shared_ptr<StateAbstract> state,
                                  const std::size_t np)
      : Base(state, crocoddyl::DynamicsType::DiscreteTime, np, 1) {}

  void calc(const std::shared_ptr<DynamicsDataAbstract>& data,
            const Eigen::Ref<const VectorXs>& x,
            const Eigen::Ref<const VectorXs>&) override {
    data->vdot = x;
    data->vdot[0] += this->tau_meas_[0];
    if (this->np_ != 0) {
      const crocoddyl::DataCollectorParamsTpl<Scalar>* params =
          dynamic_cast<const crocoddyl::DataCollectorParamsTpl<Scalar>*>(
              data->shared);
      if (params == nullptr || params->params == nullptr ||
          static_cast<std::size_t>(params->params->p.size()) != this->np_) {
        throw_pretty("Invalid argument: parameter collector is inconsistent");
      }
      for (std::size_t j = 0; j < this->np_; ++j) {
        data->vdot.array() +=
            Scalar(j + 1) * params->params->p[static_cast<Eigen::Index>(j)];
      }
    }
  }

  void calcDiff_xu(const std::shared_ptr<DynamicsDataAbstract>& data,
                   const Eigen::Ref<const VectorXs>&,
                   const Eigen::Ref<const VectorXs>&) override {
    data->Fx.setIdentity();
    data->Fu.setZero();
  }

  void calcDiff_p(const std::shared_ptr<DynamicsDataAbstract>& data,
                  const Eigen::Ref<const VectorXs>&,
                  const Eigen::Ref<const VectorXs>&) override {
    for (std::size_t j = 0; j < this->np_; ++j) {
      data->Fp.col(static_cast<Eigen::Index>(j)).setConstant(Scalar(j + 1));
    }
  }

  using Base::createData;
  std::shared_ptr<DynamicsDataAbstract> createData(
      const std::shared_ptr<ParameterDataManager>& params_data) override {
    if (params_data == nullptr || params_data->params == nullptr ||
        params_data->params->np != this->np_) {
      throw_pretty("Invalid argument: parameter data is inconsistent");
    }
    const std::shared_ptr<DynamicsDataAbstract> data = createData();
    data->shared = params_data.get();
    return data;
  }

  void set_params(const std::shared_ptr<DynamicsDataAbstract>& data,
                  std::shared_ptr<ParameterManager> params) override {
    const crocoddyl::DataCollectorParamsTpl<Scalar>* params_data =
        data != nullptr
            ? dynamic_cast<const crocoddyl::DataCollectorParamsTpl<Scalar>*>(
                  data->shared)
            : nullptr;
    if (params_data == nullptr || params_data->params == nullptr ||
        params == nullptr || params->get_np() != this->np_ ||
        params_data->params->np != this->np_) {
      throw_pretty("Invalid argument: dynamics parameters are inconsistent");
    }
  }

  void update_p(const std::shared_ptr<DynamicsDataAbstract>& data,
                const Eigen::Ref<const VectorXs>& p) override {
    if (data == nullptr || static_cast<std::size_t>(p.size()) != this->np_) {
      throw_pretty("Invalid argument: dynamics parameter vector is invalid");
    }
  }

  template <typename NewScalar>
  DiscreteDynamicsProblemProbeTpl<NewScalar> cast() const {
    DiscreteDynamicsProblemProbeTpl<NewScalar> model(
        this->state_->template cast<NewScalar>(), this->np_);
    model.update_tau(this->tau_meas_.template cast<NewScalar>());
    return model;
  }
};

template <typename Params>
auto create_parameter_manager(const std::shared_ptr<Params>& item) {
  using Scalar = typename Params::Scalar;
  auto params = std::make_shared<crocoddyl::ParameterManagerTpl<Scalar>>(
      item->get_state());
  params->addParam("params", item);
  return params;
}

template <typename Scalar>
std::shared_ptr<crocoddyl::ConstraintModelManagerTpl<Scalar>>
create_parameter_constraints(
    const std::shared_ptr<crocoddyl::StateAbstractTpl<Scalar>>& state,
    const std::size_t nu, const std::size_t np) {
  typedef crocoddyl::ConstraintModelManagerTpl<Scalar> Constraints;
  typedef crocoddyl::ConstraintModelResidualTpl<Scalar> Constraint;
  typedef crocoddyl::ResidualModelControlTpl<Scalar> ControlResidual;
  typedef crocoddyl::ResidualModelParametersTpl<Scalar> ParameterResidual;
  typedef typename crocoddyl::MathBaseTpl<Scalar>::VectorXs VectorXs;

  const std::shared_ptr<Constraints> constraints =
      std::make_shared<Constraints>(state, nu, np);
  constraints->addConstraint(
      "a_control", std::make_shared<Constraint>(
                       state, std::make_shared<ControlResidual>(state, nu)));
  constraints->addConstraint(
      "b_parameter",
      std::make_shared<Constraint>(state, std::make_shared<ParameterResidual>(
                                              state, VectorXs::Zero(np), nu)));
  return constraints;
}

template <typename Scalar>
std::shared_ptr<crocoddyl::DiscretizedObserverModelTpl<Scalar>> create_observer(
    const std::shared_ptr<crocoddyl::StateAbstractTpl<Scalar>>& state,
    const std::size_t np) {
  using VectorXs = typename crocoddyl::MathBaseTpl<Scalar>::VectorXs;
  using Cost = crocoddyl::CostModelResidualTpl<Scalar>;
  const auto dynamics =
      std::make_shared<DiscreteDynamicsProblemProbeTpl<Scalar>>(state, np);
  const auto costs = std::make_shared<crocoddyl::CostModelSumTpl<Scalar>>(
      state, state->get_ndx(), np);
  costs->addCost(
      "control",
      std::make_shared<Cost>(
          state, std::make_shared<crocoddyl::ResidualModelControlTpl<Scalar>>(
                     state, state->get_ndx())),
      Scalar(1));
  if (np != 0) {
    costs->addCost(
        "parameter",
        std::make_shared<Cost>(
            state,
            std::make_shared<crocoddyl::ResidualModelParametersTpl<Scalar>>(
                state, VectorXs::Zero(np), state->get_ndx())),
        Scalar(1));
  }
  return std::make_shared<crocoddyl::DiscretizedObserverModelTpl<Scalar>>(
      dynamics, costs, 1);
}

template <typename Scalar>
auto phase_parameters() {
  using VectorXs = typename crocoddyl::MathBaseTpl<Scalar>::VectorXs;
  VectorXs p1(2);
  p1 << Scalar(-0.2), Scalar(0.4);
  return std::array<VectorXs, 2>{VectorXs::Constant(1, Scalar(0.25)), p1};
}

template <typename Scalar>
struct ShootingFixture {
  using Problem = crocoddyl::ShootingProblemTpl<Scalar>;
  using Action = crocoddyl::ActionModelLQRTpl<Scalar>;
  using Phase = typename Problem::ParameterPhaseModel;
  using Params = CountingActionParamsTpl<Scalar>;
  using Models =
      std::vector<std::shared_ptr<typename Problem::ActionModelAbstract>>;
  using VectorXs = typename Problem::VectorXs;

  const std::shared_ptr<Action> first = std::make_shared<Action>(4, 2, 1, 1, 1);
  const std::shared_ptr<Action> second =
      std::make_shared<Action>(4, 2, 1, 1, 1);
  const std::shared_ptr<Action> last = std::make_shared<Action>(4, 1, 2, 1, 1);
  const std::shared_ptr<Action> terminal =
      std::make_shared<Action>(4, 1, 2, 1, 1);
  const std::array<std::shared_ptr<Params>, 2> items{
      std::make_shared<Params>(first->get_state(), 1),
      std::make_shared<Params>(last->get_state(), 2)};
  const std::vector<std::shared_ptr<Phase>> phases{
      std::make_shared<Phase>(
          create_parameter_manager(items[0]),
          create_parameter_constraints<Scalar>(first->get_state(), 2, 1)),
      std::make_shared<Phase>(
          create_parameter_manager(items[1]),
          create_parameter_constraints<Scalar>(last->get_state(), 1, 2))};
  Problem problem{VectorXs::LinSpaced(4, Scalar(-0.3), Scalar(0.3)),
                  std::vector<Models>{{first, second}, {last}}, terminal,
                  phases};
  const std::vector<VectorXs> us{VectorXs::Constant(2, Scalar(0.1)),
                                 VectorXs::Constant(2, Scalar(-0.2)),
                                 VectorXs::Constant(1, Scalar(0.3))};
  const std::array<VectorXs, 2> ps = phase_parameters<Scalar>();
};

template <typename Scalar>
struct ObservationFixture {
  using Problem = crocoddyl::ObservationProblemTpl<Scalar>;
  using Phase = typename Problem::ParameterPhaseModel;
  using Params = CountingDynamicsParamsTpl<Scalar>;
  using Models =
      std::vector<std::shared_ptr<typename Problem::ObserverModelAbstract>>;
  using VectorXs = typename Problem::VectorXs;

  const std::shared_ptr<crocoddyl::StateAbstractTpl<Scalar>> state =
      std::make_shared<crocoddyl::StateVectorTpl<Scalar>>(4);
  const std::array<std::shared_ptr<Params>, 2> items{
      std::make_shared<Params>(state, 1), std::make_shared<Params>(state, 2)};
  const std::vector<std::shared_ptr<Phase>> phases{
      std::make_shared<Phase>(
          create_parameter_manager(items[0]),
          create_parameter_constraints<Scalar>(state, state->get_ndx(), 1)),
      std::make_shared<Phase>(
          create_parameter_manager(items[1]),
          create_parameter_constraints<Scalar>(state, state->get_ndx(), 2))};
  const std::shared_ptr<crocoddyl::DiscretizedObserverModelTpl<Scalar>> first =
      create_observer(state, 1);
  const std::shared_ptr<crocoddyl::DiscretizedObserverModelTpl<Scalar>> second =
      create_observer(state, 1);
  const std::shared_ptr<crocoddyl::DiscretizedObserverModelTpl<Scalar>> last =
      create_observer(state, 2);
  const std::shared_ptr<crocoddyl::DiscretizedObserverModelTpl<Scalar>>
      terminal = create_observer(state, 2);
  const std::vector<VectorXs> tau{VectorXs::Constant(1, Scalar(0.1)),
                                  VectorXs::Constant(1, Scalar(0.2)),
                                  VectorXs::Constant(1, Scalar(0.3))};
  Problem problem{VectorXs::LinSpaced(4, Scalar(-0.2), Scalar(0.2)), tau,
                  std::vector<Models>{{first, second}, {last}}, terminal,
                  phases};
  const std::vector<VectorXs> us{
      VectorXs::LinSpaced(4, Scalar(0.1), Scalar(0.4)),
      VectorXs::LinSpaced(4, Scalar(-0.4), Scalar(-0.1)),
      VectorXs::LinSpaced(4, Scalar(0.5), Scalar(0.8))};
  const std::array<VectorXs, 2> ps = phase_parameters<Scalar>();
};

template <typename Fixture>
void update_parameters(Fixture& fixture) {
  for (std::size_t i = 0; i < fixture.ps.size(); ++i) {
    fixture.problem.update_p(fixture.ps[i], i);
  }
}

template <typename Fixture>
void test_constructor() {
  using Problem = typename Fixture::Problem;
  Fixture fixture;
  const auto& problem = fixture.problem;
  const crocoddyl::ProblemAbstractTpl<typename Problem::Scalar>& base = problem;
  BOOST_CHECK_EQUAL(base.get_T(), 3u);
  BOOST_CHECK_EQUAL(base.get_n_phases(), 2u);
  BOOST_CHECK(problem.get_phase_idxs() == std::vector<std::size_t>({0, 2}));
  BOOST_CHECK(problem.get_phase_edxs() == std::vector<std::size_t>({2, 3}));
  BOOST_CHECK(problem.get_paramsModel() == fixture.phases);
  BOOST_CHECK(problem.has_parameter_constraints());

  for (std::size_t i = 0; i < 2; ++i) {
    const auto start = problem.get_phase_idxs()[i];
    const auto size = problem.get_phase_edxs()[i] - start;
    const auto models = problem.get_runningPhaseModels(i);
    const auto datas = base.get_runningPhaseDatas(i);
    BOOST_REQUIRE_EQUAL(models.size(), size);
    BOOST_REQUIRE_EQUAL(datas.size(), size);
    for (std::size_t t = 0; t < size; ++t) {
      BOOST_CHECK(models[t] == problem.get_runningModels()[start + t]);
      BOOST_CHECK(datas[t] == problem.get_runningDatas()[start + t]);
    }
  }
  BOOST_CHECK_THROW(problem.get_runningPhaseModels(2), Exception);
  BOOST_CHECK_THROW(base.get_runningPhaseDatas(2), Exception);
}

template <typename Fixture>
void test_update_p() {
  Fixture fixture;
  auto& problem = fixture.problem;
  const auto& datas = problem.get_paramsData();
  BOOST_REQUIRE_EQUAL(datas.size(), fixture.ps.size());
  const auto first_updates = fixture.items[0]->update_calls;
  const auto last_updates = fixture.items[1]->update_calls;
  update_parameters(fixture);
  BOOST_CHECK_EQUAL(fixture.items[0]->update_calls, first_updates + 1u);
  BOOST_CHECK_EQUAL(fixture.items[1]->update_calls, last_updates + 1u);
  for (std::size_t i = 0; i < fixture.ps.size(); ++i) {
    const auto& params = datas[i]->params;
    BOOST_CHECK(params->params->p.isApprox(fixture.ps[i]));
    BOOST_CHECK(params->parameter_data == params.get());
    BOOST_CHECK(datas[i]->constraints->shared == params.get());
  }
  BOOST_CHECK_THROW(problem.update_p(fixture.ps[0], 2), Exception);
}

template <typename Fixture>
void test_calc() {
  using Scalar = typename Fixture::Problem::Scalar;
  using VectorXs = typename Fixture::VectorXs;
  Fixture fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
  const Scalar cost = problem.calc(xs, fixture.us);
  Scalar expected = Scalar(0);
  for (const auto& data : problem.get_runningDatas()) {
    expected += data->cost;
  }
  expected += problem.get_terminalData()->cost;
  BOOST_CHECK(std::isfinite(static_cast<double>(cost)));
  BOOST_CHECK_CLOSE_FRACTION(
      cost, expected, Scalar(4) * std::numeric_limits<Scalar>::epsilon());
  BOOST_CHECK_THROW(problem.calc(std::vector<VectorXs>(3), fixture.us),
                    Exception);
}

template <typename Fixture>
void test_calcDiff() {
  Fixture fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
  const auto cost = problem.calc(xs, fixture.us);
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, fixture.us), cost);
  BOOST_CHECK_EQUAL(problem.get_runningDatas()[0]->Fp.cols(), 1);
  BOOST_CHECK_EQUAL(problem.get_runningDatas()[2]->Fp.cols(), 2);
  BOOST_CHECK_EQUAL(problem.get_terminalData()->Fp.cols(), 2);
}

template <typename Fixture>
void test_rollout() {
  using VectorXs = typename Fixture::VectorXs;
  Fixture fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
  BOOST_REQUIRE_EQUAL(xs.size(), fixture.us.size() + 1);
  BOOST_CHECK(xs.front().isApprox(problem.get_x0()));
  for (std::size_t t = 0; t < fixture.us.size(); ++t) {
    BOOST_CHECK(xs[t + 1].isApprox(problem.get_runningDatas()[t]->xnext));
  }
  BOOST_CHECK_THROW(problem.rollout_us(std::vector<VectorXs>(2)), Exception);
}

template <typename Fixture>
void test_no_allocation() {
  Fixture fixture;
  auto& problem = fixture.problem;
  problem.set_nthreads(1);
  update_parameters(fixture);
  auto xs = problem.rollout_us(fixture.us);
  problem.calc(xs, fixture.us);
  problem.calcDiff(xs, fixture.us);
  const bool malloc_was_allowed = Eigen::internal::is_malloc_allowed();
  Eigen::internal::set_is_malloc_allowed(false);
  try {
    for (std::size_t i = 0; i < 100; ++i) {
      update_parameters(fixture);
      problem.calc(xs, fixture.us);
      problem.calcDiff(xs, fixture.us);
      problem.rollout(fixture.us, xs);
    }
  } catch (...) {
    Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
    throw;
  }
  Eigen::internal::set_is_malloc_allowed(malloc_was_allowed);
}

template <typename Fixture>
void check_phase_constraints(const Fixture& fixture) {
  const auto& problem = fixture.problem;
  for (std::size_t i = 0; i < fixture.ps.size(); ++i) {
    const auto& u = fixture.us[problem.get_phase_idxs()[i]];
    const auto& p = fixture.ps[i];
    const auto& constraints = problem.get_paramsData()[i]->constraints;
    BOOST_CHECK(constraints->h.head(u.size()).isApprox(u));
    BOOST_CHECK(constraints->h.tail(p.size()).isApprox(p));
    BOOST_CHECK(constraints->Hu.topRows(u.size()).isIdentity());
    BOOST_CHECK(constraints->Hp.bottomRows(p.size()).isIdentity());
  }
}

template <typename Scalar>
void test_shooting_phase_data() {
  using Data = crocoddyl::ActionDataLQRTpl<Scalar>;
  ShootingFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto& phases = problem.get_paramsData();
  for (std::size_t i = 0; i < phases.size(); ++i) {
    for (const auto& node : problem.get_runningPhaseDatas(i)) {
      const auto data = std::dynamic_pointer_cast<Data>(node);
      BOOST_REQUIRE(data != nullptr);
      BOOST_CHECK(data->params == phases[i]->params);
    }
  }
  const auto terminal =
      std::dynamic_pointer_cast<Data>(problem.get_terminalData());
  BOOST_REQUIRE(terminal != nullptr);
  BOOST_CHECK(terminal->params == phases.back()->params);

  const auto xs = problem.rollout_us(fixture.us);
  for (std::size_t i = 0; i < phases.size(); ++i) {
    const auto t = problem.get_phase_idxs()[i];
    fixture.phases[i]->calc(phases[i], xs[t], fixture.us[t]);
    fixture.phases[i]->calcDiff(phases[i], xs[t], fixture.us[t]);
  }
  check_phase_constraints(fixture);
}

template <typename Scalar>
void test_shooting_rejects_model_mutations() {
  ShootingFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  const auto models = problem.get_runningModels();
  const auto datas = problem.get_runningDatas();
  const auto terminal = problem.get_terminalData();
  const auto params = problem.get_paramsData();
  const auto requires_reconstruction = [](const Exception& e) {
    return std::string(e.what()).find("must be reconstructed") !=
           std::string::npos;
  };

  BOOST_CHECK_EXCEPTION(problem.circularAppend(fixture.first, datas[0]),
                        Exception, requires_reconstruction);
  BOOST_CHECK_EXCEPTION(problem.circularAppend(fixture.first), Exception,
                        requires_reconstruction);
  BOOST_CHECK_EXCEPTION(problem.updateNode(0, fixture.first, datas[0]),
                        Exception, requires_reconstruction);
  BOOST_CHECK_EXCEPTION(problem.updateModel(0, fixture.first), Exception,
                        requires_reconstruction);
  BOOST_CHECK_EXCEPTION(problem.set_runningModels(models), Exception,
                        requires_reconstruction);
  BOOST_CHECK_EXCEPTION(problem.set_terminalModel(fixture.terminal), Exception,
                        requires_reconstruction);

  BOOST_CHECK(problem.get_runningModels() == models);
  BOOST_CHECK(problem.get_runningDatas() == datas);
  BOOST_CHECK(problem.get_terminalModel() == fixture.terminal);
  BOOST_CHECK(problem.get_terminalData() == terminal);
  BOOST_CHECK(problem.get_paramsModel() == fixture.phases);
  BOOST_CHECK(problem.get_paramsData() == params);
  BOOST_CHECK(problem.get_phase_idxs() == std::vector<std::size_t>({0, 2}));
  BOOST_CHECK(problem.get_phase_edxs() == std::vector<std::size_t>({2, 3}));
  const typename ShootingFixture<Scalar>::VectorXs x0 =
      problem.get_x0().array() + Scalar(0.1);
  problem.set_x0(x0);
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
  BOOST_CHECK(xs.front().isApprox(x0));
  const auto cost = problem.calc(xs, fixture.us);
  BOOST_CHECK(std::isfinite(static_cast<double>(cost)));
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, fixture.us), cost);
}

template <typename Scalar>
void test_shooting_copy_and_cast() {
  using Problem = typename ShootingFixture<Scalar>::Problem;
  using OtherScalar =
      typename std::conditional<std::is_same<Scalar, double>::value, float,
                                double>::type;
  ShootingFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
  const auto cost = problem.calc(xs, fixture.us);

  Problem copied(problem);
  BOOST_CHECK(copied.get_runningDatas() == problem.get_runningDatas());
  BOOST_CHECK(copied.get_paramsData() == problem.get_paramsData());
  BOOST_CHECK_EQUAL(copied.calc(xs, fixture.us), cost);

  const auto casted = problem.template cast<OtherScalar>();
  BOOST_CHECK_EQUAL(casted.get_n_phases(), problem.get_n_phases());
  BOOST_CHECK(casted.get_phase_idxs() == problem.get_phase_idxs());
  BOOST_CHECK(casted.get_phase_edxs() == problem.get_phase_edxs());
  BOOST_CHECK(casted.has_parameter_constraints());
  for (std::size_t i = 0; i < fixture.ps.size(); ++i) {
    BOOST_CHECK(casted.get_paramsData()[i]->params->params->p.isApprox(
        fixture.ps[i].template cast<OtherScalar>()));
  }
}

template <typename Scalar>
void test_shooting_invalid_phase() {
  using Fixture = ShootingFixture<Scalar>;
  using Problem = typename Fixture::Problem;
  using Action = typename Fixture::Action;
  using Models = typename Fixture::Models;
  using Phase = typename Fixture::Phase;
  Fixture fixture;
  const auto& x0 = fixture.problem.get_x0();
  const auto& model = fixture.first;
  const auto& phase = fixture.phases[0];
  BOOST_CHECK_THROW(Problem(x0, std::vector<Models>{}, model, {}), Exception);
  BOOST_CHECK_THROW(Problem(x0, std::vector<Models>{{}}, model, {phase}),
                    Exception);
  BOOST_CHECK_THROW(Problem(x0, Models{nullptr}, model, phase), Exception);
  BOOST_CHECK_THROW(Problem(x0, Models{model}, nullptr, phase), Exception);
  BOOST_CHECK_THROW(Problem(x0, Models{model}, model, std::shared_ptr<Phase>()),
                    Exception);
  const auto wrong_np = std::make_shared<Action>(4, 2, 2, 1, 1);
  BOOST_CHECK_THROW(Problem(x0, Models{wrong_np}, wrong_np, phase), Exception);
  const auto wrong_nu =
      create_parameter_constraints<Scalar>(model->get_state(), 1, 1);
  const auto wrong_phase = std::make_shared<Phase>(
      create_parameter_manager(fixture.items[0]), wrong_nu);
  BOOST_CHECK_THROW(Problem(x0, Models{model}, model, wrong_phase), Exception);
}

template <typename Scalar>
void test_shooting_stale_parameter_layout() {
  using Fixture = ShootingFixture<Scalar>;
  using Problem = typename Fixture::Problem;
  using Action = typename Fixture::Action;
  using Models = typename Fixture::Models;
  using Params = typename Fixture::Params;
  using Phase = typename Fixture::Phase;
  using VectorXs = typename Fixture::VectorXs;

  const auto model = std::make_shared<Action>(4, 2, 1, 0, 0);
  const auto& state = model->get_state();
  const auto params =
      create_parameter_manager(std::make_shared<Params>(state, 1));
  params->addParam("inactive", std::make_shared<Params>(state, 1), false);
  const auto phase = std::make_shared<Phase>(params);
  const VectorXs x0 = state->zero();
  Problem stale(x0, Models{model}, model, phase);
  params->changeParamStatus("inactive", true);
  const VectorXs p = VectorXs::Zero(2);
  BOOST_CHECK_THROW(stale.update_p(p), Exception);

  const auto resized = std::make_shared<Action>(4, 2, 2, 0, 0);
  Problem rebuilt(x0, Models{resized}, resized,
                  std::make_shared<Phase>(params));
  rebuilt.update_p(p);
  BOOST_CHECK_EQUAL(rebuilt.get_paramsData()[0]->params->params->p.size(), 2);
}

template <typename Scalar>
void test_observation_phase_data() {
  using Data = crocoddyl::DiscretizedObserverDataTpl<Scalar>;
  ObservationFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto& phases = problem.get_paramsData();
  for (std::size_t i = 0; i < phases.size(); ++i) {
    for (const auto& node : problem.get_runningPhaseDatas(i)) {
      const auto data = std::dynamic_pointer_cast<Data>(node);
      BOOST_REQUIRE(data != nullptr);
      BOOST_CHECK(data->dynamics->shared == phases[i]->params.get());
    }
  }
  const auto terminal =
      std::dynamic_pointer_cast<Data>(problem.get_terminalData());
  BOOST_REQUIRE(terminal != nullptr);
  BOOST_CHECK(terminal->dynamics->shared == phases.back()->params.get());

  const auto xs = problem.rollout_us(fixture.us);
  const auto cost = problem.calc(xs, fixture.us);
  BOOST_CHECK_GT(cost, Scalar(0));
  BOOST_CHECK_GT(xs[1][0], problem.get_x0()[0]);
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, fixture.us), cost);
  BOOST_CHECK(problem.get_runningDatas()[0]->Fu.isZero());
  BOOST_CHECK(problem.get_runningDatas()[0]->Fp.col(0).isOnes());
  BOOST_CHECK(problem.get_runningDatas()[2]->Fp.col(0).isOnes());
  BOOST_CHECK(problem.get_runningDatas()[2]->Fp.col(1).isConstant(Scalar(2)));
  check_phase_constraints(fixture);
}

template <typename Scalar>
void test_observation_update_tau() {
  using VectorXs = typename ObservationFixture<Scalar>::VectorXs;
  ObservationFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  BOOST_CHECK(fixture.first->get_tau_meas().isApprox(fixture.tau[0]));
  BOOST_CHECK(fixture.second->get_tau_meas().isApprox(fixture.tau[1]));
  BOOST_CHECK(fixture.last->get_tau_meas().isApprox(fixture.tau[2]));

  const VectorXs tau = VectorXs::Constant(1, Scalar(0.7));
  problem.update_tau(1, tau);
  BOOST_CHECK(fixture.second->get_tau_meas().isApprox(tau));
  const std::vector<VectorXs> all_tau(3, VectorXs::Constant(1, Scalar(-0.1)));
  problem.update_us(all_tau);
  BOOST_CHECK(fixture.first->get_tau_meas().isApprox(all_tau[0]));
  BOOST_CHECK(fixture.second->get_tau_meas().isApprox(all_tau[1]));
  BOOST_CHECK(fixture.last->get_tau_meas().isApprox(all_tau[2]));

  BOOST_CHECK_THROW(problem.update_tau(3, tau), Exception);
  BOOST_CHECK_THROW(problem.update_tau(0, VectorXs::Zero(2)), Exception);
  BOOST_CHECK_THROW(problem.update_us(std::vector<VectorXs>(2)), Exception);
}

template <typename Scalar>
void test_observation_threads_and_copy() {
  using Problem = typename ObservationFixture<Scalar>::Problem;
  ObservationFixture<Scalar> fixture;
  auto& problem = fixture.problem;
  update_parameters(fixture);
  const auto xs = problem.rollout_us(fixture.us);
#ifdef CROCODDYL_WITH_MULTITHREADING
  BOOST_CHECK_EQUAL(problem.get_nthreads(), CROCODDYL_WITH_NTHREADS);
  problem.set_nthreads(1);
  const auto serial_cost = problem.calc(xs, fixture.us);
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, fixture.us), serial_cost);
  problem.set_nthreads(2);
  BOOST_CHECK_EQUAL(problem.get_nthreads(), 2);
  BOOST_CHECK_EQUAL(problem.calc(xs, fixture.us), serial_cost);
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, fixture.us), serial_cost);
  problem.set_nthreads(0);
  BOOST_CHECK_EQUAL(problem.get_nthreads(), CROCODDYL_WITH_NTHREADS);
  problem.set_nthreads(2);
#else
  problem.set_nthreads(2);
  BOOST_CHECK_EQUAL(problem.get_nthreads(), 1);
#endif

  problem.set_is_updated(true);
  Problem copied(problem);
  BOOST_CHECK_EQUAL(copied.get_nthreads(), problem.get_nthreads());
  BOOST_CHECK(copied.is_updated());
  BOOST_CHECK(problem.is_updated());
  BOOST_CHECK(copied.get_runningDatas() == problem.get_runningDatas());
  BOOST_CHECK(copied.get_paramsData() == problem.get_paramsData());
  BOOST_CHECK(copied.get_phase_idxs() == problem.get_phase_idxs());
#ifdef CROCODDYL_WITH_MULTITHREADING
  copied.set_nthreads(1);
  BOOST_CHECK_EQUAL(problem.get_nthreads(), 2);
#endif
  BOOST_CHECK_EQUAL(copied.calc(xs, fixture.us), problem.calc(xs, fixture.us));
}

template <typename Scalar>
void test_observation_without_parameters() {
  using Problem = typename ObservationFixture<Scalar>::Problem;
  using Models = typename ObservationFixture<Scalar>::Models;
  using VectorXs = typename Problem::VectorXs;
  const std::shared_ptr<crocoddyl::StateAbstractTpl<Scalar>> state =
      std::make_shared<crocoddyl::StateVectorTpl<Scalar>>(4);
  const auto observer = create_observer(state, 0);
  const auto terminal = create_observer(state, 0);
  const std::vector<VectorXs> tau{VectorXs::Constant(1, Scalar(0.4))};
  Problem problem(state->zero(), tau, Models{observer}, terminal);
  BOOST_CHECK_EQUAL(problem.get_n_phases(), 0u);
  BOOST_CHECK(problem.get_paramsModel().empty());
  BOOST_CHECK(problem.get_paramsData().empty());
  BOOST_CHECK(problem.get_phase_idxs().empty());
  BOOST_CHECK(problem.get_phase_edxs().empty());
  BOOST_CHECK(!problem.has_parameter_constraints());
  const std::vector<VectorXs> ws{
      VectorXs::LinSpaced(4, Scalar(-0.1), Scalar(0.2))};
  const auto xs = problem.rollout_us(ws);
  const auto cost = problem.calc(xs, ws);
  BOOST_CHECK_EQUAL(problem.calcDiff(xs, ws), cost);
  BOOST_CHECK_THROW(problem.update_p(VectorXs(), 0), Exception);
}

template <typename Scalar>
void test_observation_invalid_phase() {
  using Fixture = ObservationFixture<Scalar>;
  using Problem = typename Fixture::Problem;
  using Models = typename Fixture::Models;
  using Phase = typename Fixture::Phase;
  using VectorXs = typename Fixture::VectorXs;
  Fixture fixture;
  const auto& x0 = fixture.problem.get_x0();
  const auto& observer = fixture.first;
  const auto& phase = fixture.phases[0];
  const std::vector<VectorXs> tau{fixture.tau[0]};
  BOOST_CHECK_THROW(Problem(x0, tau, std::vector<Models>{}, observer, {}),
                    Exception);
  BOOST_CHECK_THROW(Problem(x0, {}, Models{observer}, observer, phase),
                    Exception);
  BOOST_CHECK_THROW(
      Problem(VectorXs::Zero(3), tau, Models{observer}, observer, phase),
      Exception);
  BOOST_CHECK_THROW(Problem(x0, tau, Models{nullptr}, observer, phase),
                    Exception);
  BOOST_CHECK_THROW(Problem(x0, tau, Models{observer}, nullptr, phase),
                    Exception);
  BOOST_CHECK_THROW(Problem(x0, tau, Models{fixture.last}, fixture.last, phase),
                    Exception);
  const auto wrong_nu =
      create_parameter_constraints<Scalar>(fixture.state, 1, 1);
  const auto wrong_phase = std::make_shared<Phase>(
      create_parameter_manager(fixture.items[0]), wrong_nu);
  BOOST_CHECK_THROW(Problem(x0, tau, Models{observer}, observer, wrong_phase),
                    Exception);
}

template <typename Fixture>
void register_common_tests(test_suite& ts) {
  ts.add(BOOST_TEST_CASE_NAME(&test_constructor<Fixture>, "test_constructor"));
  ts.add(BOOST_TEST_CASE_NAME(&test_update_p<Fixture>, "test_update_p"));
  ts.add(BOOST_TEST_CASE_NAME(&test_calc<Fixture>, "test_calc"));
  ts.add(BOOST_TEST_CASE_NAME(&test_calcDiff<Fixture>, "test_calcDiff"));
  ts.add(BOOST_TEST_CASE_NAME(&test_rollout<Fixture>, "test_rollout"));
  ts.add(
      BOOST_TEST_CASE_NAME(&test_no_allocation<Fixture>, "test_no_allocation"));
}

template <typename Scalar>
void register_shooting_tests(const std::string& name) {
  test_suite* ts = BOOST_TEST_SUITE(name);
  register_common_tests<ShootingFixture<Scalar>>(*ts);
  ts->add(BOOST_TEST_CASE(&test_shooting_phase_data<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_shooting_rejects_model_mutations<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_shooting_copy_and_cast<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_shooting_invalid_phase<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_shooting_stale_parameter_layout<Scalar>));
  framework::master_test_suite().add(ts);
}

template <typename Scalar>
void register_observation_tests(const std::string& name) {
  test_suite* ts = BOOST_TEST_SUITE(name);
  register_common_tests<ObservationFixture<Scalar>>(*ts);
  ts->add(BOOST_TEST_CASE(&test_observation_phase_data<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_observation_update_tau<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_observation_threads_and_copy<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_observation_without_parameters<Scalar>));
  ts->add(BOOST_TEST_CASE(&test_observation_invalid_phase<Scalar>));
  framework::master_test_suite().add(ts);
}

}  // namespace

bool init_function() {
  register_shooting_tests<double>("test_ShootingProblem_double");
  register_shooting_tests<float>("test_ShootingProblem_float");
  register_observation_tests<double>("test_ObservationProblem_double");
  register_observation_tests<float>("test_ObservationProblem_float");
  return true;
}

int main(int argc, char** argv) {
  return ::boost::unit_test::unit_test_main(&init_function, argc, argv);
}
