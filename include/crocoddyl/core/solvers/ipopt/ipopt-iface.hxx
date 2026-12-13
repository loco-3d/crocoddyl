///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2022-2026, IRI: CSIC-UPC, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#include "crocoddyl/core/integ-action-base.hpp"
#include "crocoddyl/core/integ-observer-base.hpp"
#include "crocoddyl/core/integrator/discretized.hpp"
#include "crocoddyl/core/observer/discretized.hpp"

namespace crocoddyl {

template <typename Scalar>
IpoptInterfaceTpl<Scalar>::IpoptInterfaceTpl(
    const std::shared_ptr<ProblemAbstract>& problem, bool fix_initial_state)
    : problem_(problem), fix_initial_state_(fix_initial_state), cost_(0) {
  if (!problem_) {
    throw_pretty("Invalid argument: problem is null");
  }
  resizeData();
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::resizeData() {
  evaluation_ = Evaluation::None;
  const std::size_t T = problem_->get_T();
  const std::size_t nx = problem_->get_nx();
  const std::size_t ndx = problem_->get_ndx();
  const auto& phase_models = problem_->get_paramsModel();
  const auto& starts = problem_->get_phase_idxs();
  const auto& ends = problem_->get_phase_edxs();

  xs_.resize(T + 1);
  us_.resize(T);
  datas_.resize(T + 1);
  nodes_.resize(T + 1);
  phases_.resize(phase_models.size());
  nvar_ = 0;
  nconst_ = ndx * (T + static_cast<std::size_t>(fix_initial_state_));
  for (std::size_t t = 0; t <= T; ++t) {
    const auto& model = nodeModel(t);
    const std::size_t nu = t == T ? 0 : model->get_nu();
    const std::size_t ng = t == T ? model->get_ng_T() : model->get_ng();
    const std::size_t nh = t == T ? model->get_nh_T() : model->get_nh();
    nodes_[t] = {nvar_, nu, phases_.size(), {nconst_, ng, nh}};
    nvar_ += ndx + nu;
    nconst_ += ng + nh;
    if (xs_[t].size() != static_cast<Eigen::Index>(nx)) {
      xs_[t] = model->get_state()->zero();
    }
    if (t < T && us_[t].size() != static_cast<Eigen::Index>(nu)) {
      us_[t].setZero(nu);
    }
    if (datas_[t]) {
      datas_[t]->resize(nx, ndx, nu);
    } else {
      datas_[t] = createData(nx, ndx, nu);
    }
  }

  for (std::size_t i = 0; i < phases_.size(); ++i) {
    const auto& manager = phase_models[i]->get_constraints();
    const std::size_t np = phase_models[i]->get_np();
    const std::size_t ng = manager ? manager->get_ng() : 0;
    const std::size_t nh = manager ? manager->get_nh() : 0;
    phases_[i] = {nvar_, np, starts[i], {nconst_, ng, nh}};
    nvar_ += np;
    nconst_ += ng + nh;
    for (std::size_t t = starts[i]; t < ends[i]; ++t) {
      nodes_[t].phase = i;
    }
  }
  if (!phases_.empty()) {
    nodes_.back().phase = phases_.size() - 1;
  }

  set_ps({});
  nnz_jac_ = writeConstraintJacobian(nullptr, nullptr, nullptr);
  const auto max_index =
      static_cast<std::size_t>(std::numeric_limits<Ipopt::Index>::max());
  if (nvar_ > max_index || nconst_ > max_index || nnz_jac_ > max_index) {
    throw_pretty("Invalid argument: the NLP exceeds IPOPT's index range");
  }
  evaluated_x_.resize(nvar_);
}

template <typename Scalar>
const std::shared_ptr<typename IpoptInterfaceTpl<Scalar>::ActionModelAbstract>&
IpoptInterfaceTpl<Scalar>::nodeModel(std::size_t t) const {
  return t == problem_->get_T() ? problem_->get_terminalModel()
                                : problem_->get_runningModels()[t];
}

template <typename Scalar>
const std::shared_ptr<typename IpoptInterfaceTpl<Scalar>::ActionDataAbstract>&
IpoptInterfaceTpl<Scalar>::nodeData(std::size_t t) const {
  return t == problem_->get_T() ? problem_->get_terminalData()
                                : problem_->get_runningDatas()[t];
}

template <typename Scalar>
const typename IpoptInterfaceTpl<Scalar>::ConstraintModelManager*
IpoptInterfaceTpl<Scalar>::terminalConstraintManager() const {
  // Running action bounds can start with dynamics inequalities. Terminal
  // inequalities in these wrappers come from the terminal constraint manager.
  const auto* model = problem_->get_terminalModel().get();
  if (const auto* action =
          dynamic_cast<const IntegratedActionModelAbstractTpl<Scalar>*>(
              model)) {
    return action->get_constraints().get();
  }
  if (const auto* action =
          dynamic_cast<const DiscretizedActionModelTpl<Scalar>*>(model)) {
    return action->get_constraints().get();
  }
  if (const auto* observer =
          dynamic_cast<const IntegratedObserverModelAbstractTpl<Scalar>*>(
              model)) {
    return observer->get_constraints().get();
  }
  if (const auto* observer =
          dynamic_cast<const DiscretizedObserverModelTpl<Scalar>*>(model)) {
    return observer->get_constraints().get();
  }
  return nullptr;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::hasObjectiveHessian() const {
  // Retain the original objective Hessian for the unparameterized dynamics
  // transcription. General constraints only expose first derivatives.
  return phases_.empty() &&
         nconst_ == problem_->get_ndx() *
                        (problem_->get_T() +
                         static_cast<std::size_t>(fix_initial_state_));
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::get_nlp_info(Ipopt::Index& n, Ipopt::Index& m,
                                             Ipopt::Index& nnz_jac_g,
                                             Ipopt::Index& nnz_h_lag,
                                             IndexStyleEnum& index_style) {
  n = static_cast<Ipopt::Index>(nvar_);
  m = static_cast<Ipopt::Index>(nconst_);
  nnz_jac_g = static_cast<Ipopt::Index>(nnz_jac_);
  std::size_t nnz_hess = 0;
  if (hasObjectiveHessian()) {
    const std::size_t ndx = problem_->get_ndx();
    for (const auto& node : nodes_) {
      const std::size_t width = ndx + node.nu;
      nnz_hess += width * (width + 1) / 2;
    }
  }
  if (nnz_hess >
      static_cast<std::size_t>(std::numeric_limits<Ipopt::Index>::max())) {
    return false;
  }
  nnz_h_lag = static_cast<Ipopt::Index>(nnz_hess);
  index_style = Ipopt::TNLP::C_STYLE;
  return true;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::get_bounds_info(
    Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u, Ipopt::Index m,
    Ipopt::Number* g_l, Ipopt::Number* g_u) {
  if (n != static_cast<Ipopt::Index>(nvar_) ||
      m != static_cast<Ipopt::Index>(nconst_)) {
    return false;
  }
  Eigen::Map<VectorXs> lower_x(x_l, n), upper_x(x_u, n);
  Eigen::Map<VectorXs> lower_g(g_l, m), upper_g(g_u, m);
  lower_x.setConstant(std::numeric_limits<Scalar>::lowest());
  upper_x.setConstant(std::numeric_limits<Scalar>::max());
  lower_g.setZero();
  upper_g.setZero();

  const auto setBounds = [&](const ConstraintLayout& layout, const VectorXs& lb,
                             const VectorXs& ub) {
    lower_g.segment(layout.row, layout.ng) = lb.head(layout.ng);
    upper_g.segment(layout.row, layout.ng) = ub.head(layout.ng);
  };

  restoreParameters();
  const std::size_t T = problem_->get_T();
  const std::size_t ndx = problem_->get_ndx();
  for (std::size_t t = 0; t <= T; ++t) {
    const auto& model = nodeModel(t);
    const auto& node = nodes_[t];
    if (node.nu) {
      lower_x.segment(node.offset + ndx, node.nu) = model->get_u_lb();
      upper_x.segment(node.offset + ndx, node.nu) = model->get_u_ub();
    }
    if (node.constraints.ng == 0) continue;

    // Constraint managers assemble their bounds during calc(). Read each
    // action's bounds immediately because a model can be shared across nodes.
    if (t == T) {
      model->calc(nodeData(t), xs_[t]);
      if (const auto* manager = terminalConstraintManager()) {
        setBounds(node.constraints, manager->get_lb(), manager->get_ub());
        continue;
      }
    } else {
      model->calc(nodeData(t), xs_[t], us_[t]);
    }
    setBounds(node.constraints, model->get_g_lb(), model->get_g_ub());
  }

  const auto& phase_models = problem_->get_paramsModel();
  const auto& phase_datas = problem_->get_paramsData();
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    const auto& phase = phases_[i];
    if (phase.constraints.ng == 0) continue;
    phase_models[i]->calc(phase_datas[i], xs_[phase.start], us_[phase.start]);
    const auto& manager = phase_models[i]->get_constraints();
    setBounds(phase.constraints, manager->get_lb(), manager->get_ub());
  }
  return true;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::get_starting_point(
    Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z,
    Ipopt::Number* /*z_L*/, Ipopt::Number* /*z_U*/, Ipopt::Index m,
    bool init_lambda, Ipopt::Number* /*lambda*/) {
  if (n != static_cast<Ipopt::Index>(nvar_) ||
      m != static_cast<Ipopt::Index>(nconst_) || !init_x || init_z ||
      init_lambda) {
    return false;
  }
  Eigen::Map<VectorXs> start(x, n);
  start.setZero();
  const std::size_t ndx = problem_->get_ndx();
  for (std::size_t t = 0; t < us_.size(); ++t) {
    const auto& node = nodes_[t];
    start.segment(node.offset + ndx, node.nu) = us_[t];
  }
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    start.segment(phases_[i].offset, phases_[i].np) = ps_[i];
  }
  return true;
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::evaluate(const Ipopt::Number* x, bool new_x,
                                         bool derivatives) {
  const Eigen::Map<const VectorXs> variables(x, nvar_);
  // Compare with our last evaluation as well as IPOPT's new_x hint.
  const bool refresh_values = new_x || evaluation_ == Evaluation::None ||
                              (variables.array() != evaluated_x_.array()).any();
  if (!refresh_values &&
      (!derivatives || evaluation_ == Evaluation::Derivatives)) {
    return;
  }
  // Publish the cache state only after all requested evaluations succeed.
  evaluation_ = Evaluation::None;
  if (refresh_values) {
    for (std::size_t i = 0; i < phases_.size(); ++i) {
      const auto& phase = phases_[i];
      problem_->update_p(variables.segment(phase.offset, phase.np), i);
    }
  }

  const std::size_t T = problem_->get_T();
  const std::size_t ndx = problem_->get_ndx();
  const auto evaluateNode = [&](std::size_t t) {
    const auto& model = nodeModel(t);
    const auto& data = nodeData(t);
    const auto& node = nodes_[t];
    auto& scratch = *datas_[t];
    const auto dx = variables.segment(node.offset, ndx);
    const auto& state = model->get_state();
    if (refresh_values) state->integrate(xs_[t], dx, scratch.x);
    if (t < T) {
      if (refresh_values) {
        scratch.u = variables.segment(node.offset + ndx, node.nu);
        model->calc(data, scratch.x, scratch.u);
      }
      if (derivatives) model->calcDiff(data, scratch.x, scratch.u);
    } else {
      if (refresh_values) model->calc(data, scratch.x);
      if (derivatives) model->calcDiff(data, scratch.x);
    }
    if (derivatives) {
      state->Jintegrate(xs_[t], dx, scratch.Jint_dx, scratch.Jint_dx, second,
                        setto);
    }
  };
  // Parameter phases and constraint managers can share mutable model data.
  const std::size_t nthreads =
      hasObjectiveHessian() ? problem_->get_nthreads() : 1;
  parallelFor(0, T, nthreads, evaluateNode);
  evaluateNode(T);

  const auto& phase_models = problem_->get_paramsModel();
  const auto& phase_datas = problem_->get_paramsData();
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    const auto& phase = phases_[i];
    if (phase.constraints.ng + phase.constraints.nh == 0) continue;
    const auto& scratch = *datas_[phase.start];
    if (refresh_values) {
      phase_models[i]->calc(phase_datas[i], scratch.x, scratch.u);
    }
    if (derivatives) {
      phase_models[i]->calcDiff(phase_datas[i], scratch.x, scratch.u);
    }
  }
  if (refresh_values) evaluated_x_ = variables;
  evaluation_ = derivatives ? Evaluation::Derivatives : Evaluation::Values;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::eval_f(Ipopt::Index n, const Ipopt::Number* x,
                                       bool new_x, Ipopt::Number& obj_value) {
  if (n != static_cast<Ipopt::Index>(nvar_)) return false;
  evaluate(x, new_x, false);
  obj_value = 0;
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    obj_value += nodeData(t)->cost;
  }
  return true;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::eval_grad_f(Ipopt::Index n,
                                            const Ipopt::Number* x, bool new_x,
                                            Ipopt::Number* grad_f) {
  if (n != static_cast<Ipopt::Index>(nvar_)) return false;
  evaluate(x, new_x, true);
  Eigen::Map<VectorXs> grad(grad_f, n);
  grad.setZero();
  const std::size_t ndx = problem_->get_ndx();
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    const auto& node = nodes_[t];
    const auto& data = nodeData(t);
    grad.segment(node.offset, ndx).noalias() =
        datas_[t]->Jint_dx.transpose() * data->Lx;
    if (node.nu) {
      grad.segment(node.offset + ndx, node.nu) = data->Lu;
    }
    if (node.phase < phases_.size()) {
      const auto& phase = phases_[node.phase];
      grad.segment(phase.offset, phase.np) += data->Lp;
    }
  }
  return true;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::eval_g(Ipopt::Index n, const Ipopt::Number* x,
                                       bool new_x, Ipopt::Index m,
                                       Ipopt::Number* g) {
  if (n != static_cast<Ipopt::Index>(nvar_) ||
      m != static_cast<Ipopt::Index>(nconst_)) {
    return false;
  }
  evaluate(x, new_x, false);
  Eigen::Map<VectorXs> constraints(g, m);
  const std::size_t T = problem_->get_T();
  const std::size_t ndx = problem_->get_ndx();
  for (std::size_t t = 0; t < T; ++t) {
    nodeModel(t)->get_state()->diff(nodeData(t)->xnext, datas_[t + 1]->x,
                                    constraints.segment(t * ndx, ndx));
  }
  if (fix_initial_state_) {
    nodeModel(0)->get_state()->diff(datas_[0]->x, problem_->get_x0(),
                                    constraints.segment(T * ndx, ndx));
  }
  const auto write = [&](const ConstraintLayout& layout, const auto& data) {
    constraints.segment(layout.row, layout.ng) = data.g.head(layout.ng);
    constraints.segment(layout.row + layout.ng, layout.nh) =
        data.h.head(layout.nh);
  };
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    write(nodes_[t].constraints, *nodeData(t));
  }
  const auto& phase_datas = problem_->get_paramsData();
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    const auto& data = phase_datas[i]->constraints;
    if (data) write(phases_[i].constraints, *data);
  }
  return true;
}

template <typename Scalar>
std::size_t IpoptInterfaceTpl<Scalar>::writeConstraintJacobian(
    Ipopt::Index* iRow, Ipopt::Index* jCol, Ipopt::Number* values) {
  const std::size_t T = problem_->get_T();
  const std::size_t ndx = problem_->get_ndx();
  std::size_t index = 0;
  // Use the same block traversal for the count, sparsity and numeric values.
  const auto write = [&](std::size_t row, std::size_t col, std::size_t rows,
                         std::size_t cols, const auto& expression) {
    if (rows == 0 || cols == 0) return;
    if (values) {
      Eigen::Map<MatrixXsRowMajor>(values + index, rows, cols).noalias() =
          expression();
    } else if (iRow) {
      for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
          iRow[index + i * cols + j] = static_cast<Ipopt::Index>(row + i);
          jCol[index + i * cols + j] = static_cast<Ipopt::Index>(col + j);
        }
      }
    }
    index += rows * cols;
  };

  for (std::size_t t = 0; t < T; ++t) {
    const auto& node = nodes_[t];
    const auto& next = nodes_[t + 1];
    const auto& data = *nodeData(t);
    auto& scratch = *datas_[t];
    if (values) {
      nodeModel(t)->get_state()->Jdiff(data.xnext, datas_[t + 1]->x,
                                       scratch.Jdiff_x, scratch.Jdiff_xnext,
                                       both);
      scratch.FxJint_dx.noalias() = data.Fx * scratch.Jint_dx;
    }
    const std::size_t row = t * ndx;
    write(row, node.offset, ndx, ndx,
          [&] { return scratch.Jdiff_x * scratch.FxJint_dx; });
    write(row, node.offset + ndx, ndx, node.nu,
          [&] { return scratch.Jdiff_x * data.Fu; });
    write(row, next.offset, ndx, ndx,
          [&] { return scratch.Jdiff_xnext * datas_[t + 1]->Jint_dx; });
    if (node.phase < phases_.size()) {
      const auto& phase = phases_[node.phase];
      write(row, phase.offset, ndx, phase.np,
            [&] { return scratch.Jdiff_x * data.Fp; });
    }
  }

  if (fix_initial_state_) {
    auto& scratch = *datas_[0];
    if (values) {
      nodeModel(0)->get_state()->Jdiff(scratch.x, problem_->get_x0(),
                                       scratch.Jdiff_x, scratch.Jdiff_xnext,
                                       first);
    }
    write(T * ndx, nodes_[0].offset, ndx, ndx,
          [&] { return scratch.Jdiff_x * scratch.Jint_dx; });
  }

  const auto writeNodeConstraints = [&](const ConstraintLayout& layout,
                                        std::size_t t, const auto& data) {
    const auto& node = nodes_[t];
    const auto& Jint = datas_[t]->Jint_dx;
    const auto writeGroup = [&](std::size_t row, std::size_t count,
                                const auto& Jx, const auto& Ju,
                                const auto& Jp) {
      write(row, node.offset, count, ndx,
            [&] { return Jx.topRows(count) * Jint; });
      write(row, node.offset + ndx, count, node.nu,
            [&] { return Ju.topRows(count); });
      if (node.phase < phases_.size()) {
        const auto& phase = phases_[node.phase];
        write(row, phase.offset, count, phase.np,
              [&] { return Jp.topRows(count); });
      }
    };
    writeGroup(layout.row, layout.ng, data.Gx, data.Gu, data.Gp);
    writeGroup(layout.row + layout.ng, layout.nh, data.Hx, data.Hu, data.Hp);
  };
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    writeNodeConstraints(nodes_[t].constraints, t, *nodeData(t));
  }
  const auto& phase_datas = problem_->get_paramsData();
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    const auto& data = phase_datas[i]->constraints;
    if (data) {
      writeNodeConstraints(phases_[i].constraints, phases_[i].start, *data);
    }
  }
  return index;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::eval_jac_g(
    Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
    Ipopt::Index nele_jac, Ipopt::Index* iRow, Ipopt::Index* jCol,
    Ipopt::Number* values) {
  if (n != static_cast<Ipopt::Index>(nvar_) ||
      m != static_cast<Ipopt::Index>(nconst_) ||
      nele_jac != static_cast<Ipopt::Index>(nnz_jac_)) {
    return false;
  }
  if (values) evaluate(x, new_x, true);
  return writeConstraintJacobian(iRow, jCol, values) == nnz_jac_;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::eval_h(
    Ipopt::Index n, const Ipopt::Number* x, bool new_x,
    Ipopt::Number obj_factor, Ipopt::Index m, const Ipopt::Number* /*lambda*/,
    bool /*new_lambda*/, Ipopt::Index nele_hess, Ipopt::Index* iRow,
    Ipopt::Index* jCol, Ipopt::Number* values) {
  if (n != static_cast<Ipopt::Index>(nvar_) ||
      m != static_cast<Ipopt::Index>(nconst_) || !hasObjectiveHessian()) {
    return false;
  }
  if (values) evaluate(x, new_x, true);
  const std::size_t ndx = problem_->get_ndx();
  std::size_t index = 0;
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    const auto& node = nodes_[t];
    const auto& data = *nodeData(t);
    auto& scratch = *datas_[t];
    if (values) {
      scratch.Ldxdx.noalias() =
          scratch.Jint_dx.transpose() * data.Lxx * scratch.Jint_dx;
      if (node.nu) {
        scratch.Ldxu.noalias() = scratch.Jint_dx.transpose() * data.Lxu;
      }
    }
    for (std::size_t row = 0; row < ndx + node.nu; ++row) {
      for (std::size_t col = 0; col <= row; ++col, ++index) {
        if (!values) {
          iRow[index] = static_cast<Ipopt::Index>(node.offset + row);
          jCol[index] = static_cast<Ipopt::Index>(node.offset + col);
        } else if (row < ndx) {
          values[index] = obj_factor * scratch.Ldxdx(row, col);
        } else if (col < ndx) {
          values[index] = obj_factor * scratch.Ldxu(col, row - ndx);
        } else {
          values[index] = obj_factor * data.Luu(row - ndx, col - ndx);
        }
      }
    }
  }
  return index == static_cast<std::size_t>(nele_hess);
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::finalize_solution(
    Ipopt::SolverReturn /*status*/, Ipopt::Index n, const Ipopt::Number* x,
    const Ipopt::Number* /*z_L*/, const Ipopt::Number* /*z_U*/,
    Ipopt::Index /*m*/, const Ipopt::Number* /*g*/,
    const Ipopt::Number* /*lambda*/, Ipopt::Number obj_value,
    const Ipopt::IpoptData* /*ip_data*/,
    Ipopt::IpoptCalculatedQuantities* /*ip_cq*/) {
  if (!x || n != static_cast<Ipopt::Index>(nvar_)) return;
  const Eigen::Map<const VectorXs> variables(x, n);
  if (!variables.allFinite()) return;
  evaluate(x, true, false);
  evaluation_ = Evaluation::None;
  for (std::size_t t = 0; t < nodes_.size(); ++t) {
    xs_[t] = datas_[t]->x;
  }
  for (std::size_t t = 0; t < us_.size(); ++t) {
    us_[t] = datas_[t]->u;
  }
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    ps_[i] = variables.segment(phases_[i].offset, phases_[i].np);
  }
  cost_ = obj_value;
}

template <typename Scalar>
bool IpoptInterfaceTpl<Scalar>::intermediate_callback(
    Ipopt::AlgorithmMode /*mode*/, Ipopt::Index /*iter*/,
    Ipopt::Number /*obj_value*/, Ipopt::Number /*inf_pr*/,
    Ipopt::Number /*inf_du*/, Ipopt::Number /*mu*/, Ipopt::Number /*d_norm*/,
    Ipopt::Number /*regularization_size*/, Ipopt::Number /*alpha_du*/,
    Ipopt::Number /*alpha_pr*/, Ipopt::Index /*ls_trials*/,
    const Ipopt::IpoptData* /*ip_data*/,
    Ipopt::IpoptCalculatedQuantities* /*ip_cq*/) {
  return true;
}

template <typename Scalar>
std::shared_ptr<IpoptInterfaceDataTpl<Scalar>>
IpoptInterfaceTpl<Scalar>::createData(const std::size_t nx,
                                      const std::size_t ndx,
                                      const std::size_t nu) {
  return std::allocate_shared<IpoptInterfaceData>(
      Eigen::aligned_allocator<IpoptInterfaceData>(), nx, ndx, nu);
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::set_xs(const std::vector<VectorXs>& xs) {
  evaluation_ = Evaluation::None;
  xs_ = xs;
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::set_us(const std::vector<VectorXs>& us) {
  us_ = us;
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::set_ps(const std::vector<VectorXs>& ps) {
  if (ps.empty()) {
    const auto& phase_datas = problem_->get_paramsData();
    ps_.resize(phases_.size());
    for (std::size_t i = 0; i < phases_.size(); ++i) {
      const auto& p = phase_datas[i]->params->params->p;
      if (p.size() != static_cast<Eigen::Index>(phases_[i].np)) {
        throw_pretty("Invalid argument: the parameter layout changed in phase "
                     << i << "; recreate the problem");
      }
      ps_[i] = p;
    }
    return;
  }
  if (ps.size() != phases_.size()) {
    throw_pretty("Invalid argument: init_ps must contain one vector per phase");
  }
  for (std::size_t i = 0; i < phases_.size(); ++i) {
    if (ps[i].size() != static_cast<Eigen::Index>(phases_[i].np)) {
      throw_pretty("Invalid argument: init_ps[" << i
                                                << "] has wrong dimension");
    }
  }
  ps_ = ps;
}

template <typename Scalar>
void IpoptInterfaceTpl<Scalar>::restoreParameters() {
  evaluation_ = Evaluation::None;
  for (std::size_t i = 0; i < ps_.size(); ++i) {
    problem_->update_p(ps_[i], i);
  }
}

template <typename Scalar>
std::size_t IpoptInterfaceTpl<Scalar>::get_nvar() const {
  return nvar_;
}

template <typename Scalar>
std::size_t IpoptInterfaceTpl<Scalar>::get_nconst() const {
  return nconst_;
}

template <typename Scalar>
const std::vector<typename MathBaseTpl<Scalar>::VectorXs>&
IpoptInterfaceTpl<Scalar>::get_xs() const {
  return xs_;
}

template <typename Scalar>
const std::vector<typename MathBaseTpl<Scalar>::VectorXs>&
IpoptInterfaceTpl<Scalar>::get_us() const {
  return us_;
}

template <typename Scalar>
const std::vector<typename MathBaseTpl<Scalar>::VectorXs>&
IpoptInterfaceTpl<Scalar>::get_ps() const {
  return ps_;
}

template <typename Scalar>
const std::shared_ptr<typename IpoptInterfaceTpl<Scalar>::ProblemAbstract>&
IpoptInterfaceTpl<Scalar>::get_problem() const {
  return problem_;
}

template <typename Scalar>
Scalar IpoptInterfaceTpl<Scalar>::get_cost() const {
  return cost_;
}

}  // namespace crocoddyl
