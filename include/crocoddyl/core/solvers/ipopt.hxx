///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2022-2026, IRI: CSIC-UPC, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

typedef Ipopt::Number Scalar;

inline SolverIpopt::SolverIpopt(std::shared_ptr<ProblemAbstract> problem,
                                bool fix_initial_state)
    : SolverAbstract(problem),
      ipopt_iface_(new IpoptInterface(problem, fix_initial_state)),
      ipopt_app_(IpoptApplicationFactory()),
      custom_hessian_approximation_(false) {
  ipopt_app_->Options()->SetNumericValue("tol", th_stop_);
  ipopt_app_->Options()->SetStringValue("mu_strategy", "adaptive");
  ipopt_status_ = ipopt_app_->Initialize();
  if (ipopt_status_ != Ipopt::Solve_Succeeded) {
    std::cerr << "Error during IPOPT initialization!" << std::endl;
  }
}

inline bool SolverIpopt::solve(const std::vector<VectorXs>& init_xs,
                               const std::vector<VectorXs>& init_us,
                               const std::vector<VectorXs>& init_ps,
                               const std::size_t maxiter,
                               const bool is_feasible,
                               const Scalar /*reg_init*/) {
  // Constraint activation can change the NLP without replacing any nodes.
  resizeData();
  setCandidate(init_xs, init_us, is_feasible);
  ipopt_iface_->set_xs(xs_);
  ipopt_iface_->set_us(us_);
  ipopt_iface_->set_ps(init_ps);

  const bool objective_hessian = ipopt_iface_->hasObjectiveHessian();
  const auto options = ipopt_app_->Options();
  if (!custom_hessian_approximation_) {
    options->SetStringValue("hessian_approximation",
                            objective_hessian ? "exact" : "limited-memory");
  } else if (!objective_hessian) {
    std::string approximation;
    options->GetStringValue("hessian_approximation", approximation, "");
    if (approximation != "limited-memory") {
      throw_pretty(
          "IPOPT requires limited-memory Hessians for model "
          "constraints and phase parameters");
    }
  }
  options->SetIntegerValue("max_iter", static_cast<Ipopt::Index>(maxiter));
  try {
    ipopt_status_ = ipopt_app_->OptimizeTNLP(ipopt_iface_);
  } catch (...) {
    ipopt_iface_->restoreParameters();
    throw;
  }
  ipopt_iface_->restoreParameters();
  const bool solved = ipopt_status_ == Ipopt::Solve_Succeeded ||
                      ipopt_status_ == Ipopt::Solved_To_Acceptable_Level;
  setCandidate(ipopt_iface_->get_xs(), ipopt_iface_->get_us(), solved);
  cost_ = ipopt_iface_->get_cost();
  const auto statistics = ipopt_app_->Statistics();
  iter_ = Ipopt::IsValid(statistics) ? statistics->IterationCount() : 0;
  return solved;
}

inline void SolverIpopt::resizeData() {
  SolverAbstract::resizeData();
  ipopt_iface_->resizeData();
}

inline const std::vector<SolverIpopt::VectorXs>& SolverIpopt::get_ps() const {
  return ipopt_iface_->get_ps();
}

inline void SolverIpopt::computeDirection(const bool) {}

inline Scalar SolverIpopt::tryStep(const Scalar) { return Scalar(0.); }

inline Scalar SolverIpopt::stoppingCriteria() { return Scalar(0.); }

inline typename MathBaseTpl<Scalar>::Vector3s
SolverIpopt::expectedImprovement() {
  return DV_;
}

inline void SolverIpopt::setStringIpoptOption(const std::string& tag,
                                              const std::string& value) {
  if (ipopt_app_->Options()->SetStringValue(tag, value) &&
      tag == "hessian_approximation") {
    custom_hessian_approximation_ = true;
  }
}

inline void SolverIpopt::setNumericIpoptOption(const std::string& tag,
                                               Ipopt::Number value) {
  ipopt_app_->Options()->SetNumericValue(tag, value);
}

inline void SolverIpopt::set_th_stop(const Scalar th_stop) {
  if (th_stop <= Scalar(0.)) {
    throw_pretty("Invalid argument: " << "th_stop value has to higher than 0.");
  }
  th_stop_ = th_stop;
  ipopt_app_->Options()->SetNumericValue("tol", th_stop_);
}

}  // namespace crocoddyl
