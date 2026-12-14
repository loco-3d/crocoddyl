///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2025, University of Edinburgh, IRI: CSIC-UPC,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

namespace crocoddyl {

template <typename Scalar>
SquashingModelAbstractTpl<Scalar>::SquashingModelAbstractTpl(
    const std::size_t ns)
    : ns_(ns) {
  if (ns_ == 0) {
    throw_pretty("Invalid argument: " << "ns cannot be zero");
  }
}

template <typename Scalar>
std::shared_ptr<
    typename SquashingModelAbstractTpl<Scalar>::SquashingDataAbstract>
SquashingModelAbstractTpl<Scalar>::createData() {
  return std::allocate_shared<SquashingDataAbstract>(
      Eigen::aligned_allocator<SquashingDataAbstract>(), this);
}

template <typename Scalar>
void SquashingModelAbstractTpl<Scalar>::print(std::ostream& os) const {
  os << boost::core::demangle(typeid(*this).name());
}

template <typename Scalar>
std::size_t SquashingModelAbstractTpl<Scalar>::get_ns() const {
  return ns_;
}

template <typename Scalar>
const typename SquashingModelAbstractTpl<Scalar>::VectorXs&
SquashingModelAbstractTpl<Scalar>::get_s_lb() const {
  return s_lb_;
}

template <typename Scalar>
const typename SquashingModelAbstractTpl<Scalar>::VectorXs&
SquashingModelAbstractTpl<Scalar>::get_s_ub() const {
  return s_ub_;
}

template <typename Scalar>
void SquashingModelAbstractTpl<Scalar>::set_s_lb(const VectorXs& s_lb) {
  s_lb_ = s_lb;
}

template <typename Scalar>
void SquashingModelAbstractTpl<Scalar>::set_s_ub(const VectorXs& s_ub) {
  s_ub_ = s_ub;
}

template <typename Scalar>
SquashingModelAbstractTpl<Scalar>::SquashingModelAbstractTpl() : ns_(0) {}

template <typename _Scalar>
template <template <typename Scalar> class Model>
SquashingDataAbstractTpl<_Scalar>::SquashingDataAbstractTpl(
    Model<Scalar>* const model)
    : u(model->get_ns()), du_ds(model->get_ns(), model->get_ns()) {
  u.setZero();
  du_ds.setZero();
}

template <typename Scalar>
SquashingDataAbstractTpl<Scalar>::SquashingDataAbstractTpl() {}

template <class Scalar>
std::ostream& operator<<(std::ostream& os,
                         const SquashingModelAbstractTpl<Scalar>& model) {
  model.print(os);
  return os;
}

}  // namespace crocoddyl
