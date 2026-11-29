///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2026, Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef BINDINGS_PYTHON_CROCODDYL_UTILS_ARRAY_CONVERTER_HPP_
#define BINDINGS_PYTHON_CROCODDYL_UTILS_ARRAY_CONVERTER_HPP_

#include <array>
#include <boost/python/extract.hpp>
#include <boost/python/list.hpp>
#include <boost/python/to_python_converter.hpp>
#include <cstddef>
#include <eigenpy/registration.hpp>
#include <new>

#include "crocoddyl/core/utils/exception.hpp"

namespace crocoddyl {
namespace python {

namespace bp = boost::python;

template <std::size_t Size>
struct StdBoolArrayPythonConverter {
  typedef std::array<bool, Size> Array;

  static void register_converter() {
    // The same array type is used by every scalar module.
    if (eigenpy::check_registration<Array>()) {
      return;
    }
    bp::to_python_converter<Array, StdBoolArrayPythonConverter<Size>, true>();
    bp::converter::registry::push_back(&convertible, &construct,
                                       bp::type_id<Array>());
  }

  static PyObject* convert(const Array& array) {
    bp::list result;
    for (bool value : array) {
      result.append(value);
    }
    return bp::incref(result.ptr());
  }

  static const PyTypeObject* get_pytype() { return &PyList_Type; }

 private:
  static void* convertible(PyObject* object) {
    return (PySequence_Check(object) || PyMapping_Check(object)) ? object
                                                                 : nullptr;
  }

  static void construct(PyObject* object,
                        bp::converter::rvalue_from_python_stage1_data* data) {
    const bp::object values(bp::handle<>(bp::borrowed(object)));
    if (bp::len(values) != static_cast<bp::ssize_t>(Size)) {
      throw_pretty("Invalid argument: expected "
                   << Size << " elements in the boolean array");
    }
    Array array;
    for (std::size_t i = 0; i < Size; ++i) {
      array[i] = bp::extract<bool>(values[static_cast<bp::ssize_t>(i)]);
    }

    typedef bp::converter::rvalue_from_python_storage<Array> Storage;
    void* storage = reinterpret_cast<Storage*>(data)->storage.bytes;
    new (storage) Array(array);
    data->convertible = storage;
  }
};

}  // namespace python
}  // namespace crocoddyl

#endif  // BINDINGS_PYTHON_CROCODDYL_UTILS_ARRAY_CONVERTER_HPP_
