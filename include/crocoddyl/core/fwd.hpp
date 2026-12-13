///////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (C) 2019-2026, LAAS-CNRS, University of Edinburgh,
//                          Heriot-Watt University
// Copyright note valid unless otherwise stated in individual files.
// All rights reserved.
///////////////////////////////////////////////////////////////////////////////

#ifndef CROCODDYL_CORE_FWD_HPP_
#define CROCODDYL_CORE_FWD_HPP_

#include "crocoddyl/core/pch.hpp"

namespace crocoddyl {

inline bool& enableMultithreading() {
  static bool enable = true;
  return enable;
}

/**
 * @brief Call `f(i)` for each `i` in `[begin, end)`, using `nthreads` threads
 *
 * The iterations are distributed among `nthreads` OpenMP threads when
 * multithreading is enabled. With a single thread, the loop runs serially
 * without opening an OpenMP parallel region. Indeed, libgomp allocates a new
 * thread team every time it enters a parallel region with one thread (even
 * with a false `if` clause), and this allocation should be avoided in
 * real-time applications.
 *
 * @param[in] begin     First index
 * @param[in] end       Index after the last one
 * @param[in] nthreads  Number of threads
 * @param[in] f         Function called with each index
 */
template <typename Function>
inline void parallelFor(const std::size_t begin, const std::size_t end,
                        const std::size_t nthreads, const Function& f) {
#ifdef CROCODDYL_WITH_MULTITHREADING
  if (nthreads > 1) {
#pragma omp parallel for num_threads(nthreads)
    for (std::size_t i = begin; i < end; ++i) {
      f(i);
    }
    return;
  }
#else
  (void)nthreads;
#endif
  for (std::size_t i = begin; i < end; ++i) {
    f(i);
  }
}

enum AssignmentOp { setto, addto, rmfrom };

inline bool is_a_AssignmentOp(AssignmentOp op) {
  return (op == setto || op == addto || op == rmfrom);
}

// solver and problem
template <typename Scalar>
class ProblemAbstractTpl;

template <typename Scalar>
class ShootingProblemTpl;

template <typename Scalar>
class ObservationProblemTpl;

template <typename Scalar>
class SolverAbstractTpl;

template <typename Scalar>
class SolverFDDPTpl;

template <typename Scalar>
class SolverIntroTpl;

#ifdef CROCODDYL_WITH_ODYN
template <typename Scalar>
class SolverOdynSQPTpl;
#endif

template <typename Scalar>
class SolverBoxFDDPTpl;

template <typename Scalar>
class SolverKKTTpl;

template <typename Scalar>
class BoxQPTpl;

template <typename Scalar>
struct BoxQPSolutionTpl;

#ifdef CROCODDYL_WITH_IPOPT
class SolverIpopt;

template <typename Scalar>
class IpoptInterfaceTpl;

template <typename Scalar>
struct IpoptInterfaceDataTpl;
#endif

template <typename Scalar>
class CallbackAbstractTpl;

template <typename Scalar>
class CallbackVerboseTpl;

// action
template <typename Scalar>
class ActionModelAbstractTpl;

template <typename Scalar>
struct ActionDataAbstractTpl;

// observer
template <typename Scalar>
class ObserverModelAbstractTpl;
template <typename Scalar>
struct ObserverDataAbstractTpl;

template <typename Scalar>
class ActionModelUnicycleTpl;
template <typename Scalar>
struct ActionDataUnicycleTpl;

template <typename Scalar>
class ActionModelLQRTpl;
template <typename Scalar>
struct ActionDataLQRTpl;
template <typename Scalar>
class LQRParamsTpl;

// dynamics
template <typename Scalar>
class DynamicsModelAbstractTpl;
template <typename Scalar>
struct DynamicsDataAbstractTpl;

// differential action
template <typename Scalar>
class DifferentialActionModelAbstractTpl;
template <typename Scalar>
struct DifferentialActionDataAbstractTpl;

template <typename Scalar>
class DifferentialActionModelLQRTpl;
template <typename Scalar>
struct DifferentialActionDataLQRTpl;

// integrated action
template <typename Scalar>
class IntegratorTimeTpl;

template <typename Scalar>
class IntegratedActionModelAbstractTpl;
template <typename Scalar>
struct IntegratedActionDataAbstractTpl;

// integrated observer
template <typename Scalar>
class IntegratedObserverModelAbstractTpl;
template <typename Scalar>
struct IntegratedObserverDataAbstractTpl;
template <typename Scalar>
class IntegratedObserverModelEulerTpl;
template <typename Scalar>
struct IntegratedObserverDataEulerTpl;
template <typename Scalar>
class IntegratedObserverModelRKTpl;
template <typename Scalar>
struct IntegratedObserverDataRKTpl;
template <typename Scalar>
class DiscretizedObserverModelTpl;
template <typename Scalar>
struct DiscretizedObserverDataTpl;

template <typename Scalar>
class IntegratedActionModelEulerTpl;
template <typename Scalar>
struct IntegratedActionDataEulerTpl;

template <typename Scalar>
class IntegratedActionModelRKTpl;
template <typename Scalar>
struct IntegratedActionDataRKTpl;

template <typename Scalar>
class DiscretizedActionModelTpl;

template <typename Scalar>
struct DiscretizedActionDataTpl;

// residual
template <typename Scalar>
class ResidualModelAbstractTpl;
template <typename Scalar>
struct ResidualDataAbstractTpl;

// task
template <typename Scalar>
class TaskModelAbstractTpl;
template <typename Scalar>
struct TaskDataAbstractTpl;

template <typename Scalar>
class GuidanceModelAbstractTpl;
template <typename Scalar>
struct GuidanceDataAbstractTpl;
template <typename Scalar>
class GuidanceModelLinearTpl;
template <typename Scalar>
class GuidanceModelSmoothSaturationTpl;
template <typename Scalar>
struct GuidanceDataSmoothSaturationTpl;
template <typename Scalar>
class GuidanceModelComponentwiseSaturationTpl;
template <typename Scalar>
struct GuidanceDataComponentwiseSaturationTpl;

// activation
template <typename Scalar>
struct ActivationBoundsTpl;
template <typename Scalar>
class ActivationModelQuadraticBarrierTpl;
template <typename Scalar>
struct ActivationDataQuadraticBarrierTpl;

template <typename Scalar>
class ActivationModelWeightedQuadraticBarrierTpl;

template <typename Scalar>
class ActivationModelQuadTpl;

template <typename Scalar>
class ActivationModelQuadFlatExpTpl;
template <typename Scalar>
struct ActivationDataQuadFlatExpTpl;

template <typename Scalar>
class ActivationModelQuadFlatLogTpl;
template <typename Scalar>
struct ActivationDataQuadFlatLogTpl;

template <typename Scalar>
class ActivationModelWeightedQuadTpl;
template <typename Scalar>
struct ActivationDataWeightedQuadTpl;

template <typename Scalar>
class ActivationModelSmooth1NormTpl;
template <typename Scalar>
struct ActivationDataSmooth1NormTpl;

template <typename Scalar>
class ActivationModelWeightedSmooth1NormTpl;
template <typename Scalar>
struct ActivationDataWeightedSmooth1NormTpl;

template <typename Scalar>
class ActivationModelSmooth2NormTpl;
template <typename Scalar>
struct ActivationDataSmooth2NormTpl;

template <typename Scalar>
class ActivationModel2NormBarrierTpl;
template <typename Scalar>
struct ActivationData2NormBarrierTpl;

template <typename Scalar>
class ActivationModelAbstractTpl;
template <typename Scalar>
struct ActivationDataAbstractTpl;

// state
template <typename Scalar>
class StateAbstractTpl;

template <typename Scalar>
class StateVectorTpl;

// control
template <typename Scalar>
class ControlParametrizationModelAbstractTpl;
template <typename Scalar>
struct ControlParametrizationDataAbstractTpl;

template <typename Scalar>
class ControlParametrizationModelPolyZeroTpl;

template <typename Scalar>
class ControlParametrizationModelPolyOneTpl;
template <typename Scalar>
struct ControlParametrizationDataPolyOneTpl;

template <typename Scalar>
class ControlParametrizationModelPolyTwoRKTpl;
template <typename Scalar>
struct ControlParametrizationDataPolyTwoRKTpl;

// actuation
template <typename Scalar>
class ActuationModelAbstractTpl;
template <typename Scalar>
struct ActuationDataAbstractTpl;

template <typename Scalar>
class ActuationSquashingModelTpl;
template <typename Scalar>
struct ActuationSquashingDataTpl;

// squashing
template <typename Scalar>
class SquashingModelAbstractTpl;
template <typename Scalar>
struct SquashingDataAbstractTpl;

template <typename Scalar>
class SquashingModelSmoothSatTpl;

// joint
template <typename Scalar>
struct JointDataAbstractTpl;

// data collector
template <typename Scalar>
struct DataCollectorAbstractTpl;

template <typename Scalar>
struct DataCollectorObserverTpl;

// parameters
class ParamsModelBase;

template <typename Scalar>
class ParamsAbstractTpl;

template <typename Scalar>
class ActionModelParamsAbstractTpl;

template <typename Scalar>
class DynamicsParamsAbstractTpl;

template <typename Scalar>
struct ParameterItemTpl;

template <typename Scalar>
class ParameterManagerTpl;

template <typename Scalar>
struct ParameterDataManagerTpl;

template <typename Scalar>
class ParameterPhaseModelTpl;

template <typename Scalar>
struct ParameterPhaseDataTpl;

template <typename Scalar>
struct ParamsDataAbstractTpl;

template <typename Scalar>
struct ActionModelParamsDataAbstractTpl;

template <typename Scalar>
struct DynamicsParamsDataAbstractTpl;

template <typename Scalar>
class IntegratorTimeoptParamsTpl;

template <typename Scalar>
struct IntegratorTimeoptParamsDataTpl;

template <typename Scalar>
struct DataCollectorParamsTpl;

template <typename Scalar>
struct DataCollectorActuationTpl;

template <typename Scalar>
struct DataCollectorActuationParamsTpl;

template <typename Scalar>
struct DataCollectorJointTpl;

template <typename Scalar>
struct DataCollectorJointParamsTpl;

template <typename Scalar>
struct DataCollectorJointActuationTpl;

template <typename Scalar>
struct DataCollectorJointActuationParamsTpl;

// residual
template <typename Scalar>
class ResidualModelControlTpl;
template <typename Scalar>
struct ResidualDataControlTpl;

template <typename Scalar>
class ResidualModelJointEffortTpl;
template <typename Scalar>
struct ResidualDataJointEffortTpl;

template <typename Scalar>
class ResidualModelJointAccelerationTpl;
template <typename Scalar>
struct ResidualDataJointAccelerationTpl;

template <typename Scalar>
class ResidualModelTaskFirstOrderTpl;
template <typename Scalar>
struct ResidualDataTaskFirstOrderTpl;

template <typename Scalar>
class ResidualModelTaskSecondOrderTpl;
template <typename Scalar>
struct ResidualDataTaskSecondOrderTpl;

template <typename Scalar>
class ResidualModelParametersTpl;

// cost
template <typename Scalar>
class CostModelAbstractTpl;
template <typename Scalar>
struct CostDataAbstractTpl;

template <typename Scalar>
struct CostItemTpl;
template <typename Scalar>
class CostModelSumTpl;
template <typename Scalar>
struct CostDataSumTpl;

template <typename Scalar>
class CostModelResidualTpl;
template <typename Scalar>
struct CostDataResidualTpl;

// constraint
template <typename Scalar>
class ConstraintModelAbstractTpl;
template <typename Scalar>
struct ConstraintDataAbstractTpl;

template <typename Scalar>
struct ConstraintItemTpl;
template <typename Scalar>
class ConstraintModelManagerTpl;
template <typename Scalar>
struct ConstraintDataManagerTpl;

template <typename Scalar>
class ConstraintModelResidualTpl;
template <typename Scalar>
struct ConstraintDataResidualTpl;

// Numdiff
template <typename Scalar>
class ActionModelNumDiffTpl;
template <typename Scalar>
struct ActionDataNumDiffTpl;

template <typename Scalar>
class DynamicsModelNumDiffTpl;
template <typename Scalar>
struct DynamicsDataNumDiffTpl;

template <typename Scalar>
class DifferentialActionModelNumDiffTpl;
template <typename Scalar>
struct DifferentialActionDataNumDiffTpl;

template <typename Scalar>
class ActuationModelNumDiffTpl;
template <typename Scalar>
struct ActuationDataNumDiffTpl;

template <typename Scalar>
class ObserverModelNumDiffTpl;
template <typename Scalar>
struct ObserverDataNumDiffTpl;

template <typename Scalar>
class ActivationModelNumDiffTpl;
template <typename Scalar>
struct ActivationDataNumDiffTpl;

template <typename Scalar>
class ResidualModelNumDiffTpl;
template <typename Scalar>
struct ResidualDataNumDiffTpl;

template <typename Scalar>
class ConstraintModelNumDiffTpl;
template <typename Scalar>
struct ConstraintDataNumDiffTpl;

template <typename Scalar>
class StateNumDiffTpl;

template <typename Scalar>
class ControlParametrizationModelNumDiffTpl;
template <typename Scalar>
struct ControlParametrizationDataNumDiffTpl;

template <typename Scalar>
class ActionModelCodeGenTpl;

template <typename Scalar>
struct ActionDataCodeGenTpl;

template <typename Scalar>
class ObserverModelCodeGenTpl;

template <typename Scalar>
struct ObserverDataCodeGenTpl;

/********************Template Instantiation*************/
typedef ProblemAbstractTpl<double> ProblemAbstract;
typedef ShootingProblemTpl<double> ShootingProblem;
typedef ObservationProblemTpl<double> ObservationProblem;
typedef SolverAbstractTpl<double> SolverAbstract;
typedef SolverFDDPTpl<double> SolverFDDP;
typedef SolverIntroTpl<double> SolverIntro;
#ifdef CROCODDYL_WITH_ODYN
typedef SolverOdynSQPTpl<double> SolverOdynSQP;
#endif
typedef SolverBoxFDDPTpl<double> SolverBoxFDDP;
typedef SolverKKTTpl<double> SolverKKT;
typedef BoxQPTpl<double> BoxQP;
typedef BoxQPSolutionTpl<double> BoxQPSolution;
typedef CallbackAbstractTpl<double> CallbackAbstract;
typedef CallbackVerboseTpl<double> CallbackVerbose;

#ifdef CROCODDYL_WITH_IPOPT
typedef IpoptInterfaceTpl<double> IpoptInterface;
typedef IpoptInterfaceDataTpl<double> IpoptInterfaceData;
#endif

typedef ActionModelAbstractTpl<double> ActionModelAbstract;
typedef ActionDataAbstractTpl<double> ActionDataAbstract;
typedef ObserverModelAbstractTpl<double> ObserverModelAbstract;
typedef ObserverDataAbstractTpl<double> ObserverDataAbstract;
typedef ActionModelUnicycleTpl<double> ActionModelUnicycle;
typedef ActionDataUnicycleTpl<double> ActionDataUnicycle;
typedef ActionModelLQRTpl<double> ActionModelLQR;
typedef ActionDataLQRTpl<double> ActionDataLQR;
typedef LQRParamsTpl<double> LQRParams;

typedef DynamicsModelAbstractTpl<double> DynamicsModelAbstract;
typedef DynamicsDataAbstractTpl<double> DynamicsDataAbstract;

typedef DifferentialActionModelAbstractTpl<double>
    DifferentialActionModelAbstract;
typedef DifferentialActionDataAbstractTpl<double>
    DifferentialActionDataAbstract;
typedef DifferentialActionModelLQRTpl<double> DifferentialActionModelLQR;
typedef DifferentialActionDataLQRTpl<double> DifferentialActionDataLQR;

typedef IntegratorTimeTpl<double> IntegratorTime;
typedef IntegratedActionModelAbstractTpl<double> IntegratedActionModelAbstract;
typedef IntegratedActionDataAbstractTpl<double> IntegratedActionDataAbstract;
typedef IntegratedObserverModelAbstractTpl<double>
    IntegratedObserverModelAbstract;
typedef IntegratedObserverDataAbstractTpl<double>
    IntegratedObserverDataAbstract;
typedef IntegratedObserverModelEulerTpl<double> IntegratedObserverModelEuler;
typedef IntegratedObserverDataEulerTpl<double> IntegratedObserverDataEuler;
typedef IntegratedObserverModelRKTpl<double> IntegratedObserverModelRK;
typedef IntegratedObserverDataRKTpl<double> IntegratedObserverDataRK;
typedef DiscretizedObserverModelTpl<double> DiscretizedObserverModel;
typedef DiscretizedObserverDataTpl<double> DiscretizedObserverData;
typedef IntegratedActionModelEulerTpl<double> IntegratedActionModelEuler;
typedef IntegratedActionDataEulerTpl<double> IntegratedActionDataEuler;
typedef IntegratedActionModelRKTpl<double> IntegratedActionModelRK;
typedef IntegratedActionDataRKTpl<double> IntegratedActionDataRK;
typedef DiscretizedActionModelTpl<double> DiscretizedActionModel;
typedef DiscretizedActionDataTpl<double> DiscretizedActionData;

typedef ResidualModelAbstractTpl<double> ResidualModelAbstract;
typedef ResidualDataAbstractTpl<double> ResidualDataAbstract;
typedef ResidualModelControlTpl<double> ResidualModelControl;
typedef ResidualDataControlTpl<double> ResidualDataControl;
typedef ResidualModelJointEffortTpl<double> ResidualModelJointEffort;
typedef ResidualDataJointEffortTpl<double> ResidualDataJointEffort;
typedef ResidualModelJointAccelerationTpl<double>
    ResidualModelJointAcceleration;
typedef ResidualModelParametersTpl<double> ResidualModelParameters;
typedef ResidualDataJointAccelerationTpl<double> ResidualDataJointAcceleration;
typedef ResidualModelTaskFirstOrderTpl<double> ResidualModelTaskFirstOrder;
typedef ResidualDataTaskFirstOrderTpl<double> ResidualDataTaskFirstOrder;
typedef ResidualModelTaskSecondOrderTpl<double> ResidualModelTaskSecondOrder;
typedef ResidualDataTaskSecondOrderTpl<double> ResidualDataTaskSecondOrder;

typedef TaskModelAbstractTpl<double> TaskModelAbstract;
typedef TaskDataAbstractTpl<double> TaskDataAbstract;

typedef GuidanceModelAbstractTpl<double> GuidanceModelAbstract;
typedef GuidanceDataAbstractTpl<double> GuidanceDataAbstract;
typedef GuidanceModelLinearTpl<double> GuidanceModelLinear;
typedef GuidanceModelSmoothSaturationTpl<double> GuidanceModelSmoothSaturation;
typedef GuidanceDataSmoothSaturationTpl<double> GuidanceDataSmoothSaturation;
typedef GuidanceModelComponentwiseSaturationTpl<double>
    GuidanceModelComponentwiseSaturation;
typedef GuidanceDataComponentwiseSaturationTpl<double>
    GuidanceDataComponentwiseSaturation;

typedef ActivationDataQuadraticBarrierTpl<double>
    ActivationDataQuadraticBarrier;
typedef ActivationModelQuadraticBarrierTpl<double>
    ActivationModelQuadraticBarrier;
typedef ActivationBoundsTpl<double> ActivationBounds;
typedef ActivationModelWeightedQuadraticBarrierTpl<double>
    ActivationModelWeightedQuadraticBarrier;
typedef ActivationModelQuadTpl<double> ActivationModelQuad;
typedef ActivationModelQuadFlatExpTpl<double> ActivationModelQuadFlatExp;
typedef ActivationDataQuadFlatExpTpl<double> ActivationDataQuadFlatExp;
typedef ActivationModelQuadFlatLogTpl<double> ActivationModelQuadFlatLog;
typedef ActivationDataQuadFlatLogTpl<double> ActivationDataQuadFlatLog;
typedef ActivationModelWeightedQuadTpl<double> ActivationModelWeightedQuad;
typedef ActivationDataWeightedQuadTpl<double> ActivationDataWeightedQuad;
DEPRECATED(
    "Use ActivationModelSmooth1Norm",
    typedef ActivationModelSmooth1NormTpl<double> ActivationModelSmoothAbs;)
DEPRECATED(
    "Use ActivationDataSmooth1Norm",
    typedef ActivationDataSmooth1NormTpl<double> ActivationDataSmoothAbs;)
typedef ActivationModelSmooth1NormTpl<double> ActivationModelSmooth1Norm;
typedef ActivationDataSmooth1NormTpl<double> ActivationDataSmooth1Norm;
typedef ActivationModelWeightedSmooth1NormTpl<double>
    ActivationModelWeightedSmooth1Norm;
typedef ActivationDataWeightedSmooth1NormTpl<double>
    ActivationDataWeightedSmooth1Norm;
typedef ActivationModelSmooth2NormTpl<double> ActivationModelSmooth2Norm;
typedef ActivationDataSmooth2NormTpl<double> ActivationDataSmooth2Norm;
typedef ActivationModel2NormBarrierTpl<double> ActivationModel2NormBarrier;
typedef ActivationData2NormBarrierTpl<double> ActivationData2NormBarrier;
typedef ActivationModelAbstractTpl<double> ActivationModelAbstract;
typedef ActivationDataAbstractTpl<double> ActivationDataAbstract;

typedef StateAbstractTpl<double> StateAbstract;
typedef StateVectorTpl<double> StateVector;

typedef ControlParametrizationModelAbstractTpl<double>
    ControlParametrizationModelAbstract;
typedef ControlParametrizationDataAbstractTpl<double>
    ControlParametrizationDataAbstract;
typedef ControlParametrizationModelPolyZeroTpl<double>
    ControlParametrizationModelPolyZero;
typedef ControlParametrizationModelPolyOneTpl<double>
    ControlParametrizationModelPolyOne;
typedef ControlParametrizationDataPolyOneTpl<double>
    ControlParametrizationDataPolyOne;
typedef ControlParametrizationModelPolyTwoRKTpl<double>
    ControlParametrizationModelPolyTwoRK;
typedef ControlParametrizationDataPolyTwoRKTpl<double>
    ControlParametrizationDataPolyTwoRK;

typedef ActuationDataAbstractTpl<double> ActuationDataAbstract;
typedef ActuationModelAbstractTpl<double> ActuationModelAbstract;
typedef ActuationSquashingDataTpl<double> ActuationSquashingData;
typedef ActuationSquashingModelTpl<double> ActuationSquashingModel;

typedef SquashingDataAbstractTpl<double> SquashingDataAbstract;
typedef SquashingModelAbstractTpl<double> SquashingModelAbstract;
typedef SquashingModelSmoothSatTpl<double> SquashingModelSmoothSat;

typedef JointDataAbstractTpl<double> JointDataAbstract;

typedef DataCollectorAbstractTpl<double> DataCollectorAbstract;
typedef DataCollectorObserverTpl<double> DataCollectorObserver;
typedef ParamsAbstractTpl<double> ParamsAbstract;
typedef ActionModelParamsAbstractTpl<double> ActionModelParamsAbstract;
typedef DynamicsParamsAbstractTpl<double> DynamicsParamsAbstract;
typedef ParameterItemTpl<double> ParameterItem;
typedef ParameterManagerTpl<double> ParameterManager;
typedef ParameterDataManagerTpl<double> ParameterDataManager;
typedef ParameterPhaseModelTpl<double> ParameterPhaseModel;
typedef ParameterPhaseDataTpl<double> ParameterPhaseData;
typedef ParamsDataAbstractTpl<double> ParamsDataAbstract;
typedef ActionModelParamsDataAbstractTpl<double> ActionModelParamsDataAbstract;
typedef DynamicsParamsDataAbstractTpl<double> DynamicsParamsDataAbstract;
typedef IntegratorTimeoptParamsTpl<double> IntegratorTimeoptParams;
typedef IntegratorTimeoptParamsDataTpl<double> IntegratorTimeoptParamsData;
typedef DataCollectorParamsTpl<double> DataCollectorParams;
typedef DataCollectorActuationTpl<double> DataCollectorActuation;
typedef DataCollectorActuationParamsTpl<double> DataCollectorActuationParams;
typedef DataCollectorJointTpl<double> DataCollectorJoint;
typedef DataCollectorJointParamsTpl<double> DataCollectorJointParams;
typedef DataCollectorJointActuationTpl<double> DataCollectorJointActuation;
typedef DataCollectorJointActuationParamsTpl<double>
    DataCollectorJointActuationParams;

typedef CostModelAbstractTpl<double> CostModelAbstract;
typedef CostDataAbstractTpl<double> CostDataAbstract;
typedef CostItemTpl<double> CostItem;
typedef CostModelSumTpl<double> CostModelSum;
typedef CostDataSumTpl<double> CostDataSum;
typedef CostModelResidualTpl<double> CostModelResidual;
typedef CostDataResidualTpl<double> CostDataResidual;

typedef ConstraintModelAbstractTpl<double> ConstraintModelAbstract;
typedef ConstraintDataAbstractTpl<double> ConstraintDataAbstract;
typedef ConstraintItemTpl<double> ConstraintItem;
typedef ConstraintModelManagerTpl<double> ConstraintModelManager;
typedef ConstraintDataManagerTpl<double> ConstraintDataManager;
typedef ConstraintModelResidualTpl<double> ConstraintModelResidual;
typedef ConstraintDataResidualTpl<double> ConstraintDataResidual;

typedef ActionModelNumDiffTpl<double> ActionModelNumDiff;
typedef ActionDataNumDiffTpl<double> ActionDataNumDiff;
typedef DynamicsModelNumDiffTpl<double> DynamicsModelNumDiff;
typedef DynamicsDataNumDiffTpl<double> DynamicsDataNumDiff;
typedef ControlParametrizationModelNumDiffTpl<double>
    ControlParametrizationModelNumDiff;
typedef ControlParametrizationDataNumDiffTpl<double>
    ControlParametrizationDataNumDiff;
typedef DifferentialActionModelNumDiffTpl<double>
    DifferentialActionModelNumDiff;
typedef ActuationModelNumDiffTpl<double> ActuationModelNumDiff;
typedef ActuationDataNumDiffTpl<double> ActuationDataNumDiff;
typedef ObserverModelNumDiffTpl<double> ObserverModelNumDiff;
typedef ObserverDataNumDiffTpl<double> ObserverDataNumDiff;
typedef DifferentialActionDataNumDiffTpl<double> DifferentialActionDataNumDiff;
typedef ActivationModelNumDiffTpl<double> ActivationModelNumDiff;
typedef ActivationDataNumDiffTpl<double> ActivationDataNumDiff;
typedef ResidualModelNumDiffTpl<double> ResidualModelNumDiff;
typedef ResidualDataNumDiffTpl<double> ResidualDataNumDiff;
typedef ConstraintModelNumDiffTpl<double> ConstraintModelNumDiff;
typedef ConstraintDataNumDiffTpl<double> ConstraintDataNumDiff;
typedef StateNumDiffTpl<double> StateNumDiff;
typedef ActionModelCodeGenTpl<double> ActionModelCodeGen;
typedef ActionDataCodeGenTpl<double> ActionDataCodeGen;
typedef ObserverModelCodeGenTpl<double> ObserverModelCodeGen;
typedef ObserverDataCodeGenTpl<double> ObserverDataCodeGen;

}  // namespace crocoddyl

#endif  // CROCODDYL_CORE_FWD_HPP_
