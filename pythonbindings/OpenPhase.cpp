/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Copyright (c) 2009-2025 Ruhr-Universitaet Bochum,
 *                Universitaetsstrasse 150, D-44801 Bochum, Germany
 *            AND 2018-2025 OpenPhase Solutions GmbH,
 *                Universitaetsstrasse 136, D-44799 Bochum, Germany.
 *  
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *     
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *  
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 *  File created :   2024
 *  Main contributors :   Marvin Tegeler
 *
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Settings.h"
#include "RunTimeControl.h"
#include "BoundaryConditions.h"
#include "InterfaceProperties.h"
#include "DoubleObstacle.h"
#include "PhaseField.h"
#include "DrivingForce.h"
#include "Initializations.h"
#include "ElasticProperties.h"
#include "ElasticitySolverSpectral.h"
#include "UserDrivingForce.h"
#include "Temperature.h"
#include "Nucleation.h"
#include "TextOutput.h"
#include "HeatDiffusion.h"
#include "HeatSources.h"
#include "Globals.h"
#include "Composition.h"
#include "Crystallography.h"
#include "InterfaceRegularization.h"
#include "AdvectionHR.h"
#include "FluidDynamics/FlowSolverLBM.h"
#include "EquilibriumPartitionDiffusionBinary.h"
#include "Tools/TimeInfo.h"
#include "Tools/MicrostructureAnalysis.h"

namespace py = pybind11;

PYBIND11_MODULE(OpenPhase, m) {
    py::class_<openphase::Settings>(m, "Settings")
        .def(py::init<const std::string &>())
        .def("ReadInput",  static_cast<void (openphase::Settings::*)(std::string)>(&openphase::Settings::ReadInput));
        
    py::class_<openphase::GridParameters>(m, "GridParameters")
        .def(py::init<const std::string &>())
        .def("ReadInput",  static_cast<void (openphase::GridParameters::*)(std::string)>(&openphase::GridParameters::ReadInput))
        .def_readwrite("Nx", &openphase::GridParameters::Nx)
        .def_readwrite("Ny", &openphase::GridParameters::Ny)
        .def_readwrite("Nz", &openphase::GridParameters::Nz);

    py::enum_<openphase::AggregateStates>(m, "AggregateStates")
        .value("Liquid", openphase::AggregateStates::Liquid)
        .value("Solid", openphase::AggregateStates::Solid)
        .value("Gas", openphase::AggregateStates::Gas)
        .export_values();

    py::class_<openphase::RunTimeControl>(m, "RunTimeControl")
        .def(py::init<>()) 
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::RunTimeControl::Initialize)  
        .def("ReadInput",  static_cast<void (openphase::RunTimeControl::*)(std::string)>(&openphase::RunTimeControl::ReadInput))
        .def("WriteVTK", &openphase::RunTimeControl::WriteVTK)
        .def("WriteRawData", &openphase::RunTimeControl::WriteRawData)
        .def("WriteToScreen", &openphase::RunTimeControl::WriteToScreen)
        .def("IncrementTimeStep", &openphase::RunTimeControl::IncrementTimeStep)
        .def_readwrite("dt", &openphase::RunTimeControl::dt)
        .def_readwrite("MaxTimeStep", &openphase::RunTimeControl::MaxTimeStep)
        .def_readwrite("TimeStep", &openphase::RunTimeControl::TimeStep)
        .def_readwrite("StartTimeStep", &openphase::RunTimeControl::StartTimeStep)
        .def_readwrite("RestartSwitch", &openphase::RunTimeControl::RestartSwitch);

    py::class_<openphase::BoundaryConditions>(m, "BoundaryConditions")
        .def(py::init<>())
        .def(py::init<openphase::Settings&, const std::string &>())      
        .def("Initialize", &openphase::BoundaryConditions::Initialize)
        .def("ReadInput",  static_cast<void (openphase::BoundaryConditions::*)(std::string)>(&openphase::BoundaryConditions::ReadInput));      

    py::class_<openphase::PhaseField>(m, "PhaseField")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::PhaseField::Initialize)
        .def("ReadInput",  static_cast<void (openphase::PhaseField::*)(std::string)>(&openphase::PhaseField::ReadInput))
        .def("MergeIncrements",
         &openphase::PhaseField::MergeIncrements,
         py::arg("BC"),
         py::arg("dt"))
        .def("NormalizeIncrements",&openphase::PhaseField::NormalizeIncrements) 
        .def("PlantGrainNucleus", &openphase::PhaseField::PlantGrainNucleus)
        .def("WriteVTK",
         &openphase::PhaseField::WriteVTK,
         py::arg("locSettings"),
         py::arg("tStep"),
         py::arg("CurvatureOutput") = false,
         py::arg("precision") = 16)
        .def("Read", static_cast<bool (openphase::PhaseField::*)(std::string)>(&openphase::PhaseField::Read))
        .def("Read", static_cast<bool (openphase::PhaseField::*)(const openphase::Settings&, const openphase::BoundaryConditions&, int)>(&openphase::PhaseField::Read))
        .def("Write", static_cast<bool (openphase::PhaseField::*)(const std::string&) const>(&openphase::PhaseField::Write))
        .def("Write", static_cast<bool (openphase::PhaseField::*)(const openphase::Settings&, const int) const>(&openphase::PhaseField::Write))
        .def("PrintVolumeFractions", &openphase::PhaseField::PrintVolumeFractions)
        .def("WriteDistortedVTK",&openphase::PhaseField::WriteDistortedVTK)
        .def("Advect", [](openphase::PhaseField& self,
                          openphase::AdvectionHR& Adv,
                          const openphase::Velocities& Vel,
                          const openphase::BoundaryConditions& BC,
                          double dt, double tStep) {
            self.Advect(Adv, Vel, BC, dt, tStep);
        }, py::arg("Adv"), py::arg("Vel"), py::arg("BC"),
           py::arg("dt"), py::arg("tStep"))

        .def("AdvectWithLBM", [](openphase::PhaseField& self,
                                 openphase::AdvectionHR& Adv,
                                 const openphase::Velocities& Vel,
                                 const openphase::BoundaryConditions& BC,
                                 openphase::FlowSolverLBM& LBM,
                                 double dt, double tStep) {
            self.Advect(Adv, Vel, BC, LBM, dt, tStep);
        }, py::arg("Adv"), py::arg("Vel"), py::arg("BC"),
           py::arg("LBM"), py::arg("dt"), py::arg("tStep"))
        .def_readwrite("FieldsProperties", &openphase::PhaseField::FieldsProperties);

    py::class_<openphase::InterfaceProperties>(m, "InterfaceProperties")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::InterfaceProperties::Initialize)  
        .def("ReadInput",  static_cast<void (openphase::InterfaceProperties::*)(std::string)>(&openphase::InterfaceProperties::ReadInput))  
        .def("Set", static_cast<void (openphase::InterfaceProperties::*)(const openphase::PhaseField&, const openphase::BoundaryConditions&)>(&openphase::InterfaceProperties::Set))
        .def("Set", static_cast<void (openphase::InterfaceProperties::*)(const openphase::PhaseField&, const openphase::Temperature&, const openphase::BoundaryConditions&)>(&openphase::InterfaceProperties::Set))
        .def("ReportMaximumTimeStep", &openphase::InterfaceProperties::ReportMaximumTimeStep);;

    py::class_<openphase::InterfaceRegularization>(m, "InterfaceRegularization")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::InterfaceRegularization::Initialize)  
        .def("ReadInput",  static_cast<void (openphase::InterfaceRegularization::*)(std::string)>(&openphase::InterfaceRegularization::ReadInput))
        .def("Average", &openphase::InterfaceRegularization::Average)
        .def("MergePhaseFieldIncrements", &openphase::InterfaceRegularization::MergePhaseFieldIncrements);

    py::class_<openphase::HeatSources>(m, "HeatSources")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::HeatSources::Initialize)  
        .def("ReadInput",  static_cast<void (openphase::HeatSources::*)(std::string)>(&openphase::HeatSources::ReadInput))
        .def("Apply", &openphase::HeatSources::Apply);

    py::class_<openphase::HeatDiffusion>(m, "HeatDiffusion")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::HeatDiffusion::Initialize)  
        .def("ReadInput",  static_cast<void (openphase::HeatDiffusion::*)(std::string)>(&openphase::HeatDiffusion::ReadInput))  
        .def("SetEffectiveProperties", static_cast<void (openphase::HeatDiffusion::*)(
            const openphase::PhaseField&,
            const openphase::Temperature&)>(
                &openphase::HeatDiffusion::SetEffectiveProperties)
        )
        .def("SolveImplicit", &openphase::HeatDiffusion::SolveImplicit);	       

    py::class_<openphase::DrivingForce>(m, "DrivingForce")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::DrivingForce::Initialize)
        .def("ReadInput",  static_cast<void (openphase::DrivingForce::*)(std::string)>(&openphase::DrivingForce::ReadInput))
        .def("Average", &openphase::DrivingForce::Average)
        .def("Clear", &openphase::DrivingForce::Clear)
        .def("MergePhaseFieldIncrements", &openphase::DrivingForce::MergePhaseFieldIncrements)
        .def("PrintDiagnostics", &openphase::DrivingForce::PrintDiagnostics)
        .def("WriteVTK",static_cast<void (openphase::DrivingForce::*)(const openphase::Settings&, const openphase::PhaseField&, const int, const int) const>(&openphase::DrivingForce::WriteVTK));      

    py::class_<openphase::DoubleObstacle>(m, "DoubleObstacle")
        .def(py::init<>())   
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::DoubleObstacle::Initialize)  
        .def("CalculatePhaseFieldIncrements",
         py::overload_cast<openphase::PhaseField&, openphase::InterfaceProperties&>(
             &openphase::DoubleObstacle::CalculatePhaseFieldIncrements))
        .def("CalculatePhaseFieldIncrements",
             py::overload_cast<openphase::PhaseField&, openphase::InterfaceProperties&, openphase::DrivingForce&>(
                 &openphase::DoubleObstacle::CalculatePhaseFieldIncrements))
        .def("CalculatePhaseFieldIncrements",
             py::overload_cast<openphase::PhaseField&, openphase::InterfaceProperties&, openphase::InterfaceRegularization&>(
                 &openphase::DoubleObstacle::CalculatePhaseFieldIncrements))
        .def("CalculatePhaseFieldIncrements",
             py::overload_cast<openphase::PhaseField&, openphase::InterfaceProperties&, openphase::DrivingForce&, openphase::InterfaceRegularization&>(
                 &openphase::DoubleObstacle::CalculatePhaseFieldIncrements))
        .def("AverageEnergyDensity", &openphase::DoubleObstacle::AverageEnergyDensity);

    py::class_<openphase::Composition>(m, "Composition")
        .def(py::init<>())      
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::Composition::Initialize)
        .def("ReadInput",  static_cast<void (openphase::Composition::*)(std::string)>(&openphase::Composition::ReadInput))
        .def("SetBoundaryConditions",&openphase::Composition::SetBoundaryConditions)
        .def("CalculateMoleFractionsAverage",&openphase::Composition::CalculateMoleFractionsAverage)
        .def("SetInitialMoleFractions", &openphase::Composition::SetInitialMoleFractions)
        .def("Read", &openphase::Composition::Read)
        .def("Write", &openphase::Composition::Write)
        .def("WriteStatistics", &openphase::Composition::WriteStatistics)
        .def("WriteVTK",&openphase::Composition::WriteVTK)
        .def("Advect",&openphase::Composition::Advect);

     py::class_<openphase::Temperature>(m, "Temperature")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::Temperature::Initialize)
        .def("ReadInput",  static_cast<void (openphase::Temperature::*)(std::string)>(&openphase::Temperature::ReadInput))
        .def("SetInitial", &openphase::Temperature::SetInitial)
        .def("WriteVTK",&openphase::Temperature::WriteVTK)
        .def("Write",&openphase::Temperature::Write)
        .def("Read",&openphase::Temperature::Read)
        .def("Advect",&openphase::Temperature::Advect)
        .def("PrintStatistics",&openphase::Temperature::PrintStatistics);

    py::class_<openphase::ElasticProperties>(m, "ElasticProperties")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::ElasticProperties::Initialize)
        .def("ReadInput",  static_cast<void (openphase::ElasticProperties::*)(std::string)>(&openphase::ElasticProperties::ReadInput))
        .def("SetEffectiveProperties", py::overload_cast<const openphase::PhaseField&>(&openphase::ElasticProperties::SetEffectiveProperties))
        .def("SetEffectiveProperties", py::overload_cast<const openphase::PhaseField&, const openphase::Composition&>(&openphase::ElasticProperties::SetEffectiveProperties))
        .def("SetEffectiveProperties", py::overload_cast<const openphase::PhaseField&, const openphase::Temperature&>(&openphase::ElasticProperties::SetEffectiveProperties))
        .def("SetEffectiveProperties", py::overload_cast<const openphase::PhaseField&, const openphase::Composition&, const openphase::Temperature&>(&openphase::ElasticProperties::SetEffectiveProperties))
        .def("SetEffectiveProperties", py::overload_cast<const openphase::PhaseField&, const openphase::InterfaceProperties&>(&openphase::ElasticProperties::SetEffectiveProperties))
        .def("CalculateDrivingForce",static_cast<void (openphase::ElasticProperties::*)(const openphase::PhaseField&, openphase::DrivingForce&)>(&openphase::ElasticProperties::CalculateDrivingForce))
        .def("WritePlasticStrainsVTK", &openphase::ElasticProperties::WritePlasticStrainsVTK)
        .def("WriteTotalRotationsVTK", &openphase::ElasticProperties::WriteTotalRotationsVTK);     

    py::class_<openphase::ElasticitySolverSpectral>(m, "ElasticitySolverSpectral")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", static_cast<void (openphase::ElasticitySolverSpectral::*)(openphase::Settings&, std::string)>(&openphase::ElasticitySolverSpectral::Initialize))
        .def("Initialize", static_cast<void (openphase::ElasticitySolverSpectral::*)(openphase::Settings&, const openphase::BoundaryConditions&, std::string)>(&openphase::ElasticitySolverSpectral::Initialize))
        .def("ReadInput",  static_cast<void (openphase::ElasticitySolverSpectral::*)(std::string)>(&openphase::ElasticitySolverSpectral::ReadInput))
        .def("Solve", static_cast<int (openphase::ElasticitySolverSpectral::*)(openphase::ElasticProperties&, openphase::BoundaryConditions&, double, std::function<bool()>)>(&openphase::ElasticitySolverSpectral::Solve));    

    py::class_<openphase::Nucleation>(m, "Nucleation")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::Nucleation::Initialize)
        .def("ReadInput",  static_cast<void (openphase::Nucleation::*)(std::string)>(&openphase::Nucleation::ReadInput))
        .def("GenerateNucleationSites", &openphase::Nucleation::GenerateNucleationSites)
        .def("PlantNuclei", &openphase::Nucleation::PlantNuclei)
        .def("CheckNuclei", &openphase::Nucleation::CheckNuclei)
        .def("Write", &openphase::Nucleation::Write)
        .def("Read", &openphase::Nucleation::Read); 

    py::class_<openphase::UserDrivingForce>(m, "UserDrivingForce")
        .def(py::init<>())    
        .def(py::init<openphase::Settings&, const std::string &>()) 
        .def("Initialize", &openphase::UserDrivingForce::Initialize)
        .def("ReadInput",  static_cast<void (openphase::UserDrivingForce::*)(std::string)>(&openphase::UserDrivingForce::ReadInput))
        .def("SetDrivingForce", static_cast<void (openphase::UserDrivingForce::*)(openphase::PhaseField&, openphase::DrivingForce&, openphase::Temperature&)>(&openphase::UserDrivingForce::SetDrivingForce));     
                  
    py::class_<openphase::Crystallography>(m, "Crystallography")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::Crystallography::Initialize)
        .def("ReadInput",  static_cast<void (openphase::Crystallography::*)(std::string)>(&openphase::Crystallography::ReadInput));  

    py::class_<openphase::AdvectionHR>(m, "AdvectionHR")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::AdvectionHR::Initialize)
        .def("ReadInput",  static_cast<void (openphase::AdvectionHR::*)(std::string)>(&openphase::AdvectionHR::ReadInput));  

        py::class_<openphase::FlowSolverLBM>(m, "FlowSolverLBM")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::FlowSolverLBM::Initialize)
        .def("ReadInput",  static_cast<void (openphase::FlowSolverLBM::*)(std::string)>(&openphase::FlowSolverLBM::ReadInput))
        .def("Solve", static_cast<void (openphase::FlowSolverLBM::*)(
            openphase::PhaseField&, openphase::Velocities&, const openphase::BoundaryConditions&)>(
            &openphase::FlowSolverLBM::Solve))
        .def("Solve", static_cast<void (openphase::FlowSolverLBM::*)(
            openphase::PhaseField&, const openphase::Composition&, openphase::Velocities&, const openphase::BoundaryConditions&)>(
            &openphase::FlowSolverLBM::Solve))
        .def("SetUniformVelocity", &openphase::FlowSolverLBM::SetUniformVelocity);

    py::class_<openphase::Initializations>(m, "Initializations")
        .def_static("VoronoiTessellation",  &openphase::Initializations::VoronoiTessellation)   
        .def_static("Single",  &openphase::Initializations::Single);   

    py::class_<openphase::EquilibriumPartitionDiffusionBinary>(m, "EquilibriumPartitionDiffusionBinary")
        .def(py::init<>())     
        .def(py::init<openphase::Settings&, const std::string &>())
        .def("Initialize", &openphase::EquilibriumPartitionDiffusionBinary::Initialize)
        .def("ReadInput",  static_cast<void (openphase::EquilibriumPartitionDiffusionBinary::*)(std::string)>(&openphase::EquilibriumPartitionDiffusionBinary::ReadInput))
        .def("SolveDiffusion", &openphase::EquilibriumPartitionDiffusionBinary::SolveDiffusion)
        .def("CalculateDrivingForce", &openphase::EquilibriumPartitionDiffusionBinary::CalculateDrivingForce);  

    py::class_<openphase::TimeInfo>(m, "TimeInfo")
        .def(py::init<>())     
        .def(py::init<const openphase::Settings&, const std::string&, bool>(),
            py::arg("settings"), py::arg("name") = "Execution Time Statistics", py::arg("verbose") = false)
        .def("Initialize", &openphase::TimeInfo::Initialize,
            py::arg("settings"), py::arg("name") = "Execution Time Statistics", py::arg("verbose") = false)
        .def("SetStart", &openphase::TimeInfo::SetStart)
        .def("SetTimeStamp", &openphase::TimeInfo::SetTimeStamp)
        .def("SkipToHere", &openphase::TimeInfo::SkipToHere)
        .def("Reset", &openphase::TimeInfo::Reset)
        .def("PrintWallClockSummary", &openphase::TimeInfo::PrintWallClockSummary);

    py::class_<openphase::Grain>(m, "Grain")
        .def(py::init<>())
        .def_readwrite("Exist", &openphase::Grain::Exist)
        .def_readwrite("Mobile", &openphase::Grain::Mobile)
        .def_readwrite("Parent", &openphase::Grain::Parent)
        .def_readwrite("Phase", &openphase::Grain::Phase)
        .def_readwrite("Variant", &openphase::Grain::Variant)
        .def_readwrite("Stage", &openphase::Grain::Stage)
        .def_readwrite("State", &openphase::Grain::State)
        .def_readwrite("Density", &openphase::Grain::Density)
        .def_readwrite("RefVolume", &openphase::Grain::RefVolume)
        .def_readwrite("Volume", &openphase::Grain::Volume)
        .def_readwrite("MAXVolume", &openphase::Grain::MAXVolume)
        .def_readwrite("VolumeRatio", &openphase::Grain::VolumeRatio)
        .def_readwrite("Rcm", &openphase::Grain::Rcm)
        .def_readwrite("Vcm", &openphase::Grain::Vcm)
        .def_readwrite("Acm", &openphase::Grain::Acm)
        .def_readwrite("aVel", &openphase::Grain::aVel)
        .def_readwrite("aAcc", &openphase::Grain::aAcc)
        .def_readwrite("Force", &openphase::Grain::Force)
        .def_readwrite("Torque", &openphase::Grain::Torque)
        .def_readwrite("InertiaM", &openphase::Grain::InertiaM)
        .def_readwrite("Orientation", &openphase::Grain::Orientation)
        .def("Clear", &openphase::Grain::Clear);  // if defined

    py::class_<openphase::GrainsProperties>(m, "GrainsProperties")
        .def(py::init<>())
        .def("size", &openphase::GrainsProperties::size)
        .def("Allocate", &openphase::GrainsProperties::Allocate)
        .def("Reallocate", &openphase::GrainsProperties::Reallocate)
        .def("__getitem__", [](openphase::GrainsProperties &gp, size_t i) -> openphase::Grain& {
            if (i >= gp.size()) throw py::index_error();
            return gp[i];
        }, py::return_value_policy::reference_internal)
        .def("__setitem__", [](openphase::GrainsProperties &gp, size_t i, const openphase::Grain& g) {
            if (i >= gp.size()) throw py::index_error();
            gp[i] = g;
        });

    // =========================================================================
    // Microstructure Analysis Suite Bindings
    // =========================================================================
    py::class_<openphase::dVector3>(m, "dVector3")
        .def(py::init<>())
        .def(py::init([](double x, double y, double z) { return openphase::dVector3{x, y, z}; }))
        .def("__getitem__", [](const openphase::dVector3& v, size_t i) {
            if (i >= 3) throw py::index_error();
            return v[i];
        })
        .def("__setitem__", [](openphase::dVector3& v, size_t i, double val) {
            if (i >= 3) throw py::index_error();
            v[i] = val;
        })
        .def("abs", &openphase::dVector3::abs)
        .def("to_list", [](const openphase::dVector3& v) { return std::vector<double>{v[0], v[1], v[2]}; });

    py::class_<openphase::Quaternion>(m, "Quaternion")
        .def(py::init<>())
        .def("set", static_cast<void (openphase::Quaternion::*)(const double, const double, const double, const double)>(&openphase::Quaternion::set))
        .def("set_axis_angle", static_cast<void (openphase::Quaternion::*)(openphase::dVector3, const double)>(&openphase::Quaternion::set))
        .def("normalize", &openphase::Quaternion::normalize, py::return_value_policy::reference_internal)
        .def("to_list", &openphase::Quaternion::get_vector);

    py::enum_<openphase::LatticeSystems>(m, "LatticeSystems")
        .value("Cubic",        openphase::LatticeSystems::Cubic)
        .value("Hexagonal",    openphase::LatticeSystems::Hexagonal)
        .value("Tetragonal",   openphase::LatticeSystems::Tetragonal)
        .value("Trigonal",     openphase::LatticeSystems::Trigonal)
        .value("Orthorhombic", openphase::LatticeSystems::Orthorhombic)
        .value("Monoclinic",   openphase::LatticeSystems::Monoclinic)
        .value("Triclinic",    openphase::LatticeSystems::Triclinic)
        .export_values();

    py::enum_<openphase::ZinggShapeClass>(m, "ZinggShapeClass")
        .value("Equiaxed", openphase::ZinggShapeClass::Equiaxed)
        .value("Prolate",  openphase::ZinggShapeClass::Prolate)
        .value("Oblate",   openphase::ZinggShapeClass::Oblate)
        .value("Bladed",   openphase::ZinggShapeClass::Bladed);

    py::class_<openphase::DistributionStats>(m, "DistributionStats")
        .def_readonly("Count",          &openphase::DistributionStats::Count)
        .def_readonly("Mean",           &openphase::DistributionStats::Mean)
        .def_readonly("WeightedMean",   &openphase::DistributionStats::WeightedMean)
        .def_readonly("GeometricMean",  &openphase::DistributionStats::GeometricMean)
        .def_readonly("StdDev",         &openphase::DistributionStats::StdDev)
        .def_readonly("Variance",       &openphase::DistributionStats::Variance)
        .def_readonly("CoeffOfVar",     &openphase::DistributionStats::CoeffOfVar)
        .def_readonly("Skewness",       &openphase::DistributionStats::Skewness)
        .def_readonly("ExcessKurtosis", &openphase::DistributionStats::ExcessKurtosis)
        .def_readonly("Min",            &openphase::DistributionStats::Min)
        .def_readonly("Max",            &openphase::DistributionStats::Max)
        .def_readonly("D10",            &openphase::DistributionStats::D10)
        .def_readonly("D50",            &openphase::DistributionStats::D50)
        .def_readonly("D90",            &openphase::DistributionStats::D90)
        .def_readonly("Span",           &openphase::DistributionStats::Span);

    py::class_<openphase::DistributionFit>(m, "DistributionFit")
        .def_readonly("LogNormalMu",      &openphase::DistributionFit::LogNormalMu)
        .def_readonly("LogNormalSigma",   &openphase::DistributionFit::LogNormalSigma)
        .def_readonly("LogNormalKS",      &openphase::DistributionFit::LogNormalKS)
        .def_readonly("HillertKS",        &openphase::DistributionFit::HillertKS)
        .def_readonly("LSWKS",            &openphase::DistributionFit::LSWKS)
        .def_readonly("MaxOverMean",      &openphase::DistributionFit::MaxOverMean)
        .def_readonly("AbnormalFraction", &openphase::DistributionFit::AbnormalFraction);

    py::class_<openphase::GrainMorphologyRecord>(m, "GrainMorphologyRecord")
        .def_readonly("GrainID",        &openphase::GrainMorphologyRecord::GrainID)
        .def_readonly("PhaseIndex",     &openphase::GrainMorphologyRecord::PhaseIndex)
        .def_readonly("Volume",         &openphase::GrainMorphologyRecord::Volume)
        .def_readonly("SurfaceArea",    &openphase::GrainMorphologyRecord::SurfaceArea)
        .def_readonly("EquivRadius",    &openphase::GrainMorphologyRecord::EquivRadius)
        .def_readonly("EquivDiameter",  &openphase::GrainMorphologyRecord::EquivDiameter)
        .def_readonly("Centroid",       &openphase::GrainMorphologyRecord::Centroid)
        .def_readonly("SemiAxes",       &openphase::GrainMorphologyRecord::SemiAxes)
        .def_readonly("AspectRatioAC",  &openphase::GrainMorphologyRecord::AspectRatioAC)
        .def_readonly("Sphericity",     &openphase::GrainMorphologyRecord::Sphericity)
        .def_readonly("ShapeClass",     &openphase::GrainMorphologyRecord::ShapeClass);

    py::class_<openphase::LinearInterceptStats>(m, "LinearInterceptStats")
        .def_readonly("MLI_X",           &openphase::LinearInterceptStats::MLI_X)
        .def_readonly("MLI_Y",           &openphase::LinearInterceptStats::MLI_Y)
        .def_readonly("MLI_Z",           &openphase::LinearInterceptStats::MLI_Z)
        .def_readonly("MLI_Mean",        &openphase::LinearInterceptStats::MLI_Mean)
        .def_readonly("AnisotropyRatio", &openphase::LinearInterceptStats::AnisotropyRatio)
        .def_readonly("ASTMGrainSizeG",  &openphase::LinearInterceptStats::ASTMGrainSizeG);

    py::class_<openphase::MorphologySummary>(m, "MorphologySummary")
        .def_readonly("ActiveDimensions",         &openphase::MorphologySummary::ActiveDimensions)
        .def_readonly("TotalActiveGrains",        &openphase::MorphologySummary::TotalActiveGrains)
        .def_readonly("PhaseVolumeFractions",     &openphase::MorphologySummary::PhaseVolumeFractions)
        .def_readonly("TotalSpecificSurfaceArea", &openphase::MorphologySummary::TotalSpecificSurfaceArea)
        .def_readonly("Grains",                   &openphase::MorphologySummary::Grains)
        .def_readonly("DiameterStats",            &openphase::MorphologySummary::DiameterStats)
        .def_readonly("VolumeStats",              &openphase::MorphologySummary::VolumeStats)
        .def_readonly("AspectRatioStats",         &openphase::MorphologySummary::AspectRatioStats)
        .def_readonly("SphericityStats",          &openphase::MorphologySummary::SphericityStats)
        .def_readonly("SizeFit",                  &openphase::MorphologySummary::SizeFit)
        .def_readonly("Intercepts",               &openphase::MorphologySummary::Intercepts);

    py::class_<openphase::BoundarySegment>(m, "BoundarySegment")
        .def_readonly("GrainA",            &openphase::BoundarySegment::GrainA)
        .def_readonly("GrainB",            &openphase::BoundarySegment::GrainB)
        .def_readonly("Area",              &openphase::BoundarySegment::Area)
        .def_readonly("DisorientationDeg", &openphase::BoundarySegment::DisorientationDeg)
        .def_readonly("CSLSigma",          &openphase::BoundarySegment::CSLSigma)
        .def_readonly("TiltAngleDeg",      &openphase::BoundarySegment::TiltAngleDeg);

    py::class_<openphase::TopologicalLaws>(m, "TopologicalLaws")
        .def_readonly("MeanCoordination", &openphase::TopologicalLaws::MeanCoordination)
        .def_readonly("VarCoordination",  &openphase::TopologicalLaws::VarCoordination)
        .def_readonly("AboavWeaireA",     &openphase::TopologicalLaws::AboavWeaireA)
        .def_readonly("LewisSlope",       &openphase::TopologicalLaws::LewisSlope);

    py::class_<openphase::TopologySummary>(m, "TopologySummary")
        .def_readonly("NumBoundaries",               &openphase::TopologySummary::NumBoundaries)
        .def_readonly("NumTripleJunctions",          &openphase::TopologySummary::NumTripleJunctions)
        .def_readonly("NumQuadPoints",               &openphase::TopologySummary::NumQuadPoints)
        .def_readonly("TripleJunctionLengthDensity", &openphase::TopologySummary::TripleJunctionLengthDensity)
        .def_readonly("MeanDihedralAngleDeg",        &openphase::TopologySummary::MeanDihedralAngleDeg)
        .def_readonly("Boundaries",                  &openphase::TopologySummary::Boundaries)
        .def_readonly("CoordinationStats",           &openphase::TopologySummary::CoordinationStats)
        .def_readonly("Laws",                        &openphase::TopologySummary::Laws);

    py::class_<openphase::DisorientationResult>(m, "DisorientationResult")
        .def_readonly("AngleRad", &openphase::DisorientationResult::AngleRad)
        .def_readonly("AngleDeg", &openphase::DisorientationResult::AngleDeg)
        .def_readonly("AxisFZ",   &openphase::DisorientationResult::AxisFZ);

    py::class_<openphase::CSLMatch>(m, "CSLMatch")
        .def_readonly("Sigma",         &openphase::CSLMatch::Sigma)
        .def_readonly("DeviationDeg",  &openphase::CSLMatch::DeviationDeg)
        .def_readonly("MaxAllowedDeg", &openphase::CSLMatch::MaxAllowedDeg)
        .def_readonly("Label",         &openphase::CSLMatch::Label);

    py::class_<openphase::ODFData>(m, "ODFData")
        .def_readonly("TextureIndexJ",      &openphase::ODFData::TextureIndexJ)
        .def_readonly("OrientationEntropy", &openphase::ODFData::OrientationEntropy)
        .def_readonly("MaxODF",             &openphase::ODFData::MaxODF);

    py::class_<openphase::GBCD5DBin>(m, "GBCD5DBin")
        .def_readonly("Phi1Deg",      &openphase::GBCD5DBin::Phi1Deg)
        .def_readonly("PhiDeg",       &openphase::GBCD5DBin::PhiDeg)
        .def_readonly("Phi2Deg",      &openphase::GBCD5DBin::Phi2Deg)
        .def_readonly("PolarDeg",     &openphase::GBCD5DBin::PolarDeg)
        .def_readonly("AzimuthDeg",   &openphase::GBCD5DBin::AzimuthDeg)
        .def_readonly("AreaFraction", &openphase::GBCD5DBin::AreaFraction)
        .def_readonly("MRD",          &openphase::GBCD5DBin::MRD);

    py::class_<openphase::GBCD5DData>(m, "GBCD5DData")
        .def_readonly("Available",         &openphase::GBCD5DData::Available)
        .def_readonly("TotalNonEmptyBins", &openphase::GBCD5DData::TotalNonEmptyBins)
        .def_readonly("MaxMRD",            &openphase::GBCD5DData::MaxMRD)
        .def_readonly("AnisotropyIndex",   &openphase::GBCD5DData::AnisotropyIndex)
        .def_readonly("TopPeaks",          &openphase::GBCD5DData::TopPeaks);

    py::class_<openphase::HerringEnergyClass>(m, "HerringEnergyClass")
        .def_readonly("ClassName",      &openphase::HerringEnergyClass::ClassName)
        .def_readonly("RelativeEnergy", &openphase::HerringEnergyClass::RelativeEnergy)
        .def_readonly("StdError",       &openphase::HerringEnergyClass::StdError)
        .def_readonly("SampleCount",    &openphase::HerringEnergyClass::SampleCount);

    py::class_<openphase::HerringInversionResult>(m, "HerringInversionResult")
        .def_readonly("Available",        &openphase::HerringInversionResult::Available)
        .def_readonly("NumJunctionsUsed", &openphase::HerringInversionResult::NumJunctionsUsed)
        .def_readonly("ResidualRMS",      &openphase::HerringInversionResult::ResidualRMS)
        .def_readonly("RelativeEnergies", &openphase::HerringInversionResult::RelativeEnergies);

    py::class_<openphase::CrystallographySummary>(m, "CrystallographySummary")
        .def_readonly("LAGBAreaFrac",          &openphase::CrystallographySummary::LAGBAreaFrac)
        .def_readonly("HAGBAreaFrac",          &openphase::CrystallographySummary::HAGBAreaFrac)
        .def_readonly("TotalCSLAreaFrac",      &openphase::CrystallographySummary::TotalCSLAreaFrac)
        .def_readonly("Sigma3AreaFrac",        &openphase::CrystallographySummary::Sigma3AreaFrac)
        .def_readonly("MeanDisorientationDeg", &openphase::CrystallographySummary::MeanDisorientationDeg)
        .def_readonly("MackenzieKS",           &openphase::CrystallographySummary::MackenzieKS)
        .def_readonly("ODF",                   &openphase::CrystallographySummary::ODF)
        .def_readonly("SchmidStats",           &openphase::CrystallographySummary::SchmidStats)
        .def_readonly("GBCD5D",                &openphase::CrystallographySummary::GBCD5D)
        .def_readonly("HerringInversion",      &openphase::CrystallographySummary::HerringInversion);

    py::class_<openphase::MinkowskiFunctionals>(m, "MinkowskiFunctionals")
        .def_readonly("PhaseIndex",          &openphase::MinkowskiFunctionals::PhaseIndex)
        .def_readonly("W0_Volume",           &openphase::MinkowskiFunctionals::W0_Volume)
        .def_readonly("W1_SurfaceArea",      &openphase::MinkowskiFunctionals::W1_SurfaceArea)
        .def_readonly("W2_IntMeanCurv",      &openphase::MinkowskiFunctionals::W2_IntMeanCurv)
        .def_readonly("W3_EulerChar",        &openphase::MinkowskiFunctionals::W3_EulerChar)
        .def_readonly("SpecificSurfaceArea", &openphase::MinkowskiFunctionals::SpecificSurfaceArea)
        .def_readonly("Genus",               &openphase::MinkowskiFunctionals::Genus);

    py::class_<openphase::FabricTensor>(m, "FabricTensor")
        .def_readonly("EigenValues",     &openphase::FabricTensor::EigenValues)
        .def_readonly("PrincipalDir",    &openphase::FabricTensor::PrincipalDir)
        .def_readonly("AnisotropyIndex", &openphase::FabricTensor::AnisotropyIndex);

    py::class_<openphase::MeshCurvatureStats>(m, "MeshCurvatureStats")
        .def_readonly("Available",                 &openphase::MeshCurvatureStats::Available)
        .def_readonly("NumVertices",               &openphase::MeshCurvatureStats::NumVertices)
        .def_readonly("NumTriangles",              &openphase::MeshCurvatureStats::NumTriangles)
        .def_readonly("MeshArea",                  &openphase::MeshCurvatureStats::MeshArea)
        .def_readonly("MeshVolume",                &openphase::MeshCurvatureStats::MeshVolume)
        .def_readonly("MeanCurvatureIntegral",     &openphase::MeshCurvatureStats::MeanCurvatureIntegral)
        .def_readonly("GaussianCurvatureIntegral", &openphase::MeshCurvatureStats::GaussianCurvatureIntegral)
        .def_readonly("EulerCharMesh",             &openphase::MeshCurvatureStats::EulerCharMesh);

    py::class_<openphase::MacPhersonSrolovitzStats>(m, "MacPhersonSrolovitzStats")
        .def_readonly("Available",                &openphase::MacPhersonSrolovitzStats::Available)
        .def_readonly("MeanWidthAverage",         &openphase::MacPhersonSrolovitzStats::MeanWidthAverage)
        .def_readonly("EffectiveReducedMobility", &openphase::MacPhersonSrolovitzStats::EffectiveReducedMobility)
        .def_readonly("CorrelationR2",            &openphase::MacPhersonSrolovitzStats::CorrelationR2);

    py::class_<openphase::InterfaceGeometrySummary>(m, "InterfaceGeometrySummary")
        .def_readonly("PhaseMinkowski",       &openphase::InterfaceGeometrySummary::PhaseMinkowski)
        .def_readonly("InterfaceFabric",      &openphase::InterfaceGeometrySummary::InterfaceFabric)
        .def_readonly("SmoothedMeshStats",    &openphase::InterfaceGeometrySummary::SmoothedMeshStats)
        .def_readonly("MacPhersonSrolovitz",  &openphase::InterfaceGeometrySummary::MacPhersonSrolovitz);

    py::class_<openphase::SpatialCorrelationData>(m, "SpatialCorrelationData")
        .def_readonly("PhaseA",            &openphase::SpatialCorrelationData::PhaseA)
        .def_readonly("PhaseB",            &openphase::SpatialCorrelationData::PhaseB)
        .def_readonly("Radius",            &openphase::SpatialCorrelationData::Radius)
        .def_readonly("S2_Radial",         &openphase::SpatialCorrelationData::S2_Radial)
        .def_readonly("Covariance",        &openphase::SpatialCorrelationData::Covariance)
        .def_readonly("CorrelationLength", &openphase::SpatialCorrelationData::CorrelationLength);

    py::class_<openphase::StructureFactorData>(m, "StructureFactorData")
        .def_readonly("PhaseIndex",           &openphase::StructureFactorData::PhaseIndex)
        .def_readonly("Wavenumber",           &openphase::StructureFactorData::Wavenumber)
        .def_readonly("Sk_Radial",            &openphase::StructureFactorData::Sk_Radial)
        .def_readonly("PeakWavenumber",       &openphase::StructureFactorData::PeakWavenumber)
        .def_readonly("FirstMomentK1",        &openphase::StructureFactorData::FirstMomentK1)
        .def_readonly("CharacteristicLength", &openphase::StructureFactorData::CharacteristicLength)
        .def_readonly("PorodSlope",           &openphase::StructureFactorData::PorodSlope);

    py::class_<openphase::MedialAxisSummary>(m, "MedialAxisSummary")
        .def_readonly("Available",              &openphase::MedialAxisSummary::Available)
        .def_readonly("PhaseIndex",             &openphase::MedialAxisSummary::PhaseIndex)
        .def_readonly("NumSkeletonVoxels",      &openphase::MedialAxisSummary::NumSkeletonVoxels)
        .def_readonly("NumEndpoints",           &openphase::MedialAxisSummary::NumEndpoints)
        .def_readonly("NumJunctions",           &openphase::MedialAxisSummary::NumJunctions)
        .def_readonly("NumEdges",               &openphase::MedialAxisSummary::NumEdges)
        .def_readonly("TotalSkeletonLength",    &openphase::MedialAxisSummary::TotalSkeletonLength)
        .def_readonly("SpecificSkeletonLength", &openphase::MedialAxisSummary::SpecificSkeletonLength)
        .def_readonly("MeanCoordination",       &openphase::MedialAxisSummary::MeanCoordination)
        .def_readonly("BodyRadiusStats",        &openphase::MedialAxisSummary::BodyRadiusStats)
        .def_readonly("ThroatRadiusStats",      &openphase::MedialAxisSummary::ThroatRadiusStats);

    py::class_<openphase::SpatialStatisticsSummary>(m, "SpatialStatisticsSummary")
        .def_readonly("Correlations",     &openphase::SpatialStatisticsSummary::Correlations)
        .def_readonly("StructureFactors", &openphase::SpatialStatisticsSummary::StructureFactors)
        .def_readonly("MedialAxes",       &openphase::SpatialStatisticsSummary::MedialAxes);

    py::class_<openphase::EffectiveConductivityResult>(m, "EffectiveConductivityResult")
        .def_readonly("Available",            &openphase::EffectiveConductivityResult::Available)
        .def_readonly("IsotropicAverage",     &openphase::EffectiveConductivityResult::IsotropicAverage)
        .def_readonly("AnisotropyRatio",      &openphase::EffectiveConductivityResult::AnisotropyRatio)
        .def_readonly("WienerLower",          &openphase::EffectiveConductivityResult::WienerLower)
        .def_readonly("WienerUpper",          &openphase::EffectiveConductivityResult::WienerUpper)
        .def_readonly("HashinShtrikmanLower", &openphase::EffectiveConductivityResult::HashinShtrikmanLower)
        .def_readonly("HashinShtrikmanUpper", &openphase::EffectiveConductivityResult::HashinShtrikmanUpper)
        .def_readonly("Iterations",           &openphase::EffectiveConductivityResult::Iterations)
        .def_readonly("BoundsSatisfied",      &openphase::EffectiveConductivityResult::BoundsSatisfied);

    py::class_<openphase::EffectiveElasticityResult>(m, "EffectiveElasticityResult")
        .def_readonly("Available",       &openphase::EffectiveElasticityResult::Available)
        .def_readonly("BulkModulus",     &openphase::EffectiveElasticityResult::BulkModulus)
        .def_readonly("ShearModulus",    &openphase::EffectiveElasticityResult::ShearModulus)
        .def_readonly("YoungsModulus",   &openphase::EffectiveElasticityResult::YoungsModulus)
        .def_readonly("PoissonsRatio",   &openphase::EffectiveElasticityResult::PoissonsRatio)
        .def_readonly("ZenerAnisotropy", &openphase::EffectiveElasticityResult::ZenerAnisotropy)
        .def_readonly("VoigtBulk",       &openphase::EffectiveElasticityResult::VoigtBulk)
        .def_readonly("ReussBulk",       &openphase::EffectiveElasticityResult::ReussBulk)
        .def_readonly("VoigtShear",      &openphase::EffectiveElasticityResult::VoigtShear)
        .def_readonly("ReussShear",      &openphase::EffectiveElasticityResult::ReussShear)
        .def_readonly("HSBulkLower",     &openphase::EffectiveElasticityResult::HSBulkLower)
        .def_readonly("HSBulkUpper",     &openphase::EffectiveElasticityResult::HSBulkUpper)
        .def_readonly("HSShearLower",    &openphase::EffectiveElasticityResult::HSShearLower)
        .def_readonly("HSShearUpper",    &openphase::EffectiveElasticityResult::HSShearUpper)
        .def_readonly("Iterations",      &openphase::EffectiveElasticityResult::Iterations)
        .def_readonly("BoundsSatisfied", &openphase::EffectiveElasticityResult::BoundsSatisfied);

    py::class_<openphase::HomogenizationSummary>(m, "HomogenizationSummary")
        .def_readonly("HasConductivity", &openphase::HomogenizationSummary::HasConductivity)
        .def_readonly("HasElasticity",   &openphase::HomogenizationSummary::HasElasticity)
        .def_readonly("Conductivity",    &openphase::HomogenizationSummary::Conductivity)
        .def_readonly("Elasticity",      &openphase::HomogenizationSummary::Elasticity);

    py::class_<openphase::KineticsFit>(m, "KineticsFit")
        .def_readonly("Valid",           &openphase::KineticsFit::Valid)
        .def_readonly("GrowthExponentN", &openphase::KineticsFit::GrowthExponentN)
        .def_readonly("GrowthRateK",     &openphase::KineticsFit::GrowthRateK)
        .def_readonly("GrowthFitR2",     &openphase::KineticsFit::GrowthFitR2)
        .def_readonly("AvramiValid",     &openphase::KineticsFit::AvramiValid)
        .def_readonly("AvramiExponentN", &openphase::KineticsFit::AvramiExponentN)
        .def_readonly("AvramiRateK",     &openphase::KineticsFit::AvramiRateK);

    py::class_<openphase::TrackingSummary>(m, "TrackingSummary")
        .def_readonly("TotalBirths", &openphase::TrackingSummary::TotalBirths)
        .def_readonly("TotalDeaths", &openphase::TrackingSummary::TotalDeaths)
        .def_readonly("Kinetics",    &openphase::TrackingSummary::Kinetics);

    py::class_<openphase::MicrostructureConfig>(m, "MicrostructureConfig")
        .def(py::init<>())
        .def_readwrite("EnableMorphology",      &openphase::MicrostructureConfig::EnableMorphology)
        .def_readwrite("EnableTopology",        &openphase::MicrostructureConfig::EnableTopology)
        .def_readwrite("EnableCrystallography", &openphase::MicrostructureConfig::EnableCrystallography)
        .def_readwrite("EnableInterfaceGeom",   &openphase::MicrostructureConfig::EnableInterfaceGeom)
        .def_readwrite("EnableSpatialStats",    &openphase::MicrostructureConfig::EnableSpatialStats)
        .def_readwrite("EnableTracking",        &openphase::MicrostructureConfig::EnableTracking)
        .def_readwrite("EnableCoupledFields",       &openphase::MicrostructureConfig::EnableCoupledFields)
        .def_readwrite("EnableHomogenization",      &openphase::MicrostructureConfig::EnableHomogenization)
        .def_readwrite("EnableMacPhersonSrolovitz", &openphase::MicrostructureConfig::EnableMacPhersonSrolovitz)
        .def_readwrite("EnableSubVoxelRefinement",  &openphase::MicrostructureConfig::EnableSubVoxelRefinement)
        .def_readwrite("EnableMedialAxis",          &openphase::MicrostructureConfig::EnableMedialAxis)
        .def_readwrite("Enable5DGBCD",              &openphase::MicrostructureConfig::Enable5DGBCD)
        .def_readwrite("EnableHerringInversion",    &openphase::MicrostructureConfig::EnableHerringInversion)
        .def_readwrite("LowMemoryMode",             &openphase::MicrostructureConfig::LowMemoryMode)
        .def_readwrite("ExportCSV",                 &openphase::MicrostructureConfig::ExportCSV)
        .def_readwrite("ExportJSON",                &openphase::MicrostructureConfig::ExportJSON)
        .def_readwrite("ExportVTK",                 &openphase::MicrostructureConfig::ExportVTK)
        .def_readwrite("ExportPVD",                 &openphase::MicrostructureConfig::ExportPVD)
        .def_readwrite("ExportXDMF",                &openphase::MicrostructureConfig::ExportXDMF)
        .def_readwrite("ExportDREAM3D",             &openphase::MicrostructureConfig::ExportDREAM3D)
        .def_readwrite("ExportEBSD_MTEX",           &openphase::MicrostructureConfig::ExportEBSD_MTEX)
        .def_readwrite("ExportEBSD_ANG",            &openphase::MicrostructureConfig::ExportEBSD_ANG)
        .def_readwrite("ExportEBSD_CTF",            &openphase::MicrostructureConfig::ExportEBSD_CTF)
        .def_readwrite("ExportGraphML",             &openphase::MicrostructureConfig::ExportGraphML)
        .def_readwrite("ExportSkeletonVTP",         &openphase::MicrostructureConfig::ExportSkeletonVTP)
        .def_readwrite("CSLMaxSigma",               &openphase::MicrostructureConfig::CSLMaxSigma)
        .def_readwrite("HCP_c_over_a",              &openphase::MicrostructureConfig::HCP_c_over_a)
        .def_readwrite("SlipSystemMode",            &openphase::MicrostructureConfig::SlipSystemMode)
        .def_readwrite("PhaseConductivities",       &openphase::MicrostructureConfig::PhaseConductivities)
        .def_readwrite("PhaseBulkModuli",           &openphase::MicrostructureConfig::PhaseBulkModuli)
        .def_readwrite("PhaseShearModuli",          &openphase::MicrostructureConfig::PhaseShearModuli)
        .def_readwrite("TrackerCheckpointFile",     &openphase::MicrostructureConfig::TrackerCheckpointFile)
        .def_readwrite("OutputSubDir",              &openphase::MicrostructureConfig::OutputSubDir);

    py::class_<openphase::MicrostructureSnapshot>(m, "MicrostructureSnapshot")
        .def_readonly("TimeStep",        &openphase::MicrostructureSnapshot::TimeStep)
        .def_readonly("Time",            &openphase::MicrostructureSnapshot::Time)
        .def_readonly("Morphology",      &openphase::MicrostructureSnapshot::Morphology)
        .def_readonly("Topology",        &openphase::MicrostructureSnapshot::Topology)
        .def_readonly("Crystallography", &openphase::MicrostructureSnapshot::Crystallography)
        .def_readonly("InterfaceGeom",   &openphase::MicrostructureSnapshot::InterfaceGeom)
        .def_readonly("SpatialStats",    &openphase::MicrostructureSnapshot::SpatialStats)
        .def_readonly("Tracking",        &openphase::MicrostructureSnapshot::Tracking)
        .def_readonly("Homogenization",  &openphase::MicrostructureSnapshot::Homogenization);

    py::class_<openphase::MicrostructureAnalyzer>(m, "MicrostructureAnalyzer")
        .def(py::init<>())
        .def(py::init<openphase::Settings&, const std::string&>(),
             py::arg("settings"), py::arg("input_file") = openphase::DefaultInputFileName)
        .def("Initialize", &openphase::MicrostructureAnalyzer::Initialize,
             py::arg("settings"), py::arg("suffix") = "")
        .def("ReadInput", static_cast<void (openphase::MicrostructureAnalyzer::*)(const std::string)>(&openphase::MicrostructureAnalyzer::ReadInput))
        .def("Analyze", [](openphase::MicrostructureAnalyzer& self,
                           const openphase::PhaseField& Phi,
                           const openphase::BoundaryConditions* BC,
                           int tStep, double time,
                           const openphase::Crystallography* CR) {
            return self.Analyze(Phi, BC, tStep, time, CR);
        }, py::arg("Phi"), py::arg("BC") = nullptr, py::arg("tStep") = 0, py::arg("time") = 0.0, py::arg("CR") = nullptr)
        .def("PrintSummary", &openphase::MicrostructureAnalyzer::PrintSummary)
        .def_readwrite("Config", &openphase::MicrostructureAnalyzer::Config)
        .def_readonly("LastSnapshot", &openphase::MicrostructureAnalyzer::LastSnapshot);

    py::class_<openphase::CrystallographyAnalyzer>(m, "CrystallographyAnalyzer")
        .def_static("ComputeDisorientation", &openphase::CrystallographyAnalyzer::ComputeDisorientation,
                    py::arg("qA"), py::arg("qB"), py::arg("sym") = openphase::LatticeSystems::Cubic)
        .def_static("ClassifyCSLCubic", &openphase::CrystallographyAnalyzer::ClassifyCSLCubic,
                    py::arg("qA"), py::arg("qB"), py::arg("maxSigma") = 49, py::arg("usePalumboAust") = false)
        .def_static("ClassifyCSL", &openphase::CrystallographyAnalyzer::ClassifyCSL,
                    py::arg("qA"), py::arg("qB"), py::arg("sym") = openphase::LatticeSystems::Cubic,
                    py::arg("maxSigma") = 49, py::arg("usePalumboAust") = false, py::arg("cOverA") = 1.63299316)
        .def_static("ComputeIPFColor", &openphase::CrystallographyAnalyzer::ComputeIPFColor,
                    py::arg("q"), py::arg("sampleDir"), py::arg("sym") = openphase::LatticeSystems::Cubic)
        .def_static("MackenzieCubicCDF", &openphase::CrystallographyAnalyzer::MackenzieCubicCDF)
        .def_static("MackenzieCDF", &openphase::CrystallographyAnalyzer::MackenzieCDF,
                    py::arg("angleDeg"), py::arg("sym") = openphase::LatticeSystems::Cubic)
        .def_static("InvertHerringEnergies", &openphase::CrystallographyAnalyzer::InvertHerringEnergies);

    py::class_<openphase::HomogenizationAnalyzer>(m, "HomogenizationAnalyzer")
        .def_static("ComputeEffectiveConductivity", &openphase::HomogenizationAnalyzer::ComputeEffectiveConductivity,
                    py::arg("Phase"), py::arg("phaseConductivities"), py::arg("maxIter") = 200, py::arg("tol") = 1.0e-5)
        .def_static("ComputeEffectiveElasticity", &openphase::HomogenizationAnalyzer::ComputeEffectiveElasticity,
                    py::arg("Phase"), py::arg("phaseBulkModuli"), py::arg("phaseShearModuli"),
                    py::arg("maxIter") = 200, py::arg("tol") = 1.0e-5);

    py::class_<openphase::MicrostructureAnalysis>(m, "MicrostructureAnalysis")
        .def_static("WriteGrainsStatistics", &openphase::MicrostructureAnalysis::WriteGrainsStatistics)
        .def_static("WriteEBSDDataQuaternions",
                    static_cast<void (*)(const openphase::PhaseField&, const int, double)>(&openphase::MicrostructureAnalysis::WriteEBSDDataQuaternions),
                    py::arg("Phase"), py::arg("tStep"), py::arg("scale") = 1.0)
        .def_static("ComputeGrainsSurfaceArea", &openphase::MicrostructureAnalysis::ComputeGrainsSurfaceArea,
                    py::arg("Phase"), py::arg("BC") = nullptr)
        .def_static("GrainSizeDistribution",
                    static_cast<openphase::MorphologySummary (*)(const openphase::PhaseField&, const openphase::BoundaryConditions*, const openphase::MicrostructureConfig&)>(&openphase::MicrostructureAnalysis::GrainSizeDistribution),
                    py::arg("Phase"), py::arg("BC") = nullptr, py::arg("cfg") = openphase::MicrostructureConfig())
        .def_static("GrainTopologyStatistics",
                    static_cast<openphase::TopologySummary (*)(const openphase::PhaseField&, const openphase::BoundaryConditions*, const openphase::MicrostructureConfig&)>(&openphase::MicrostructureAnalysis::GrainTopologyStatistics),
                    py::arg("Phase"), py::arg("BC") = nullptr, py::arg("cfg") = openphase::MicrostructureConfig());
}
