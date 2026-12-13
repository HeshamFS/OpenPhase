/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Copyright (c) 2009-2026 Ruhr-Universitaet Bochum,
 *                Universitaetsstrasse 150, D-44801 Bochum, Germany
 *            AND 2018-2026 OpenPhase Solutions GmbH,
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
 *  File created :   2026
 *  Main contributors :   Hesham Salama
 *
 */

#include "Tools/Microstructure/MicrostructureAnalyzer.h"

#include <fstream>
#include <iomanip>
#include <sstream>

namespace openphase
{

void MicrostructureAnalyzer::Initialize(Settings& locSettings, std::string ObjectNameSuffix)
{
    thisclassname  = "MicrostructureAnalyzer";
    thisobjectname = thisclassname + ObjectNameSuffix;
    SettingsPtr    = &locSettings;
    OutputBaseDir  = locSettings.TextDir;
    SummaryHeaderWritten = false;
    Tracker.Reset();
    initialized = true;

    ConsoleOutput::WriteStandard(thisclassname, "Initialized");
}

void MicrostructureAnalyzer::ReadInput(const std::string InputFileName)
{
    std::ifstream inpF(InputFileName.c_str(), std::ios::in | std::ios_base::binary);
    if (!inpF)
    {
        ConsoleOutput::WriteWarning("Input file \"" + InputFileName + "\" not found; using default MicrostructureAnalyzer settings.",
                                    thisclassname, "ReadInput()");
        return;
    }
    std::stringstream inp;
    inp << inpF.rdbuf();
    inpF.close();
    ReadInput(inp);
}

void MicrostructureAnalyzer::ReadInput(std::stringstream& inp)
{
    int moduleLocation = FileInterface::FindModuleLocation(inp, thisclassname);
    if (moduleLocation < 0)
    {
        // Optional block: keep defaults silently when $MicrostructureAnalyzer is absent
        return;
    }

    ConsoleOutput::WriteLineInsert("MicrostructureAnalyzer input");

    Config.EnableMorphology      = FileInterface::ReadParameterB(inp, moduleLocation, "EnableMorphology",      false, Config.EnableMorphology);
    Config.EnableTopology        = FileInterface::ReadParameterB(inp, moduleLocation, "EnableTopology",        false, Config.EnableTopology);
    Config.EnableCrystallography = FileInterface::ReadParameterB(inp, moduleLocation, "EnableCrystallography", false, Config.EnableCrystallography);
    Config.EnableInterfaceGeom   = FileInterface::ReadParameterB(inp, moduleLocation, "EnableInterfaceGeom",   false, Config.EnableInterfaceGeom);
    Config.EnableSpatialStats    = FileInterface::ReadParameterB(inp, moduleLocation, "EnableSpatialStats",    false, Config.EnableSpatialStats);
    Config.EnableTracking        = FileInterface::ReadParameterB(inp, moduleLocation, "EnableTracking",        false, Config.EnableTracking);
    Config.EnableCoupledFields   = FileInterface::ReadParameterB(inp, moduleLocation, "EnableCoupledFields",   false, Config.EnableCoupledFields);
    Config.EnableHomogenization  = FileInterface::ReadParameterB(inp, moduleLocation, "EnableHomogenization",  false, Config.EnableHomogenization);

    Config.EnableMacPhersonSrolovitz = FileInterface::ReadParameterB(inp, moduleLocation, "EnableMacPhersonSrolovitz", false, Config.EnableMacPhersonSrolovitz);
    Config.EnableSubVoxelRefinement  = FileInterface::ReadParameterB(inp, moduleLocation, "EnableSubVoxelRefinement",  false, Config.EnableSubVoxelRefinement);
    Config.TaubinSmoothIterations    = FileInterface::ReadParameterI(inp, moduleLocation, "TaubinSmoothIterations",    false, Config.TaubinSmoothIterations);
    Config.EnableMedialAxis          = FileInterface::ReadParameterB(inp, moduleLocation, "EnableMedialAxis",          false, Config.EnableMedialAxis);
    Config.Enable5DGBCD              = FileInterface::ReadParameterB(inp, moduleLocation, "Enable5DGBCD",              false, Config.Enable5DGBCD);
    Config.EnableHerringInversion    = FileInterface::ReadParameterB(inp, moduleLocation, "EnableHerringInversion",    false, Config.EnableHerringInversion);
    Config.LowMemoryMode             = FileInterface::ReadParameterB(inp, moduleLocation, "LowMemoryMode",             false, Config.LowMemoryMode);

    Config.ExportCSV             = FileInterface::ReadParameterB(inp, moduleLocation, "ExportCSV",             false, Config.ExportCSV);
    Config.ExportJSON            = FileInterface::ReadParameterB(inp, moduleLocation, "ExportJSON",            false, Config.ExportJSON);
    Config.ExportVTK             = FileInterface::ReadParameterB(inp, moduleLocation, "ExportVTK",             false, Config.ExportVTK);
    Config.ExportPVD             = FileInterface::ReadParameterB(inp, moduleLocation, "ExportPVD",             false, Config.ExportPVD);
    Config.ExportXDMF            = FileInterface::ReadParameterB(inp, moduleLocation, "ExportXDMF",            false, Config.ExportXDMF);
    Config.ExportDREAM3D         = FileInterface::ReadParameterB(inp, moduleLocation, "ExportDREAM3D",         false, Config.ExportDREAM3D);
    Config.ExportEBSD_MTEX       = FileInterface::ReadParameterB(inp, moduleLocation, "ExportEBSD_MTEX",       false, Config.ExportEBSD_MTEX);
    Config.ExportEBSD_ANG        = FileInterface::ReadParameterB(inp, moduleLocation, "ExportEBSD_ANG",        false, Config.ExportEBSD_ANG);
    Config.ExportEBSD_CTF        = FileInterface::ReadParameterB(inp, moduleLocation, "ExportEBSD_CTF",        false, Config.ExportEBSD_CTF);
    Config.ExportGraphML         = FileInterface::ReadParameterB(inp, moduleLocation, "ExportGraphML",         false, Config.ExportGraphML);
    Config.ExportSurfaceMeshVTP  = FileInterface::ReadParameterB(inp, moduleLocation, "ExportSurfaceMeshVTP",  false, Config.ExportSurfaceMeshVTP);
    Config.ExportSurfaceMeshSTL  = FileInterface::ReadParameterB(inp, moduleLocation, "ExportSurfaceMeshSTL",  false, Config.ExportSurfaceMeshSTL);
    Config.ExportSkeletonVTP     = FileInterface::ReadParameterB(inp, moduleLocation, "ExportSkeletonVTP",     false, Config.ExportSkeletonVTP);

    Config.AnalysisInterval      = FileInterface::ReadParameterI(inp, moduleLocation, "AnalysisInterval",      false, Config.AnalysisInterval);
    Config.HistogramBins         = FileInterface::ReadParameterI(inp, moduleLocation, "HistogramBins",         false, Config.HistogramBins);
    Config.ISDBins               = FileInterface::ReadParameterI(inp, moduleLocation, "ISDBins",               false, Config.ISDBins);
    Config.CSLMaxSigma           = FileInterface::ReadParameterI(inp, moduleLocation, "CSLMaxSigma",           false, Config.CSLMaxSigma);
    Config.UsePalumboAust        = FileInterface::ReadParameterB(inp, moduleLocation, "UsePalumboAust",        false, Config.UsePalumboAust);
    Config.HCP_c_over_a          = FileInterface::ReadParameterD(inp, moduleLocation, "HCP_c_over_a",          false, Config.HCP_c_over_a);
    Config.SlipSystemMode        = FileInterface::ReadParameterK(inp, moduleLocation, "SlipSystemMode",        false, Config.SlipSystemMode);
    Config.LAGBThresholdDeg      = FileInterface::ReadParameterD(inp, moduleLocation, "LAGBThresholdDeg",      false, Config.LAGBThresholdDeg);
    Config.HabitPlaneTolDeg      = FileInterface::ReadParameterD(inp, moduleLocation, "HabitPlaneTolDeg",      false, Config.HabitPlaneTolDeg);
    Config.TextureCompTolDeg     = FileInterface::ReadParameterD(inp, moduleLocation, "TextureCompTolDeg",     false, Config.TextureCompTolDeg);
    Config.MinGrainVolumeCells   = FileInterface::ReadParameterD(inp, moduleLocation, "MinGrainVolumeCells",   false, Config.MinGrainVolumeCells);
    Config.KAMCutoffDeg          = FileInterface::ReadParameterD(inp, moduleLocation, "KAMCutoffDeg",          false, Config.KAMCutoffDeg);
    Config.KAMShell              = FileInterface::ReadParameterI(inp, moduleLocation, "KAMShell",              false, Config.KAMShell);
    Config.BurgersVector         = FileInterface::ReadParameterD(inp, moduleLocation, "BurgersVector",         false, Config.BurgersVector);
    Config.DendriteGrowthAxis    = FileInterface::ReadParameterI(inp, moduleLocation, "DendriteGrowthAxis",    false, Config.DendriteGrowthAxis);
    Config.TargetTransformPhase  = FileInterface::ReadParameterI(inp, moduleLocation, "TargetTransformPhase",  false, Config.TargetTransformPhase);
    Config.OutputSubDir          = FileInterface::ReadParameterF(inp, moduleLocation, "OutputSubDir",          false, Config.OutputSubDir);

    ConsoleOutput::WriteLine();
    ConsoleOutput::WriteBlankLine();
}

MicrostructureSnapshot MicrostructureAnalyzer::Analyze(const PhaseField& Phase,
                                                       const BoundaryConditions* BC,
                                                       int tStep,
                                                       double time,
                                                       const Crystallography* CR,
                                                       const SymmetryVariants* SV,
                                                       const Orientations* OR,
                                                       const Composition* Cx,
                                                       const ElasticProperties* EP,
                                                       const Temperature* Tx,
                                                       const MassDensity* MD)
{
    MicrostructureSnapshot snap;
    snap.TimeStep = tStep;
    snap.Time     = time;
    snap.Grid     = Phase.Grid;

    if (Config.EnableMorphology)
    {
        snap.Morphology    = GrainMorphologyAnalyzer::Analyze(Phase, BC, Config);
        snap.HasMorphology = true;
    }

    if (Config.EnableTopology)
    {
        snap.Topology    = GrainTopologyAnalyzer::Analyze(Phase, BC,
                               snap.HasMorphology ? &snap.Morphology : nullptr, Config);
        snap.HasTopology = true;
    }

    if (Config.EnableCrystallography)
    {
        snap.Crystallography = CrystallographyAnalyzer::Analyze(Phase, CR, SV, OR, BC,
                                   snap.HasMorphology ? &snap.Morphology : nullptr,
                                   snap.HasTopology   ? &snap.Topology   : nullptr,
                                   Config);
        snap.HasCrystallography = true;
    }

    if (Config.EnableInterfaceGeom)
    {
        snap.InterfaceGeom    = InterfaceGeometryAnalyzer::Analyze(Phase, BC, Config);
        snap.HasInterfaceGeom = true;
    }

    if (Config.EnableSpatialStats)
    {
        snap.SpatialStats    = SpatialStatisticsAnalyzer::Analyze(Phase, BC,
                                   snap.HasMorphology ? &snap.Morphology : nullptr, Config);
        snap.HasSpatialStats = true;
    }

    if (Config.EnableTracking && snap.HasMorphology)
    {
        if (!Config.TrackerCheckpointFile.empty() && Tracker.Summary().Trajectories.empty())
        {
            Tracker.ReadCheckpoint(Config.TrackerCheckpointFile);
        }
        snap.Tracking    = Tracker.Update(tStep, time, Phase, snap.Morphology,
                               snap.HasTopology ? &snap.Topology : nullptr, BC, Config);
        snap.HasTracking = true;
        if (!Config.TrackerCheckpointFile.empty())
        {
            Tracker.WriteCheckpoint(Config.TrackerCheckpointFile);
        }
    }

    if (Config.EnableInterfaceGeom && Config.EnableMacPhersonSrolovitz && Phase.Grid.Active() == 3)
    {
        snap.InterfaceGeom.MacPhersonSrolovitz = InterfaceGeometryAnalyzer::ComputeMacPhersonSrolovitz(
            Phase,
            snap.HasTopology   ? &snap.Topology   : nullptr,
            snap.HasMorphology ? &snap.Morphology : nullptr,
            snap.HasTracking   ? &snap.Tracking   : nullptr,
            BC, Config);
    }

    if (Config.EnableCoupledFields && (Cx || EP || Tx || MD || Config.HasGasPhase))
    {
        snap.CoupledFields = CoupledFieldAnalyzer::Analyze(Phase, Cx, EP, Tx, MD, BC,
                                 snap.HasInterfaceGeom ? &snap.InterfaceGeom : nullptr, Config);
        snap.HasCoupledFields = snap.CoupledFields.HasComposition || snap.CoupledFields.HasMechanics
                             || snap.CoupledFields.HasTemperature || snap.CoupledFields.HasSintering;
    }

    if (Config.EnableHomogenization)
    {
        snap.Homogenization    = HomogenizationAnalyzer::Analyze(Phase, Config);
        snap.HasHomogenization = snap.Homogenization.HasConductivity || snap.Homogenization.HasElasticity;
    }

    // Output generation
    std::string outDir = OutputBaseDir;
    if (!outDir.empty() && outDir.back() != '/' && outDir.back() != '\\') outDir += "/";
    outDir += Config.OutputSubDir;
    if (MicrostructureUtils::IsRootRank()) MicrostructureUtils::EnsureDirectory(outDir);

    auto makeName = [&](const std::string& stem, const std::string& ext) -> std::string
    {
        std::ostringstream oss;
        oss << outDir;
        if (!outDir.empty() && outDir.back() != '/' && outDir.back() != '\\') oss << "/";
        oss << stem << "_" << std::setw(8) << std::setfill('0') << tStep << ext;
        return oss.str();
    };

    if (Config.ExportCSV)
    {
        MicrostructureIO::WriteAllCSV(snap, outDir);
        MicrostructureIO::AppendSummaryCSV(snap, outDir + "/MicrostructureSummary.csv", !SummaryHeaderWritten);
        SummaryHeaderWritten = true;
    }
    if (Config.ExportJSON)
    {
        MicrostructureIO::WriteJSONReport(snap, makeName("MicrostructureReport", ".json"));
    }
    if (Config.ExportGraphML && snap.HasTopology)
    {
        MicrostructureIO::WriteGraphML(snap, makeName("GrainNetwork", ".graphml"));
    }
    if (Config.ExportEBSD_MTEX)
    {
        MicrostructureIO::WriteEBSD_MTEX(Phase, makeName("EBSD_MTEX", ".dat"), SV, OR, false,
                                         Config.EBSDSliceAxis, Config.EBSDSlicePosition, Phase.Grid.dx);
    }
    if (Config.ExportEBSD_ANG)
    {
        MicrostructureIO::WriteEBSD_ANG(Phase, makeName("EBSD", ".ang"), CR, SV, OR,
                                        Config.EBSDSliceAxis, Config.EBSDSlicePosition);
    }
    if (Config.ExportEBSD_CTF)
    {
        MicrostructureIO::WriteEBSD_CTF(Phase, makeName("EBSD", ".ctf"), CR, SV, OR,
                                        Config.EBSDSliceAxis, Config.EBSDSlicePosition);
    }
    if (Config.ExportVTK && SettingsPtr)
    {
        MicrostructureIO::WriteMultiFieldVTK(Phase, *SettingsPtr, snap, CR, SV, OR);
        if (Config.ExportPVD)
        {
            std::ostringstream rel;
            rel << "MicrostructureAnalysis_" << std::setw(8) << std::setfill('0') << tStep << ".vts";
            MicrostructureIO::UpdatePVDCollection(SettingsPtr->VTKDir + "/MicrostructureFields.pvd", time, rel.str());
        }
    }
    if (Config.ExportXDMF)
    {
        MicrostructureIO::WriteXDMF(Phase, snap, makeName("Microstructure", ".xdmf"));
    }
    if (Config.ExportDREAM3D)
    {
        MicrostructureIO::WriteDREAM3D(Phase, snap, makeName("Microstructure", ".dream3d"), SV);
    }
    if ((Config.ExportSurfaceMeshVTP || Config.ExportSurfaceMeshSTL) && Phase.Grid.Active() == 3)
    {
        auto mesh = MicrostructureIO::ExtractPhaseSurfaceMesh(Phase, Config.SolidPhaseIndex, Config.InterfaceThreshold);
        if (!mesh.Triangles.empty())
        {
            if (Config.EnableSubVoxelRefinement)
            {
                InterfaceGeometryAnalyzer::SmoothMeshTaubin(mesh, Config.TaubinSmoothIterations);
            }
            if (Config.ExportSurfaceMeshVTP)
            {
                std::ostringstream stem;
                stem << outDir;
                if (!outDir.empty() && outDir.back() != '/' && outDir.back() != '\\') stem << "/";
                stem << "InterfaceMesh_" << std::setw(8) << std::setfill('0') << tStep;
                if (MicrostructureUtils::MPISize() > 1)
                {
                    MicrostructureIO::WriteParallelSurfaceMeshPVTP(mesh, stem.str());
                    if (Config.ExportPVD)
                    {
                        std::ostringstream rel;
                        rel << "InterfaceMesh_" << std::setw(8) << std::setfill('0') << tStep << ".pvtp";
                        MicrostructureIO::UpdatePVDCollection(outDir + "/InterfaceMeshes.pvd", time, rel.str());
                    }
                }
                else
                {
                    MicrostructureIO::WriteSurfaceMeshVTP(mesh, stem.str() + ".vtp");
                    if (Config.ExportPVD)
                    {
                        std::ostringstream rel;
                        rel << "InterfaceMesh_" << std::setw(8) << std::setfill('0') << tStep << ".vtp";
                        MicrostructureIO::UpdatePVDCollection(outDir + "/InterfaceMeshes.pvd", time, rel.str());
                    }
                }
            }
            if (Config.ExportSurfaceMeshSTL)
            {
                MicrostructureIO::WriteSurfaceMeshSTL(mesh, makeName("InterfaceMesh", ".stl"));
            }
        }
    }
    if (Config.ExportSkeletonVTP && snap.HasSpatialStats)
    {
        for (const auto& ma : snap.SpatialStats.MedialAxes)
        {
            if (ma.Available)
            {
                std::ostringstream stem;
                stem << "MedialAxis_P" << ma.PhaseIndex;
                MicrostructureIO::WriteSkeletonVTP(ma, makeName(stem.str(), ".vtp"));
            }
        }
    }

    LastSnapshot = snap;
    return snap;
}

void MicrostructureAnalyzer::PrintSummary(const MicrostructureSnapshot& snap) const
{
    if (!MicrostructureUtils::IsRootRank()) return;
    ConsoleOutput::WriteLineInsert("Microstructure Analysis Summary (tStep=" + std::to_string(snap.TimeStep) + ")");
    if (snap.HasMorphology)
    {
        ConsoleOutput::WriteStandard("Active grains", snap.Morphology.TotalActiveGrains);
        ConsoleOutput::WriteStandard("Mean equiv diameter", snap.Morphology.DiameterStats.Mean);
        ConsoleOutput::WriteStandard("Vol-weighted diameter", snap.Morphology.DiameterStats.WeightedMean);
        ConsoleOutput::WriteStandard("Mean aspect ratio (a/c)", snap.Morphology.AspectRatioStats.Mean);
        ConsoleOutput::WriteStandard("Mean sphericity", snap.Morphology.SphericityStats.Mean);
        ConsoleOutput::WriteStandard("Specific surface area S_V", snap.Morphology.TotalSpecificSurfaceArea);
        ConsoleOutput::WriteStandard("ASTM E112 MLI", snap.Morphology.Intercepts.MLI_Mean);
    }
    if (snap.HasTopology)
    {
        ConsoleOutput::WriteStandard("Grain boundaries", snap.Topology.NumBoundaries);
        ConsoleOutput::WriteStandard("Triple junctions", snap.Topology.NumTripleJunctions);
        ConsoleOutput::WriteStandard("Mean coordination", snap.Topology.CoordinationStats.Mean);
        ConsoleOutput::WriteStandard("Mean dihedral angle [deg]", snap.Topology.MeanDihedralAngleDeg);
    }
    if (snap.HasCrystallography)
    {
        ConsoleOutput::WriteStandard("Mean disorientation [deg]", snap.Crystallography.MeanDisorientationDeg);
        ConsoleOutput::WriteStandard("HAGB / LAGB area frac", std::to_string(snap.Crystallography.HAGBAreaFrac) + " / " + std::to_string(snap.Crystallography.LAGBAreaFrac));
        ConsoleOutput::WriteStandard("CSL / Sigma3 area frac", std::to_string(snap.Crystallography.TotalCSLAreaFrac) + " / " + std::to_string(snap.Crystallography.Sigma3AreaFrac));
        ConsoleOutput::WriteStandard("Texture index J", snap.Crystallography.ODF.TextureIndexJ);
    }
    if (snap.HasHomogenization)
    {
        if (snap.Homogenization.HasConductivity)
            ConsoleOutput::WriteStandard("Effective conductivity (iso)", snap.Homogenization.Conductivity.IsotropicAverage);
        if (snap.Homogenization.HasElasticity)
        {
            ConsoleOutput::WriteStandard("Effective Bulk / Shear [Pa]",
                std::to_string(snap.Homogenization.Elasticity.BulkModulus) + " / "
                + std::to_string(snap.Homogenization.Elasticity.ShearModulus));
        }
    }
    ConsoleOutput::WriteLine();
}

} // namespace openphase
