/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Standalone offline microstructure post-processor CLI.
 *  Reads saved RawData/PhaseField_*.dat (and optional Orientations, Composition,
 *  ElasticProperties, Temperature, MassDensity) and runs the full OpenPhase
 *  Microstructure Analysis Suite without recompiling any simulation.
 *
 *  Usage:
 *    ./MicrostructurePostProcess [--input ProjectInput.opi] [--steps start:stride:end]
 *                                [--dt 1.0] [--ebsd-ang] [--ebsd-ctf] [--ebsd-mtex]
 *                                [--graphml] [--mesh-vtp] [--mesh-stl] [--no-vtk]
 *                                [--no-spatial] [--out-dir MicrostructurePost/]
 */

#include "Settings.h"
#include "BoundaryConditions.h"
#include "PhaseField.h"
#include "Crystallography.h"
#include "SymmetryVariants.h"
#include "Orientations.h"
#include "Composition.h"
#include "ElasticProperties.h"
#include "Temperature.h"
#include "MassDensity.h"
#include "Tools/MicrostructureAnalysis.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

using namespace openphase;

namespace
{
void PrintUsage()
{
    std::cout << "OpenPhase Microstructure Post-Processor CLI\n"
              << "Usage: MicrostructurePostProcess [options]\n"
              << "  --input <file>          ProjectInput.opi path (default: ProjectInput.opi)\n"
              << "  --steps <s:step:e>      Explicit time step range (default: auto-discover RawData/PhaseField_*.dat)\n"
              << "  --dt <val>              Physical time per step (default: 1.0)\n"
              << "  --ebsd-ang              Export TSL/EDAX .ang EBSD slices\n"
              << "  --ebsd-ctf              Export Oxford/Channel5 .ctf EBSD slices\n"
              << "  --ebsd-mtex             Export MTEX quaternion/Euler .dat files\n"
              << "  --graphml               Export Grain Boundary Network GraphML\n"
              << "  --mesh-vtp              Export Marching-Tetrahedra surface mesh (.vtp / .pvtp)\n"
              << "  --mesh-stl              Export Marching-Tetrahedra surface mesh (.stl)\n"
              << "  --pvd                   Write ParaView .pvd time-series collection\n"
              << "  --xdmf                  Export XDMF 3.0 (.xdmf + .bin) datasets\n"
              << "  --dream3d               Export DREAM.3D data bundle (.dream3d.json + .bin)\n"
              << "  --medial-axis           Compute 3D/2D homotopic medial axis & export .vtp\n"
              << "  --macpherson            Compute 3D MacPherson-Srolovitz mean-width law\n"
              << "  --subvoxel              Enable sub-voxel smoothing & Taubin mesh curvature\n"
              << "  --low-memory            Release heavy 3D scratch fields immediately\n"
              << "  --report                Auto-generate publication figures & HTML dashboard\n"
              << "  --no-vtk                Disable multi-field VTK .vts export\n"
              << "  --no-spatial            Skip FFTW/EDT spatial statistics\n"
              << "  --out-dir <dir>         Output subdirectory under TextData/ (default: MicrostructureAnalysis/)\n"
              << "  --help                  Show this help\n";
}

std::vector<int> DiscoverSteps(const std::string& rawDir)
{
    std::vector<int> steps;
    std::error_code ec;
    if (!std::filesystem::exists(rawDir, ec)) return steps;
    std::regex rx(R"(PhaseField_(\d+)\.dat)");
    for (const auto& entry : std::filesystem::directory_iterator(rawDir, ec))
    {
        if (!entry.is_regular_file()) continue;
        std::string name = entry.path().filename().string();
        std::smatch m;
        if (std::regex_match(name, m, rx))
        {
            steps.push_back(std::stoi(m[1].str()));
        }
    }
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    return steps;
}
} // anonymous namespace

int main(int argc, char* argv[])
{
#ifdef MPI_PARALLEL
    int provided = 0;
    OP_MPI_Init_thread(&argc, &argv, OP_MPI_THREAD_FUNNELED, &provided);
    OP_MPI_Comm_rank(OP_MPI_COMM_WORLD, &MPI_RANK);
    OP_MPI_Comm_size(OP_MPI_COMM_WORLD, &MPI_SIZE);
    {
#endif
    std::string inputFile = "ProjectInput.opi";
    std::string stepsArg;
    double dt = 1.0;

    bool flagANG = false, flagCTF = false, flagMTEX = false;
    bool flagGraphML = false, flagVTP = false, flagSTL = false;
    bool flagPVD = false, flagXDMF = false, flagDREAM3D = false;
    bool flagMedial = false, flagMS = false, flagSubVoxel = false;
    bool flagLowMem = false, flagReport = false;
    bool flagNoVTK = false, flagNoSpatial = false;
    std::string outSubDir;

    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { PrintUsage(); return EXIT_SUCCESS; }
        else if (a == "--input" && i + 1 < argc)   inputFile = argv[++i];
        else if (a == "--steps" && i + 1 < argc)   stepsArg  = argv[++i];
        else if (a == "--dt"    && i + 1 < argc)   dt        = std::stod(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) outSubDir = argv[++i];
        else if (a == "--ebsd-ang")    flagANG       = true;
        else if (a == "--ebsd-ctf")    flagCTF       = true;
        else if (a == "--ebsd-mtex")   flagMTEX      = true;
        else if (a == "--graphml")     flagGraphML   = true;
        else if (a == "--mesh-vtp")    flagVTP       = true;
        else if (a == "--mesh-stl")    flagSTL       = true;
        else if (a == "--pvd")         flagPVD       = true;
        else if (a == "--xdmf")        flagXDMF      = true;
        else if (a == "--dream3d")     flagDREAM3D   = true;
        else if (a == "--medial-axis") flagMedial    = true;
        else if (a == "--macpherson")  flagMS        = true;
        else if (a == "--subvoxel")    flagSubVoxel  = true;
        else if (a == "--low-memory")  flagLowMem    = true;
        else if (a == "--report")      flagReport    = true;
        else if (a == "--no-vtk")      flagNoVTK     = true;
        else if (a == "--no-spatial")  flagNoSpatial = true;
    }

    Settings OPSettings(inputFile);
    BoundaryConditions BC(OPSettings, inputFile);
    PhaseField Phi(OPSettings, inputFile);
    Crystallography CR(OPSettings, inputFile);
    MicrostructureAnalyzer MA(OPSettings, inputFile);

    if (flagANG)       MA.Config.ExportEBSD_ANG            = true;
    if (flagCTF)       MA.Config.ExportEBSD_CTF            = true;
    if (flagMTEX)      MA.Config.ExportEBSD_MTEX           = true;
    if (flagGraphML)   MA.Config.ExportGraphML             = true;
    if (flagVTP)       MA.Config.ExportSurfaceMeshVTP      = true;
    if (flagSTL)       MA.Config.ExportSurfaceMeshSTL      = true;
    if (flagPVD)       MA.Config.ExportPVD                 = true;
    if (flagXDMF)      MA.Config.ExportXDMF                = true;
    if (flagDREAM3D)   MA.Config.ExportDREAM3D             = true;
    if (flagMedial)  { MA.Config.EnableMedialAxis          = true; MA.Config.ExportSkeletonVTP = true; }
    if (flagMS)        MA.Config.EnableMacPhersonSrolovitz = true;
    if (flagSubVoxel)  MA.Config.EnableSubVoxelRefinement  = true;
    if (flagLowMem)    MA.Config.LowMemoryMode             = true;
    if (flagNoVTK)     MA.Config.ExportVTK                 = false;
    if (flagNoSpatial) MA.Config.EnableSpatialStats        = false;
    if (!outSubDir.empty()) MA.Config.OutputSubDir         = outSubDir;

    std::vector<int> steps;
    if (!stepsArg.empty())
    {
        int s = 0, st = 1, e = 0;
        if (sscanf(stepsArg.c_str(), "%d:%d:%d", &s, &st, &e) == 3 && st > 0)
        {
            for (int t = s; t <= e; t += st) steps.push_back(t);
        }
        else if (sscanf(stepsArg.c_str(), "%d:%d", &s, &e) == 2)
        {
            for (int t = s; t <= e; ++t) steps.push_back(t);
        }
        else
        {
            steps.push_back(std::stoi(stepsArg));
        }
    }
    else
    {
        steps = DiscoverSteps(OPSettings.RawDataDir);
    }

    if (steps.empty())
    {
        if (MicrostructureUtils::IsRootRank())
        {
            std::cerr << "No PhaseField raw data files found in '" << OPSettings.RawDataDir
                      << "'. Pass --steps or ensure RawData/PhaseField_*.dat exists.\n";
        }
        return EXIT_FAILURE;
    }

    if (MicrostructureUtils::IsRootRank())
    {
        std::cout << "Processing " << steps.size() << " snapshot(s) from " << OPSettings.RawDataDir << "...\n";
    }

    for (int tStep : steps)
    {
        if (!Phi.Read(OPSettings, BC, tStep))
        {
            if (MicrostructureUtils::IsRootRank())
                std::cerr << "Warning: could not read PhaseField at tStep=" << tStep << ", skipping.\n";
            continue;
        }
        auto snap = MA.Analyze(Phi, &BC, tStep, tStep * dt, &CR);
        MA.PrintSummary(snap);
    }

    if (flagReport && MicrostructureUtils::IsRootRank())
    {
        std::string reportDir = OPSettings.TextDir + "/" + MA.Config.OutputSubDir;
        // Locate pythonbindings/openphase_microstructure_viz.py relative to repo or cwd
        std::vector<std::string> candidates = {
            "pythonbindings/openphase_microstructure_viz.py",
            "../../pythonbindings/openphase_microstructure_viz.py",
            "../../../pythonbindings/openphase_microstructure_viz.py"
        };
        std::string scriptPath;
        for (const auto& c : candidates)
        {
            if (std::filesystem::exists(c)) { scriptPath = c; break; }
        }
        if (!scriptPath.empty())
        {
            std::string cmd = "python3 \"" + scriptPath + "\" \"" + reportDir + "\"";
            std::cout << "Generating publication figures & HTML dashboard: " << cmd << "\n";
            int rc = std::system(cmd.c_str());
            if (rc != 0)
            {
                std::cerr << "Warning: report generator exited with code " << rc << "\n";
            }
        }
        else
        {
            std::cerr << "Warning: could not locate openphase_microstructure_viz.py for --report.\n";
        }
    }

#ifdef MPI_PARALLEL
    }
    OP_MPI_Finalize();
#endif
    return EXIT_SUCCESS;
}
