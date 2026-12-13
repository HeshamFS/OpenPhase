/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Multi-Rank MPI Equivalence Test for OpenPhase Microstructure Analysis Suite v2.
 *  Runs identical 3D Gyroid + 3D Laminate + 3D Polycrystal benchmarks on 1 rank and N ranks
 *  (mpirun -np 4) and verifies exact numerical equivalence across all distributed modules:
 *    - GrainMorphologyAnalyzer (global volumes, centroids, MLI)
 *    - GrainTopologyAnalyzer (global RAG, boundary areas, triple junctions across X-slabs)
 *    - InterfaceGeometryAnalyzer (exact cubical Euler characteristic chi=-32, W0/W1/W2, parallel .pvtp)
 *    - SpatialStatisticsAnalyzer (distributed FFTW3-MPI S2(r) and S(k))
 *    - HomogenizationAnalyzer (distributed FFTW3-MPI K_eff and C_eff)
 */

#include "Settings.h"
#include "BoundaryConditions.h"
#include "PhaseField.h"
#include "Crystallography.h"
#include "Tools/MicrostructureAnalysis.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

using namespace openphase;

namespace
{
void Init3DPeriodic(Settings& S, BoundaryConditions& BC, PhaseField& Phi,
                    int Nx, int Ny, int Nz, size_t nPhases)
{
    S.Initialize();
    S.Grid.SetDimensions(Nx, Ny, Nz);
    S.Grid.dx = 1.0e-6;
    S.Grid.iWidth = 4.0;
    S.Grid.Eta = S.Grid.iWidth * S.Grid.dx;
    S.Grid.Bcells = 2;
    S.Nphases = nPhases;
    S.Ncomp = 2;
    S.ElementNames = {"AL", "CU"};
    S.PhaseAggregateStates.assign(nPhases, AggregateStates::Solid);
    S.PhaseEquilibriumDensities.assign(nPhases, 1.0);
    S.Nvariants.assign(nPhases, 1);
    S.PhaseNames.clear();
    for (size_t p = 0; p < nPhases; ++p) S.PhaseNames.push_back("Phase" + std::to_string(p));

    BC.Initialize(S);
    BC.BC0X = BoundaryConditionTypes::Periodic;
    BC.BCNX = BoundaryConditionTypes::Periodic;
    BC.BC0Y = BoundaryConditionTypes::Periodic;
    BC.BCNY = BoundaryConditionTypes::Periodic;
    BC.BC0Z = BoundaryConditionTypes::Periodic;
    BC.BCNZ = BoundaryConditionTypes::Periodic;
#ifdef MPI_PARALLEL
    BC.MPIperiodicX = true;
    BC.MPIperiodicY = true;
    BC.MPIperiodicZ = true;
#endif
    Phi.Initialize(S);
    std::stringstream empty;
    Phi.ReadInput(empty);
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
    std::string outFile = (argc > 1) ? argv[1] : "";
    const int nRanks = MicrostructureUtils::MPISize();
    const bool isRoot = MicrostructureUtils::IsRootRank();

    // 1. 3D 2x2x2 Gyroid minimal surface (32x32x32)
    Settings S1; BoundaryConditions BC1; PhaseField Phi1;
    Init3DPeriodic(S1, BC1, Phi1, 32, 32, 32, 2);
    size_t p0 = Phi1.PlantGrainNucleus(0, 0, 0, 0);
    size_t p1 = Phi1.PlantGrainNucleus(1, 0, 0, 0);
    const double twoPi = 2.0 * Pi;
    for (int i = 0; i < Phi1.Grid.Nx; ++i)
    for (int j = 0; j < Phi1.Grid.Ny; ++j)
    for (int k = 0; k < Phi1.Grid.Nz; ++k)
    {
        const double gx = 2.0 * twoPi * (i + Phi1.Grid.OffsetX + 0.5) / Phi1.Grid.TotalNx;
        const double gy = 2.0 * twoPi * (j + Phi1.Grid.OffsetY + 0.5) / Phi1.Grid.TotalNy;
        const double gz = 2.0 * twoPi * (k + Phi1.Grid.OffsetZ + 0.5) / Phi1.Grid.TotalNz;
        const double g  = std::sin(gx)*std::cos(gy) + std::sin(gy)*std::cos(gz) + std::sin(gz)*std::cos(gx);
        const double v  = 0.5 * (1.0 + std::tanh(g / 0.35));
        Phi1.Fields(i, j, k).clear();
        if (v > 1.0e-9) Phi1.Fields(i, j, k).set_value(p0, v);
        if (1.0 - v > 1.0e-9) Phi1.Fields(i, j, k).set_value(p1, 1.0 - v);
    }
    Phi1.Finalize(BC1);

    MicrostructureConfig cfg;
    auto m1   = GrainMorphologyAnalyzer::Analyze(Phi1, &BC1, cfg);
    auto g1   = InterfaceGeometryAnalyzer::Analyze(Phi1, &BC1, cfg);
    auto s2_1 = SpatialStatisticsAnalyzer::ComputeTwoPointCorrelation(Phi1, 0, 0);
    auto sk_1 = SpatialStatisticsAnalyzer::ComputeStructureFactor(Phi1, 0);

    // Parallel .pvtp mesh export test
    if (isRoot) MicrostructureUtils::EnsureDirectory("TestOutMPI");
#ifdef MPI_PARALLEL
    OP_MPI_Barrier(OP_MPI_COMM_WORLD);
#endif
    auto locMesh = MicrostructureIO::ExtractPhaseSurfaceMesh(Phi1, 0, 0.5);
    MicrostructureIO::WriteParallelSurfaceMeshPVTP(locMesh, "TestOutMPI/GyroidMPI");

    // 2. 3D Layered Laminate along X (32x16x16) for distributed FFTW-MPI Homogenization
    Settings S2; BoundaryConditions BC2; PhaseField Phi2;
    Init3DPeriodic(S2, BC2, Phi2, 32, 16, 16, 2);
    size_t l0 = Phi2.PlantGrainNucleus(0, 0, 0, 0);
    size_t l1 = Phi2.PlantGrainNucleus(1, 0, 0, 0);
    for (int i = 0; i < Phi2.Grid.Nx; ++i)
    for (int j = 0; j < Phi2.Grid.Ny; ++j)
    for (int k = 0; k < Phi2.Grid.Nz; ++k)
    {
        int gx = i + Phi2.Grid.OffsetX;
        Phi2.Fields(i, j, k).clear();
        Phi2.Fields(i, j, k).set_value((gx < 16) ? l0 : l1, 1.0);
    }
    Phi2.Finalize(BC2);
    auto kHom = HomogenizationAnalyzer::ComputeEffectiveConductivity(Phi2, {10.0, 100.0}, 200, 1.0e-7);
    auto eHom = HomogenizationAnalyzer::ComputeEffectiveElasticity(Phi2, {70e9, 210e9}, {26e9, 100e9}, 200, 1.0e-5);

    // 3. 3D 4-grain periodic polycrystal (quadrants in X-Y) spanning MPI X-slab boundaries
    Settings S3; BoundaryConditions BC3; PhaseField Phi3;
    Init3DPeriodic(S3, BC3, Phi3, 32, 32, 16, 1);
    size_t qg[4];
    for (int m = 0; m < 4; ++m) qg[m] = Phi3.PlantGrainNucleus(0, 0, 0, 0);
    for (int i = 0; i < Phi3.Grid.Nx; ++i)
    for (int j = 0; j < Phi3.Grid.Ny; ++j)
    for (int k = 0; k < Phi3.Grid.Nz; ++k)
    {
        int gx = i + Phi3.Grid.OffsetX;
        int gy = j + Phi3.Grid.OffsetY;
        int qid = (gx >= 16 ? 1 : 0) + (gy >= 16 ? 2 : 0);
        Phi3.Fields(i, j, k).clear();
        Phi3.Fields(i, j, k).set_value(qg[qid], 1.0);
    }
    Phi3.Finalize(BC3);
    auto m3 = GrainMorphologyAnalyzer::Analyze(Phi3, &BC3, cfg);
    auto t3 = GrainTopologyAnalyzer::Analyze(Phi3, &BC3, &m3, cfg);

    if (isRoot)
    {
        std::ostringstream oss;
        oss << std::setprecision(12);
        oss << "ranks " << nRanks << "\n"
            << "gyroid_vf0 " << m1.PhaseVolumeFractions[0] << "\n"
            << "gyroid_chi " << g1.PhaseMinkowski[0].W3_EulerChar << "\n"
            << "gyroid_W1 "  << g1.PhaseMinkowski[0].W1_SurfaceArea << "\n"
            << "gyroid_S2_0 " << (s2_1.S2_Radial.empty() ? 0.0 : s2_1.S2_Radial[0]) << "\n"
            << "gyroid_S2_3 " << (s2_1.S2_Radial.size() > 3 ? s2_1.S2_Radial[3] : 0.0) << "\n"
            << "gyroid_kmax " << sk_1.PeakWavenumber << "\n"
            << "hom_Kxx " << kHom.EffectiveTensor(0, 0) << "\n"
            << "hom_Kyy " << kHom.EffectiveTensor(1, 1) << "\n"
            << "hom_Kbulk " << eHom.BulkModulus << "\n"
            << "hom_Gshear " << eHom.ShearModulus << "\n"
            << "poly_grains " << m3.TotalActiveGrains << "\n"
            << "poly_meanD " << m3.DiameterStats.Mean << "\n"
            << "poly_bounds " << t3.NumBoundaries << "\n"
            << "poly_quads " << t3.NumQuadPoints << "\n";

        std::cout << oss.str();
        if (!outFile.empty())
        {
            std::ofstream f(outFile);
            f << oss.str();
        }
    }

#ifdef MPI_PARALLEL
    }
    OP_MPI_Finalize();
#endif
    return EXIT_SUCCESS;
}
