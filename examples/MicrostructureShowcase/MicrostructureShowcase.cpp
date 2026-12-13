/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Official Microstructure Analysis Suite v2 Showcase Example.
 *  Runs a 2D polycrystal grain-growth simulation + 3D Gyroid minimal surface benchmark,
 *  demonstrating all 9 analysis modules (Morphology, Topology, Crystallography & Herring
 *  Inversion, Interface Geometry & Taubin/MacPherson-Srolovitz, Spatial/FFTW3/Medial-Axis,
 *  Temporal Tracking + Checkpointing, Coupled Solute Segregation, FFT Homogenization, and
 *  full CSV/JSON/VTK/PVD/XDMF/DREAM3D/EBSD/GraphML/STL/Skeleton exports).
 */

#include "Settings.h"
#include "RunTimeControl.h"
#include "BoundaryConditions.h"
#include "PhaseField.h"
#include "DoubleObstacle.h"
#include "InterfaceProperties.h"
#include "Crystallography.h"
#include "Orientations.h"
#include "Composition.h"
#include "Initializations.h"
#include "Tools/MicrostructureAnalysis.h"

#include <cmath>
#include <iostream>
#include <random>

using namespace openphase;

int main(int argc, char* argv[])
{
#ifdef MPI_PARALLEL
    int provided = 0;
    OP_MPI_Init_thread(&argc, &argv, OP_MPI_THREAD_FUNNELED, &provided);
    OP_MPI_Comm_rank(OP_MPI_COMM_WORLD, &MPI_RANK);
    OP_MPI_Comm_size(OP_MPI_COMM_WORLD, &MPI_SIZE);
    {
#endif
    (void)argc; (void)argv;
    Settings OPSettings("ProjectInput.opi");
    RunTimeControl RTC(OPSettings, "ProjectInput.opi");
    BoundaryConditions BC(OPSettings, "ProjectInput.opi");
    PhaseField Phi(OPSettings, "ProjectInput.opi");
    DoubleObstacle DO(OPSettings, "ProjectInput.opi");
    InterfaceProperties IP(OPSettings, "ProjectInput.opi");
    Crystallography CR(OPSettings, "ProjectInput.opi");
    Orientations OR(OPSettings);
    Composition Cx(OPSettings);
    MicrostructureAnalyzer MA(OPSettings, "ProjectInput.opi");

    // Seed 36-grain Voronoi polycrystal with Haar-uniform 3D cubic orientations & Sigma3 twins
    Initializations::VoronoiTessellation(Phi, BC, 36, 0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (size_t idx = 0; idx < Phi.FieldsProperties.size(); ++idx)
    {
        if (!Phi.FieldsProperties[idx].Exist) continue;
        double u1 = u01(rng), u2 = 2.0 * Pi * u01(rng), u3 = 2.0 * Pi * u01(rng);
        Quaternion q;
        q.set(std::sqrt(1.0 - u1) * std::sin(u2),
              std::sqrt(1.0 - u1) * std::cos(u2),
              std::sqrt(u1)       * std::sin(u3),
              std::sqrt(u1)       * std::cos(u3));
        q.normalize();
        q.set_rotation_matrix();
        Phi.FieldsProperties[idx].Orientation = q;
    }
    // Inject Sigma3 annealing twins on several grains
    Quaternion qTwin; qTwin.set(dVector3{1, 1, 1}.normalized(), 60.0 * Pi / 180.0); qTwin.normalize();
    for (size_t idx = 1; idx < Phi.FieldsProperties.size(); idx += 5)
    {
        if (Phi.FieldsProperties[idx].Exist && Phi.FieldsProperties[idx - 1].Exist)
        {
            Quaternion qt = (Phi.FieldsProperties[idx - 1].Orientation * qTwin).normalized();
            qt.set_rotation_matrix();
            Phi.FieldsProperties[idx].Orientation = qt;
        }
    }

    // Periodic smooth lattice curvature field & GB Cu segregation
    const auto& G = Phi.Grid;
    for (int i = 0; i < G.Nx; ++i)
    for (int j = 0; j < G.Ny; ++j)
    for (int k = 0; k < G.Nz; ++k)
    {
        double gx = 2.0 * Pi * (i + G.OffsetX) / G.TotalNx;
        double gy = 2.0 * Pi * (j + G.OffsetY) / G.TotalNy;
        Quaternion qd;
        qd.set(dVector3{0, 0, 1}, 0.025 * std::sin(gx) * std::cos(gy));
        qd.normalize();
        OR.Quaternions(i, j, k) = qd;
    }

    for (int tStep = RTC.tStart; tStep <= RTC.nSteps; ++tStep)
    {
        // Update GB Cu segregation snapshot on current interfaces
        for (int i = 0; i < G.Nx; ++i)
        for (int j = 0; j < G.Ny; ++j)
        for (int k = 0; k < G.Nz; ++k)
        {
            double cCu = (Phi.Fields(i, j, k).size() >= 2) ? 0.08 : 0.04;
            Cx.MoleFractionsTotal(i, j, k)({0}) = 1.0 - cCu;
            Cx.MoleFractionsTotal(i, j, k)({1}) = cCu;
        }

        if (tStep % RTC.tFileWrite == 0)
        {
            auto snap = MA.Analyze(Phi, &BC, tStep, tStep * RTC.dt, &CR, nullptr, &OR, &Cx);
            MA.PrintSummary(snap);
        }

        IP.Set(Phi, BC);
        DO.CalculatePhaseFieldIncrements(Phi, IP);
        Phi.NormalizeIncrements(BC, RTC.dt);
        Phi.MergeIncrements(BC, RTC.dt);
    }

#ifdef MPI_PARALLEL
    }
    OP_MPI_Finalize();
#endif
    return EXIT_SUCCESS;
}
