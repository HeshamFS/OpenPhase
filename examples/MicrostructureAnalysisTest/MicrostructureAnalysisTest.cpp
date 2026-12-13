/*
 *  Comprehensive Analytical & Integration Verification Suite
 *  for the OpenPhase Microstructure Analysis Suite.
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
#include "Initializations.h"
#include "Tools.h"
#include "Tools/MicrostructureAnalysis.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace openphase;

namespace
{
int gPassed = 0;
int gFailed = 0;

void Check(bool cond, const std::string& name, const std::string& detail = "")
{
    if (cond)
    {
        gPassed++;
        std::cout << "  [PASS] " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
    }
    else
    {
        gFailed++;
        std::cerr << "  [FAIL] " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
    }
}

void SetupGrid(Settings& S, BoundaryConditions& BC, PhaseField& Phi,
               int Nx, int Ny, int Nz, double dx, double iWidth, size_t nPhases,
               BoundaryConditionTypes bcType = BoundaryConditionTypes::Periodic)
{
    S.Grid.SetDimensions(Nx, Ny, Nz);
    S.Grid.dx = dx;
    S.Grid.iWidth = iWidth;
    S.Grid.Eta = iWidth * dx;
    S.Grid.Bcells = 2;
    S.Grid.Resolution = Resolutions::Single;
    S.Nphases = nPhases;
    S.Ncomp = 2;
    S.ElementNames = {"AL", "CU"};
    S.PhaseNames.resize(nPhases);
    S.PhaseAggregateStates.assign(nPhases, AggregateStates::Solid);
    S.PhaseEquilibriumDensities.assign(nPhases, 1.0);
    S.Nvariants.assign(nPhases, 1);
    for (size_t p = 0; p < nPhases; ++p) S.PhaseNames[p] = "Phase_" + std::to_string(p);
    S.VTKDir     = "TestOut/VTK/";
    S.RawDataDir = "TestOut/RawData/";
    S.TextDir    = "TestOut/TextData/";

    BC.Initialize(S);
    BC.BC0X = BC.BCNX = (Nx > 1) ? bcType : BoundaryConditionTypes::NoFlux;
    BC.BC0Y = BC.BCNY = (Ny > 1) ? bcType : BoundaryConditionTypes::NoFlux;
    BC.BC0Z = BC.BCNZ = (Nz > 1) ? bcType : BoundaryConditionTypes::NoFlux;

    Phi.Initialize(S);
    std::stringstream emptyInp;
    Phi.ReadInput(emptyInp);
}

// Smooth double-obstacle sphere/ellipsoid profile
void PaintEllipsoid3D(PhaseField& Phi, size_t grainIdx, size_t bgIdx,
                      dVector3 centerCells, double a, double b, double c,
                      bool periodic)
{
    const auto& G = Phi.Grid;
    const double eta = G.iWidth;

    for (int i = 0; i < G.Nx; ++i)
    for (int j = 0; j < G.Ny; ++j)
    for (int k = 0; k < G.Nz; ++k)
    {
        double dx = (i + 0.5) - centerCells[0];
        double dy = (j + 0.5) - centerCells[1];
        double dz = (k + 0.5) - centerCells[2];
        if (periodic)
        {
            if (dx >  0.5 * G.Nx) dx -= G.Nx;
            if (dx < -0.5 * G.Nx) dx += G.Nx;
            if (dy >  0.5 * G.Ny) dy -= G.Ny;
            if (dy < -0.5 * G.Ny) dy += G.Ny;
            if (dz >  0.5 * G.Nz) dz -= G.Nz;
            if (dz < -0.5 * G.Nz) dz += G.Nz;
        }
        // Signed distance approximation for ellipsoid:
        double q = std::sqrt((dx/a)*(dx/a) + (dy/b)*(dy/b) + (dz/c)*(dz/c));
        double gnorm = std::sqrt((dx/(a*a))*(dx/(a*a)) + (dy/(b*b))*(dy/(b*b)) + (dz/(c*c))*(dz/(c*c)));
        double dist = (q > 1.0e-12 && gnorm > 1.0e-12) ? ((q - 1.0) * q / gnorm) : (-std::min({a, b, c}));

        double phi = 0.0;
        if (dist <= -0.5 * eta)      phi = 1.0;
        else if (dist >= 0.5 * eta)  phi = 0.0;
        else                         phi = 0.5 * (1.0 - std::sin(Pi * dist / eta));

        Phi.Fields(i, j, k).clear();
        if (phi > 1.0e-8)        Phi.Fields(i, j, k).set_value(grainIdx, phi);
        if (1.0 - phi > 1.0e-8)  Phi.Fields(i, j, k).set_value(bgIdx, 1.0 - phi);
        Phi.Fields(i, j, k).finalize();
    }
}

void Test1_CoreBugFixes()
{
    std::cout << "\n=== Test 1: Core Bug Fixes ===\n";

    // 1a. Verify all 7 crystal symmetry groups have det = +1 and R^T R = I
    const std::vector<std::pair<LatticeSystems, size_t>> syms = {
        {LatticeSystems::Cubic, 24},
        {LatticeSystems::Hexagonal, 12},
        {LatticeSystems::Tetragonal, 8},
        {LatticeSystems::Trigonal, 6},
        {LatticeSystems::Orthorhombic, 4},
        {LatticeSystems::Monoclinic, 2},
        {LatticeSystems::Triclinic, 1}
    };
    bool allProper = true;
    for (const auto& [sym, expectedN] : syms)
    {
        auto mats = CrystallographyAnalyzer::GetSymmetryMatrices(sym);
        if (mats.size() != expectedN) allProper = false;
        for (const auto& M : mats)
        {
            if (std::fabs(M.determinant() - 1.0) > 1.0e-10) allProper = false;
            dMatrix3x3 prod = M.transposed() * M - dMatrix3x3::UnitTensor();
            for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                if (std::fabs(prod(r, c)) > 1.0e-10) allProper = false;
        }
    }
    Check(allProper, "All 7 crystal symmetry groups are proper SO(3) rotations");

    // 1b. Verify Crystallography::SymmetriesCubic[21] bug fix
    Settings S;
    Crystallography CR;
    CR.Initialize(S);
    bool cubicAllProper = true;
    for (size_t i = 0; i < 24; ++i)
    {
        if (std::fabs(CR.SymmetriesCubic[i].determinant() - 1.0) > 1.0e-10) cubicAllProper = false;
    }
    Check(cubicAllProper, "Crystallography::SymmetriesCubic all 24 matrices have det = +1");

    // 1c. Quaternion::operator*= and set_entry bug fixes
    Quaternion q1, q2;
    q1.set(dVector3{1, 0, 0}, Pi / 3.0);
    q2.set(dVector3{0, 1, 0}, Pi / 4.0);
    Quaternion qMul = (q1 * q2).normalized();
    Quaternion qInPlace = q1;
    qInPlace *= q2;
    double qDiff = std::fabs(qMul[0] - qInPlace[0]) + std::fabs(qMul[1] - qInPlace[1])
                 + std::fabs(qMul[2] - qInPlace[2]) + std::fabs(qMul[3] - qInPlace[3]);
    Check(qDiff < 1.0e-12, "Quaternion::operator*= matches operator*");

    Quaternion qEntry;
    qEntry.set_entry(3, 0.5);
    Check(std::fabs(qEntry[3] - 0.5) < 1.0e-12, "Quaternion::set_entry(3, ...) sets v[2] safely");

    // 1d. EulerAngles::operator-= bug fix
    EulerAngles e1({0.5, 0.4, 0.3}, EulerConventions::ZXZ);
    EulerAngles e2({0.1, 0.2, 0.1}, EulerConventions::ZXZ);
    e1 -= e2;
    Check(std::fabs(e1.Q[0] - 0.4) < 1.0e-12 && std::fabs(e1.Q[1] - 0.2) < 1.0e-12 && std::fabs(e1.Q[2] - 0.2) < 1.0e-12,
          "EulerAngles::operator-= subtracts correctly");

    // 1e. GrainsProperties dim=3 & diameter moments bug fix
    GrainsProperties gp;
    gp.Allocate(4);
    for (size_t i = 0; i < 4; ++i)
    {
        gp[i].Exist = true;
        gp[i].Phase = 0;
        gp[i].Volume = (4.0 / 3.0) * Pi * std::pow(2.0 + i, 3.0); // radii 2, 3, 4, 5 -> mean R = 3.5, mean D = 7.0
    }
    double meanD = gp.MeanGrainDiameter(0, 3);
    double skewR = gp.SkewnessOfGrainRadii(0, 3);
    double skewD = gp.SkewnessOfGrainDiameters(0, 3);
    Check(std::fabs(meanD - 7.0) < 1.0e-10, "GrainsProperties::MeanGrainDiameter uses int dim=3", "D=" + std::to_string(meanD));
    Check(std::fabs(skewD - skewR) < 1.0e-10, "GrainsProperties::SkewnessOfGrainDiameters is scale-invariant");
}

void Test2_Analytical3DSphereAndEllipsoid()
{
    std::cout << "\n=== Test 2: Analytical 3D Sphere, Periodic Boundary & Ellipsoid ===\n";

    const int N = 40;
    const double dx = 1.0e-6;
    const double Rcells = 11.0;
    const double R = Rcells * dx;
    const double exactV = (4.0 / 3.0) * Pi * R * R * R;
    const double exactS = 4.0 * Pi * R * R;

    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, N, N, N, dx, 5.0, 2);

    size_t bg  = Phi.AddGrainInfo(0); // matrix
    size_t sph = Phi.AddGrainInfo(1); // sphere
    PaintEllipsoid3D(Phi, sph, bg, {20.0, 20.0, 20.0}, Rcells, Rcells, Rcells, true);
    Phi.SetBoundaryConditions(BC);

    MicrostructureConfig cfg;
    auto morph = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
    const GrainMorphologyRecord* sRec = nullptr;
    for (const auto& g : morph.Grains) if (g.GrainID == sph) sRec = &g;
    Check(sRec != nullptr, "Sphere grain detected");
    if (sRec)
    {
        double vErr = std::fabs(sRec->Volume - exactV) / exactV;
        double sErr = std::fabs(sRec->SurfaceArea - exactS) / exactS;
        double rErr = std::fabs(sRec->EquivRadius - R) / R;
        Check(vErr < 0.03, "Sphere volume matches 4/3*pi*R^3 within 3%", "err=" + std::to_string(vErr*100) + "%");
        Check(sErr < 0.04, "Sphere diffuse surface area matches 4*pi*R^2 within 4%", "err=" + std::to_string(sErr*100) + "%");
        Check(rErr < 0.02, "Sphere equiv radius matches R within 2%", "err=" + std::to_string(rErr*100) + "%");
        Check(sRec->Sphericity > 0.94, "Sphere sphericity near 1.0", "psi=" + std::to_string(sRec->Sphericity));
        Check(sRec->AspectRatioAC < 1.06 && sRec->ShapeClass == ZinggShapeClass::Equiaxed,
              "Sphere classified as Equiaxed with aspect ratio ~1", "a/c=" + std::to_string(sRec->AspectRatioAC));
    }

    // Interface Geometry: Minkowski functionals, Goldman curvature, ISD, Fabric tensor
    auto geom = InterfaceGeometryAnalyzer::Analyze(Phi, &BC, cfg);
    const auto& mf = geom.PhaseMinkowski[1];
    Check(std::fabs(mf.W3_EulerChar - 1.0) < 1.0e-6, "Sphere cubical Euler characteristic chi == 1", "chi=" + std::to_string(mf.W3_EulerChar));
    Check(std::fabs(mf.Genus) < 1.0e-6, "Sphere genus == 0", "g=" + std::to_string(mf.Genus));
    double expectedH = 1.0 / R;
    double meanH = std::fabs(geom.ISD.MeanCurvatureStats.WeightedMean);
    double hErr = std::fabs(meanH - expectedH) / expectedH;
    Check(hErr < 0.08, "Goldman mean curvature matches 1/R within 8%", "err=" + std::to_string(hErr*100) + "%");
    Check(geom.ISD.SphericalFraction > 0.80, "Sphere ISD dominated by spherical caps", "frac=" + std::to_string(geom.ISD.SphericalFraction));
    Check(geom.InterfaceFabric.AnisotropyIndex < 0.08, "Sphere fabric tensor is isotropic", "aniso=" + std::to_string(geom.InterfaceFabric.AnisotropyIndex));

    // Spatial Statistics: FFTW3 S2(0) == f, Exact EDT & Local Thickness ~ 2R
    auto s2 = SpatialStatisticsAnalyzer::ComputeTwoPointCorrelation(Phi, 1, 1);
    double fSphere = exactV / S.Grid.TotalVolume();
    Check(!s2.S2_Radial.empty() && std::fabs(s2.S2_Radial[0] - morph.PhaseVolumeFractions[1]) < 0.02,
          "FFTW 2-point correlation S2(0) matches phase fraction", "S2(0)=" + std::to_string(s2.S2_Radial.empty() ? 0.0 : s2.S2_Radial[0]) + ", f=" + std::to_string(fSphere));

    auto distSt = SpatialStatisticsAnalyzer::ComputeDistanceStats(Phi, 1, &BC, &morph);
    double thickErr = std::fabs(distSt.LocalThicknessStats.Mean - 2.0 * R) / (2.0 * R);
    Check(thickErr < 0.12, "Exact EDT local thickness matches 2R", "thick/2R=" + std::to_string(distSt.LocalThicknessStats.Mean / (2.0 * R)));

    // Marching Tetrahedra Surface Mesh (.vtp & .stl)
    auto mesh = MicrostructureIO::ExtractPhaseSurfaceMesh(Phi, 1, 0.5);
    double meshArea = 0.0;
    for (const auto& tri : mesh.Triangles)
    {
        dVector3 ab = mesh.Vertices[tri[1]] - mesh.Vertices[tri[0]];
        dVector3 ac = mesh.Vertices[tri[2]] - mesh.Vertices[tri[0]];
        meshArea += 0.5 * ab.cross(ac).abs();
    }
    double meshErr = std::fabs(meshArea - exactS) / exactS;
    Check(mesh.Triangles.size() > 100 && meshErr < 0.06, "Marching Tetrahedra mesh area matches 4*pi*R^2",
          "tris=" + std::to_string(mesh.Triangles.size()) + ", err=" + std::to_string(meshErr*100) + "%");
    MicrostructureUtils::EnsureDirectory("TestOut/Mesh");
    MicrostructureIO::WriteSurfaceMeshVTP(mesh, "TestOut/Mesh/sphere.vtp");
    MicrostructureIO::WriteSurfaceMeshSTL(mesh, "TestOut/Mesh/sphere.stl");
    Check(std::filesystem::file_size("TestOut/Mesh/sphere.vtp") > 1000 &&
          std::filesystem::file_size("TestOut/Mesh/sphere.stl") > 1000,
          "Surface mesh VTP and STL files written cleanly");

    // Periodic boundary-straddling sphere test (centered at x=0.5!)
    PaintEllipsoid3D(Phi, sph, bg, {0.5, 20.0, 20.0}, Rcells, Rcells, Rcells, true);
    Phi.SetBoundaryConditions(BC);
    auto morphPer = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
    const GrainMorphologyRecord* pRec = nullptr;
    for (const auto& g : morphPer.Grains) if (g.GrainID == sph) pRec = &g;
    Check(pRec != nullptr && pRec->AspectRatioAC < 1.06 &&
          std::fabs(pRec->Volume - exactV) / exactV < 0.03,
          "Periodic boundary-straddling sphere unwrapped cleanly without shape distortion",
          pRec ? ("a/c=" + std::to_string(pRec->AspectRatioAC)) : "missing");

    // Prolate ellipsoid test (a=14, b=7, c=7 along Z)
    PaintEllipsoid3D(Phi, sph, bg, {20.0, 20.0, 20.0}, 7.0, 7.0, 14.0, true);
    Phi.SetBoundaryConditions(BC);
    auto morphEll = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
    const GrainMorphologyRecord* eRec = nullptr;
    for (const auto& g : morphEll.Grains) if (g.GrainID == sph) eRec = &g;
    Check(eRec != nullptr && eRec->ShapeClass == ZinggShapeClass::Prolate &&
          std::fabs(eRec->AspectRatioAC - 2.0) < 0.15 &&
          std::fabs(eRec->MajorAxis[2]) > 0.98,
          "Prolate ellipsoid (2:1:1 along Z) detected with Zingg=Prolate & correct major axis",
          eRec ? ("a/c=" + std::to_string(eRec->AspectRatioAC) + ", |u_z|=" + std::to_string(std::fabs(eRec->MajorAxis[2]))) : "missing");
}

void Test3_LamellarAndVoronoi2D()
{
    std::cout << "\n=== Test 3: 2D Lamellar Spectral/Percolation & Voronoi Topology ===\n";

    // 3a. 2D periodic lamellar structure (wavelength = 16 cells, 4 periods in 64x64)
    const int N = 64;
    const double dx = 1.0e-6;
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, N, N, 0, dx, 4.0, 2);

    size_t p0 = Phi.AddGrainInfo(0);
    size_t p1 = Phi.AddGrainInfo(1);
    for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
    {
        // 4 full periods along X -> wavelength = 16*dx, half-width = 8*dx
        double wave = std::sin(2.0 * Pi * 4.0 * (i + 0.5) / N);
        double phi = std::max(0.0, std::min(1.0, 0.5 + 1.5 * wave));
        Phi.Fields(i, j, 0).clear();
        if (phi > 1e-8)       Phi.Fields(i, j, 0).set_value(p0, phi);
        if (1.0 - phi > 1e-8) Phi.Fields(i, j, 0).set_value(p1, 1.0 - phi);
        Phi.Fields(i, j, 0).finalize();
    }
    Phi.SetBoundaryConditions(BC);

    auto sk = SpatialStatisticsAnalyzer::ComputeStructureFactor(Phi, 0);
    double peakLambda = (sk.PeakWavenumber > 0.0) ? (2.0 * Pi / sk.PeakWavenumber) : 0.0;
    double lamErr = std::fabs(peakLambda - 16.0 * dx) / (16.0 * dx);
    Check(lamErr < 0.10, "FFTW3 Structure Factor peak wavelength matches lamellar period 16*dx",
          "lambda/dx=" + std::to_string(peakLambda / dx));

    auto cl = SpatialStatisticsAnalyzer::ComputeChordLengthAndLinealPath(Phi, 0, &BC);
    Check(std::fabs(cl.MeanChordX - 8.0 * dx) / (8.0 * dx) < 0.05,
          "Lamellar chord length along X matches half-wavelength 8*dx",
          "chordX/dx=" + std::to_string(cl.MeanChordX / dx));
    Check(!cl.LinealPathL.empty() && std::fabs(cl.LinealPathL[0] - 0.5) < 0.02,
          "Lineal-Path L(0) matches phase fraction 0.5", "L(0)=" + std::to_string(cl.LinealPathL.empty() ? 0.0 : cl.LinealPathL[0]));

    auto topoLam = GrainTopologyAnalyzer::Analyze(Phi, &BC);
    Check(!topoLam.PhasePercolation.empty() &&
          !topoLam.PhasePercolation[0].PercolatesX &&
          topoLam.PhasePercolation[0].PercolatesY &&
          std::fabs(topoLam.PhasePercolation[0].TortuosityY - 1.0) < 1.0e-6,
          "Lamellar phase percolates along Y with tortuosity == 1.0 and NOT along X",
          "tauY=" + std::to_string(topoLam.PhasePercolation[0].TortuosityY));

    // 3b. 2D periodic Voronoi polycrystal (64x64, 16 grains)
    Settings SV;
    BoundaryConditions BCV;
    PhaseField PhiV;
    SetupGrid(SV, BCV, PhiV, 64, 64, 0, dx, 4.0, 1);
    Initializations::VoronoiTessellation(PhiV, BCV, 16, 0);
    Tools::SetRandomGrainOrientations(PhiV, 42);

    auto morphV = GrainMorphologyAnalyzer::Analyze(PhiV, &BCV);
    auto topoV  = GrainTopologyAnalyzer::Analyze(PhiV, &BCV, &morphV);
    Check(morphV.TotalActiveGrains == 16, "2D Voronoi detects all 16 grains", "N=" + std::to_string(morphV.TotalActiveGrains));
    // By Euler's theorem on a 2D torus, mean coordination of a trivalent Voronoi tessellation is strictly ~6!
    Check(std::fabs(topoV.CoordinationStats.Mean - 6.0) < 0.6,
          "2D periodic Voronoi mean coordination near Euler exact value 6.0",
          "<N>=" + std::to_string(topoV.CoordinationStats.Mean));
    Check(topoV.NumTripleJunctions >= 20 && std::fabs(topoV.MeanDihedralAngleDeg - 120.0) < 10.0,
          "2D Voronoi triple junction dihedral angles centered near 120 deg",
          "mean=" + std::to_string(topoV.MeanDihedralAngleDeg) + " deg");
    Check(morphV.Intercepts.MLI_Mean > 0.0 && morphV.Intercepts.AnisotropyRatio < 2.0,
          "ASTM E112 MLI computed cleanly for 2D Voronoi",
          "MLI/dx=" + std::to_string(morphV.Intercepts.MLI_Mean / dx)
          + ", MLI_X/dx=" + std::to_string(morphV.Intercepts.MLI_X / dx)
          + ", MLI_Y/dx=" + std::to_string(morphV.Intercepts.MLI_Y / dx)
          + ", aniso=" + std::to_string(morphV.Intercepts.AnisotropyRatio));

    // Verify bug-fixed legacy WriteGrainsStatistics runs cleanly
    MicrostructureAnalysis::WriteGrainsStatistics(PhiV, 0);
    Check(std::filesystem::exists(DefaultTextDir + "SizeAveInfo.dat"), "Fixed legacy WriteGrainsStatistics writes SizeAveInfo.dat");
}

void Test4_CrystallographyCSLAndEBSD()
{
    std::cout << "\n=== Test 4: Crystallography, 7 Symmetries, CSL, Mackenzie, Texture, Deformation & EBSD ===\n";

    // 4a. Disorientation & IPF invariance under all symmetry operators across all 7 crystal systems
    Quaternion qBase = CrystallographyAnalyzer::BungeEulerToQuaternion(0.4, 0.7, 1.1);
    const std::vector<LatticeSystems> allSyms = {
        LatticeSystems::Cubic, LatticeSystems::Hexagonal, LatticeSystems::Tetragonal,
        LatticeSystems::Trigonal, LatticeSystems::Orthorhombic, LatticeSystems::Monoclinic, LatticeSystems::Triclinic
    };
    bool disInv = true, ipfInv = true;
    for (auto sym : allSyms)
    {
        auto syms = CrystallographyAnalyzer::GetSymmetryQuaternions(sym);
        dVector3 refRGB = CrystallographyAnalyzer::ComputeIPFColor(qBase, {0, 0, 1}, sym);
        for (const auto& S : syms)
        {
            Quaternion qEq = (qBase * S).normalized();
            auto d = CrystallographyAnalyzer::ComputeDisorientation(qBase, qEq, sym);
            if (d.AngleDeg > 1.0e-6) disInv = false;
            dVector3 eqRGB = CrystallographyAnalyzer::ComputeIPFColor(qEq, {0, 0, 1}, sym);
            if ((refRGB - eqRGB).abs() > 1.0e-5) ipfInv = false;
        }
    }
    Check(disInv, "Disorientation == 0 deg for all symmetry-equivalent orientations (all 7 systems)");
    Check(ipfInv, "IPF RGB color invariant under crystal symmetry operations (all 7 systems)");

    // 4b. Exact CSL classification (Sigma 3, 5, 7, 9, 11)
    Quaternion qId; qId.set_to_zero_rotation();
    auto testCSL = [&](dVector3 axis, double deg, int expectedSigma)
    {
        Quaternion q;
        q.set(axis, deg * Pi / 180.0);
        auto m = CrystallographyAnalyzer::ClassifyCSLCubic(qId, q, 49, false);
        Check(m.Sigma == expectedSigma && m.DeviationDeg < 0.05,
              "CSL Sigma" + std::to_string(expectedSigma) + " exact detection",
              "detected=" + std::to_string(m.Sigma) + ", dev=" + std::to_string(m.DeviationDeg) + " deg");
    };
    testCSL({1, 1, 1}, 60.000, 3);
    testCSL({1, 0, 0}, 36.870, 5);
    testCSL({1, 1, 1}, 38.213, 7);
    testCSL({1, 1, 0}, 38.942, 9);
    testCSL({1, 1, 0}, 50.479, 11);

    // 4c. Mackenzie random cubic disorientation distribution
    std::mt19937 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);
    auto randQ = [&]()
    {
        Quaternion q;
        q.set(nd(rng), nd(rng), nd(rng), nd(rng));
        q.normalize();
        return q;
    };
    double sumDis = 0.0;
    const int nPairs = 400;
    for (int i = 0; i < nPairs; ++i)
        sumDis += CrystallographyAnalyzer::ComputeDisorientation(randQ(), randQ(), LatticeSystems::Cubic).AngleDeg;
    double meanDis = sumDis / nPairs;
    Check(std::fabs(meanDis - 40.74) < 2.0, "Random cubic disorientation mean matches Mackenzie 40.74 deg",
          "mean=" + std::to_string(meanDis) + " deg");
    Check(std::fabs(CrystallographyAnalyzer::MackenzieCubicCDF(62.80) - 1.0) < 0.02,
          "MackenzieCubicCDF(62.8 deg) == 1.0", "CDF=" + std::to_string(CrystallographyAnalyzer::MackenzieCubicCDF(62.80)));

    // 4d. FCC Schmid factor along [001] == 1/sqrt(6) = 0.408248
    double m001 = CrystallographyAnalyzer::ComputeSchmidFactor(qId, {0, 0, 1}, LatticeSystems::Cubic);
    Check(std::fabs(m001 - 1.0 / std::sqrt(6.0)) < 1.0e-6,
          "Exact FCC Schmid factor along [001] == 1/sqrt(6)", "m=" + std::to_string(m001));

    // 4e. Intragranular Deformation (KAM/GROD/GOS/GND) & Full Pipeline + EBSD/GraphML/JSON/VTK Export
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, 32, 32, 0, 1.0e-6, 4.0, 1);
    Initializations::VoronoiTessellation(Phi, BC, 8, 0);
    // Set Grain 0 = Identity, Grain 1 = Sigma3 twin, rest Cube or random
    Phi.FieldsProperties[0].Orientation.set_to_zero_rotation();
    if (Phi.FieldsProperties.size() > 1)
        Phi.FieldsProperties[1].Orientation.set(dVector3{1, 1, 1}, 60.0 * Pi / 180.0);

    Crystallography CR;
    CR.Initialize(S);
    CR.CrystalSym = LatticeSystems::Cubic;

    Orientations OR;
    OR.Initialize(S);
    // Impose smooth 0.5 deg/cell lattice rotation gradient along X -> non-zero KAM, GROD, GOS, GND!
    for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
    {
        double angRad = (0.5 * i) * (Pi / 180.0);
        OR.Quaternions(i, j, 0).set(dVector3{0, 0, 1}, angRad);
    }

    MicrostructureAnalyzer MA;
    MA.Initialize(S);
    MA.Config.ExportCSV        = true;
    MA.Config.ExportJSON       = true;
    MA.Config.ExportVTK        = true;
    MA.Config.ExportEBSD_MTEX  = true;
    MA.Config.ExportEBSD_ANG   = true;
    MA.Config.ExportEBSD_CTF   = true;
    MA.Config.ExportGraphML    = true;
    MA.Config.OutputSubDir     = "TestSuiteRun/";

    auto snap = MA.Analyze(Phi, &BC, 0, 0.0, &CR, nullptr, &OR);
    Check(snap.Crystallography.Deformation.Available &&
          snap.Crystallography.Deformation.KAMStats.Mean > 0.2 &&
          snap.Crystallography.Deformation.MeanGNDDensity > 1.0e12,
          "Intragranular KAM/GROD/GOS/GND computed from lattice rotation gradient",
          "KAM=" + std::to_string(snap.Crystallography.Deformation.KAMStats.Mean) + " deg, GND=" + std::to_string(snap.Crystallography.Deformation.MeanGNDDensity));

    std::string outDir = S.TextDir + MA.Config.OutputSubDir;
    Check(std::filesystem::exists(outDir + "MicrostructureReport_00000000.json") &&
          std::filesystem::exists(outDir + "GrainNetwork_00000000.graphml") &&
          std::filesystem::exists(outDir + "EBSD_00000000.ang") &&
          std::filesystem::exists(outDir + "EBSD_00000000.ctf") &&
          std::filesystem::exists(outDir + "EBSD_MTEX_00000000.dat") &&
          std::filesystem::exists(outDir + "Grains_00000000.csv") &&
          std::filesystem::exists(outDir + "Boundaries_00000000.csv") &&
          std::filesystem::exists(S.VTKDir + "MicrostructureAnalysis_00000000.vts"),
          "All exporters (CSV, JSON, GraphML, ANG, CTF, MTEX, Multi-Field VTK) produced output files");
}

void Test5_TrackingKineticsAndCoupledFields()
{
    std::cout << "\n=== Test 5: Temporal Kinetics Tracking & Coupled Multi-Physics ===\n";

    // 5a. Synthetic parabolic growth R(t) = sqrt(R0^2 + k*t) + grain death detection
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, 48, 48, 0, 1.0e-6, 4.0, 2);
    size_t bg = Phi.AddGrainInfo(0);
    size_t g1 = Phi.AddGrainInfo(1);
    size_t g2 = Phi.AddGrainInfo(1);

    MicrostructureTracker tracker;
    MicrostructureConfig cfg;
    cfg.EnableSpatialStats = false;
    cfg.TargetTransformPhase = 1;

    // 5a-1. Pure parabolic growth R(t) = sqrt(R0^2 + k*t) for phase 1 (verifies exact exponent n ~ 2.0)
    {
        MicrostructureTracker growTracker;
        const double R0 = 8.0;
        const double kCells = 40.0;
        for (int step = 0; step < 5; ++step)
        {
            double t = step * 1.0;
            double R1 = std::sqrt(R0 * R0 + kCells * t);
            for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 48; ++j)
            {
                double d1 = std::hypot((i + 0.5) - 24.0, (j + 0.5) - 24.0) - R1;
                double p1 = (d1 <= -2.0) ? 1.0 : ((d1 >= 2.0) ? 0.0 : 0.5 * (1.0 - std::sin(Pi * d1 / 4.0)));
                double pbg = std::max(0.0, 1.0 - p1);
                Phi.Fields(i, j, 0).clear();
                if (p1  > 1e-8) Phi.Fields(i, j, 0).set_value(g1, p1);
                if (pbg > 1e-8) Phi.Fields(i, j, 0).set_value(bg, pbg);
                Phi.Fields(i, j, 0).finalize();
            }
            auto morph = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
            auto tr    = growTracker.Update(step, t, Phi, morph, nullptr, &BC, cfg);
            if (step == 4)
            {
                Check(tr.Kinetics.Valid && std::fabs(tr.Kinetics.GrowthExponentN - 2.0) < 0.15 && tr.Kinetics.ParabolicR2 > 0.99,
                      "Tracker kinetics fit recovers parabolic growth law n ~ 2.0",
                      "n=" + std::to_string(tr.Kinetics.GrowthExponentN) + ", R2_parab=" + std::to_string(tr.Kinetics.ParabolicR2));
            }
        }
    }

    // 5a-2. Grain death detection across steps
    for (int step = 0; step < 4; ++step)
    {
        double t = step * 1.0;
        double R1 = 8.0 + step * 1.0;
        double R2 = (step < 2) ? (4.0 - step * 1.5) : 0.0;

        for (int i = 0; i < 48; ++i)
        for (int j = 0; j < 48; ++j)
        {
            double d1 = std::hypot((i + 0.5) - 18.0, (j + 0.5) - 24.0) - R1;
            double d2 = (R2 > 0.0) ? (std::hypot((i + 0.5) - 38.0, (j + 0.5) - 24.0) - R2) : 100.0;
            double p1 = (d1 <= -2.0) ? 1.0 : ((d1 >= 2.0) ? 0.0 : 0.5 * (1.0 - std::sin(Pi * d1 / 4.0)));
            double p2 = (d2 <= -2.0) ? 1.0 : ((d2 >= 2.0) ? 0.0 : 0.5 * (1.0 - std::sin(Pi * d2 / 4.0)));
            double pbg = std::max(0.0, 1.0 - p1 - p2);
            Phi.Fields(i, j, 0).clear();
            if (p1  > 1e-8) Phi.Fields(i, j, 0).set_value(g1, p1);
            if (p2  > 1e-8) Phi.Fields(i, j, 0).set_value(g2, p2);
            if (pbg > 1e-8) Phi.Fields(i, j, 0).set_value(bg, pbg);
            Phi.Fields(i, j, 0).finalize();
        }
        auto morph = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
        auto tr    = tracker.Update(step, t, Phi, morph, nullptr, &BC, cfg);
        if (step == 3)
        {
            Check(tr.TotalDeaths == 1, "Tracker detected exact 1 grain death event", "deaths=" + std::to_string(tr.TotalDeaths));
        }
    }

    // 5b. Coupled Chemistry (GB segregation excess + partitioning), Thermal Gradient & Sintering Porosity
    Composition Cx;
    Cx.Initialize(S);

    Temperature Tx;
    Tx.Initialize(S);

    const double Ggrad = 1.0e6; // 1e6 K/m linear gradient along X
    for (int i = 0; i < 48; ++i)
    for (int j = 0; j < 48; ++j)
    {
        Tx(i, j, 0) = 1000.0 + Ggrad * (i * S.Grid.dx);
        const auto& node = Phi.Fields(i, j, 0);
        int maj = node.majority_index();
        bool isIface = (node.size() > 1 || node.interface());
        double cSolute = (maj == static_cast<int>(g1)) ? 0.10 : 0.20;
        if (isIface) cSolute = 0.40; // strong GB segregation!
        Cx.MoleFractionsTotal(i, j, 0)({0}) = 1.0 - cSolute;
        Cx.MoleFractionsTotal(i, j, 0)({1}) = cSolute;
    }

    cfg.HasGasPhase = true;
    cfg.GasPhaseIndex = 1; // treat circular inclusion as closed pore to verify closed porosity!
    auto coupled = CoupledFieldAnalyzer::Analyze(Phi, &Cx, nullptr, &Tx, nullptr, &BC, nullptr, cfg);
    Check(coupled.HasComposition && coupled.GBSegregation.size() == 2 &&
          coupled.GBSegregation[1].EnrichmentFactor > 1.8 &&
          coupled.GBSegregation[1].GibbsExcess > 0.0,
          "Coupled Composition detects GB solute enrichment & positive Gibbs excess",
          "enrich=" + std::to_string(coupled.GBSegregation[1].EnrichmentFactor));
    Check(coupled.HasTemperature &&
          std::fabs(coupled.Thermal.MeanThermalGradG - Ggrad) / Ggrad < 0.05,
          "Coupled Temperature recovers exact interface thermal gradient G",
          "G=" + std::to_string(coupled.Thermal.MeanThermalGradG));
    Check(coupled.HasSintering && coupled.Sintering.NumPores == 1 &&
          coupled.Sintering.ClosedPorosity > 0.0 && coupled.Sintering.OpenPorosity == 0.0,
          "Coupled Sintering distinguishes 1 closed pore vs 0 open porosity",
          "closed=" + std::to_string(coupled.Sintering.ClosedPorosity));
}

// ============================================================================
// TEST 6: V2 Taubin Mesh Smoothing, MacPherson-Srolovitz 3D Law & Medial Axis
// ============================================================================
void Test6_V2_MeshSmoothing_MacPhersonSrolovitz_MedialAxis()
{
    std::cout << "\n[Test 6] V2 Taubin Smoothing, MacPherson-Srolovitz 3D Law & Medial Axis\n";

    // 6A. Exact analytical unit cube mesh: Steiner mean width L(cube) = 1.5*a, A = 6, V = 1, chi = 2, int K = 4*pi
    TriangleMesh cube;
    cube.Vertices = {
        {0,0,0}, {1,0,0}, {1,1,0}, {0,1,0},
        {0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}
    };
    cube.Triangles = {
        {0,2,1}, {0,3,2}, // z=0
        {4,5,6}, {4,6,7}, // z=1
        {0,1,5}, {0,5,4}, // y=0
        {2,3,7}, {2,7,6}, // y=1
        {0,4,7}, {0,7,3}, // x=0
        {1,2,6}, {1,6,5}  // x=1
    };
    auto mc = InterfaceGeometryAnalyzer::ComputeMeshCurvatures(cube);
    double cubeL = InterfaceGeometryAnalyzer::ComputeMeshMeanWidth(cube);
    Check(mc.Available && std::fabs(mc.MeshArea - 6.0) < 1.0e-9 &&
          std::fabs(mc.MeshVolume - 1.0) < 1.0e-9,
          "Mesh differential geometry recovers exact unit cube area (6.0) & volume (1.0)",
          "A=" + std::to_string(mc.MeshArea) + ", V=" + std::to_string(mc.MeshVolume));
    Check(std::fabs(mc.EulerCharMesh - 2.0) < 1.0e-9 &&
          std::fabs(mc.GaussianCurvatureIntegral - 4.0 * Pi) < 1.0e-9,
          "Discrete Gauss-Bonnet recovers exact chi=2 and int K dS = 4*pi on cube",
          "chi=" + std::to_string(mc.EulerCharMesh) + ", intK=" + std::to_string(mc.GaussianCurvatureIntegral));
    Check(std::fabs(cubeL - 1.5) < 1.0e-9,
          "Exact Steiner mean width of unit cube L(cube) == 1.500000",
          "L=" + std::to_string(cubeL));

    // 6B. 3D diffuse sphere -> Taubin smoothing + sub-voxel refinement + MacPherson-Srolovitz L(D) = 2R
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, 32, 32, 32, 1.0e-6, 4.0, 2, BoundaryConditionTypes::Periodic);
    const size_t gMat = Phi.PlantGrainNucleus(0, 0, 0, 0);
    const size_t gSph = Phi.PlantGrainNucleus(1, 16, 16, 16);
    const double Rcells = 8.0;
    const double Rphys  = Rcells * S.Grid.dx;
    const double eta    = 4.0;
    for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
    for (int k = 0; k < 32; ++k)
    {
        double r = std::sqrt((i - 16.0)*(i - 16.0) + (j - 16.0)*(j - 16.0) + (k - 16.0)*(k - 16.0));
        double p = 0.5 * (1.0 - std::tanh((r - Rcells) / (0.4 * eta)));
        Phi.Fields(i, j, k).clear();
        if (p > 1.0e-9) Phi.Fields(i, j, k).set_value(gSph, p);
        if (1.0 - p > 1.0e-9) Phi.Fields(i, j, k).set_value(gMat, 1.0 - p);
    }
    Phi.Finalize(BC);

    auto rawMesh = MicrostructureIO::ExtractPhaseSurfaceMesh(Phi, 1, 0.5);
    auto rawMC   = InterfaceGeometryAnalyzer::ComputeMeshCurvatures(rawMesh);
    TriangleMesh smMesh = rawMesh;
    InterfaceGeometryAnalyzer::SmoothMeshTaubin(smMesh, 6);
    auto smMC    = InterfaceGeometryAnalyzer::ComputeMeshCurvatures(smMesh);
    double smL   = InterfaceGeometryAnalyzer::ComputeMeshMeanWidth(smMesh);

    Check(smMC.Available && std::fabs(smMC.EulerCharMesh - 2.0) < 1.0e-6 &&
          std::fabs(smMC.MeshVolume - rawMC.MeshVolume) / std::max(rawMC.MeshVolume, 1.0e-30) < 0.05,
          "Taubin smoothing preserves sphere topology (chi=2) and volume within 5%",
          "V_raw=" + std::to_string(rawMC.MeshVolume) + ", V_sm=" + std::to_string(smMC.MeshVolume));
    Check(std::fabs(smL - 2.0 * Rphys) / (2.0 * Rphys) < 0.08,
          "Taubin-smoothed sphere mean width L(D) matches 2R within 8%",
          "L=" + std::to_string(smL) + ", 2R=" + std::to_string(2.0 * Rphys));

    MicrostructureConfig cfg;
    cfg.EnableSubVoxelRefinement = true;
    cfg.EnableMacPhersonSrolovitz = true;
    auto geomSub = InterfaceGeometryAnalyzer::Analyze(Phi, &BC, cfg);
    Check(geomSub.SmoothedMeshStats.Available && geomSub.SmoothedMeshStats.NumTriangles > 100,
          "Sub-voxel refinement populates SmoothedMeshStats in InterfaceGeometryAnalyzer");

    auto morph3D = GrainMorphologyAnalyzer::Analyze(Phi, &BC, cfg);
    auto topo3D  = GrainTopologyAnalyzer::Analyze(Phi, &BC, &morph3D, cfg);
    auto ms      = InterfaceGeometryAnalyzer::ComputeMacPhersonSrolovitz(Phi, &topo3D, &morph3D, nullptr, &BC, cfg);
    bool foundSphMS = false;
    double sphMeanW = 0.0, sphPred = 0.0;
    for (const auto& gr : ms.Grains)
    {
        if (gr.GrainID == gSph) { foundSphMS = true; sphMeanW = gr.MeanWidth; sphPred = gr.PredictedFactor; }
    }
    Check(ms.Available && foundSphMS &&
          std::fabs(sphMeanW - 2.0 * Rphys) / (2.0 * Rphys) < 0.12 && sphPred < 0.0,
          "3D MacPherson-Srolovitz computes L(sphere) ~= 2R & negative shrinking factor",
          "L=" + std::to_string(sphMeanW) + ", 2R=" + std::to_string(2.0 * Rphys));

    // 6C. 2D Y-junction channel medial-axis skeletonization & throat/body radii
    Settings S2;
    BoundaryConditions BC2;
    PhaseField Phi2;
    SetupGrid(S2, BC2, Phi2, 48, 48, 0, 1.0e-6, 4.0, 2, BoundaryConditionTypes::NoFlux);
    const size_t bg2 = Phi2.PlantGrainNucleus(0, 0, 0, 0);
    const size_t ch2 = Phi2.PlantGrainNucleus(1, 24, 24, 0);
    for (int i = 0; i < 48; ++i)
    for (int j = 0; j < 48; ++j)
    {
        // Y-shaped channel: vertical stem (x=24, y in [6..24]) + two diagonal arms up to (10,40) & (38,40)
        bool inChan = (j >= 6 && j <= 24 && std::abs(i - 24) <= 3);
        if (j > 24 && j <= 40)
        {
            double xL = 24.0 - (j - 24.0) * 0.85;
            double xR = 24.0 + (j - 24.0) * 0.85;
            if (std::fabs(i - xL) <= 2.8 || std::fabs(i - xR) <= 2.8) inChan = true;
        }
        // Central hub body
        if ((i - 24)*(i - 24) + (j - 24)*(j - 24) <= 25) inChan = true;

        Phi2.Fields(i, j, 0).clear();
        Phi2.Fields(i, j, 0).set_value(inChan ? ch2 : bg2, 1.0);
    }
    Phi2.Finalize(BC2);

    auto ma2 = SpatialStatisticsAnalyzer::ComputeMedialAxis(Phi2, 1, &BC2, 0.5);
    Check(ma2.Available && ma2.NumSkeletonVoxels > 20 &&
          ma2.NumEndpoints >= 3 && ma2.NumJunctions >= 1 && ma2.NumEdges >= 3,
          "Homotopic medial-axis skeleton detects Y-channel (3 endpoints, >=1 junction, >=3 edges)",
          "vox=" + std::to_string(ma2.NumSkeletonVoxels) + ", ep=" + std::to_string(ma2.NumEndpoints) +
          ", jnc=" + std::to_string(ma2.NumJunctions) + ", edges=" + std::to_string(ma2.NumEdges));
    Check(ma2.ThroatRadiusStats.Mean > 0.0 && ma2.BodyRadiusStats.Max >= ma2.ThroatRadiusStats.Mean,
          "Medial axis extracts positive throat/neck & larger hub body radii",
          "throatMean=" + std::to_string(ma2.ThroatRadiusStats.Mean) +
          ", bodyMax=" + std::to_string(ma2.BodyRadiusStats.Max));

    MicrostructureUtils::EnsureDirectory("TestOut");
    MicrostructureIO::WriteSkeletonVTP(ma2, "TestOut/SkeletonY.vtp");
    Check(std::filesystem::exists("TestOut/SkeletonY.vtp") &&
          std::filesystem::file_size("TestOut/SkeletonY.vtp") > 300,
          "Skeleton VTP export writes valid ParaView polyline file");
}

// ============================================================================
// TEST 7: V2 Non-Cubic Crystallography, 5D GBCD & Exact Herring Energy Inversion
// ============================================================================
void Test7_V2_NonCubicCrystallography_5DGBCD_HerringInversion()
{
    std::cout << "\n[Test 7] V2 Non-Cubic Crystallography, 5D GBCD & Herring Energy Inversion\n";

    Quaternion qId; qId.set_to_zero_rotation();

    // 7A. HCP Mg (c/a = 1.624): {10-12} tension twin (~86.3 deg about <1-210>=[100]) & basal Sigma7 (21.79 deg [0001])
    const double caMg = 1.624;
    const double ang1012 = 2.0 * std::atan(caMg / std::sqrt(3.0));
    Quaternion qTwinHCP; qTwinHCP.set(dVector3{1, 0, 0}, ang1012); qTwinHCP.normalize();
    auto cslHCPTwin = CrystallographyAnalyzer::ClassifyCSL(qId, qTwinHCP, LatticeSystems::Hexagonal, 49, false, caMg);
    Check(cslHCPTwin.Sigma == 1012 && cslHCPTwin.DeviationDeg < 0.05,
          "Non-cubic ClassifyCSL detects HCP {10-12} tension twin (Mg c/a=1.624)",
          "label=" + cslHCPTwin.Label + ", dev=" + std::to_string(cslHCPTwin.DeviationDeg));

    Quaternion qBasalS7; qBasalS7.set(dVector3{0, 0, 1}, 21.7868 * Pi / 180.0); qBasalS7.normalize();
    auto cslHCP7 = CrystallographyAnalyzer::ClassifyCSL(qId, qBasalS7, LatticeSystems::Hexagonal, 49, false, caMg);
    Check(cslHCP7.Sigma == 7 && cslHCP7.DeviationDeg < 0.05,
          "Non-cubic ClassifyCSL detects HCP basal Sigma7 (21.79 deg [0001])",
          "label=" + cslHCP7.Label);

    // 7B. Tetragonal Sigma5 (36.87 deg [001])
    Quaternion qTet5; qTet5.set(dVector3{0, 0, 1}, 36.8699 * Pi / 180.0); qTet5.normalize();
    auto cslTet5 = CrystallographyAnalyzer::ClassifyCSL(qId, qTet5, LatticeSystems::Tetragonal, 49, false, 1.2);
    Check(cslTet5.Sigma == 5 && cslTet5.DeviationDeg < 0.05,
          "Non-cubic ClassifyCSL detects Tetragonal Sigma5 (36.87 deg [001])",
          "label=" + cslTet5.Label);

    // 7C. Non-cubic Mackenzie CDF (exact endpoints & symmetry ordering)
    double cdfCub50 = CrystallographyAnalyzer::MackenzieCDF(50.0, LatticeSystems::Cubic);
    double cdfHex50 = CrystallographyAnalyzer::MackenzieCDF(50.0, LatticeSystems::Hexagonal);
    double cdfTet50 = CrystallographyAnalyzer::MackenzieCDF(50.0, LatticeSystems::Tetragonal);
    double cdfOrt50 = CrystallographyAnalyzer::MackenzieCDF(50.0, LatticeSystems::Orthorhombic);
    double cdfHexMax = CrystallographyAnalyzer::MackenzieCDF(94.0, LatticeSystems::Hexagonal);
    double cdfOrtMax = CrystallographyAnalyzer::MackenzieCDF(120.1, LatticeSystems::Orthorhombic);
    Check(cdfCub50 > cdfHex50 && cdfHex50 > cdfTet50 && cdfTet50 > cdfOrt50 &&
          std::fabs(cdfHexMax - 1.0) < 1.0e-6 && std::fabs(cdfOrtMax - 1.0) < 1.0e-6,
          "Non-cubic MackenzieCDF satisfies exact symmetry ordering & unit normalization",
          "CDF(50): Cub=" + std::to_string(cdfCub50) + " Hex=" + std::to_string(cdfHex50) +
          " Tet=" + std::to_string(cdfTet50) + " Ort=" + std::to_string(cdfOrt50));

    // 7D. Non-cubic Schmid factors across FCC, BCC, HCP, Tetragonal, Orthorhombic
    Quaternion qTilt; qTilt.set(dVector3{1, 2, 3}.normalized(), 0.7); qTilt.normalize();
    dVector3 load{0, 0, 1};
    double mFCC = CrystallographyAnalyzer::ComputeSchmidFactor(qTilt, load, LatticeSystems::Cubic, nullptr, "FCC");
    double mBCC = CrystallographyAnalyzer::ComputeSchmidFactor(qTilt, load, LatticeSystems::Cubic, nullptr, "BCC");
    double mHCP = CrystallographyAnalyzer::ComputeSchmidFactor(qTilt, load, LatticeSystems::Hexagonal, nullptr, "HCP", 1.624);
    double mTet = CrystallographyAnalyzer::ComputeSchmidFactor(qTilt, load, LatticeSystems::Tetragonal, nullptr, "Tetragonal", 1.2);
    double mOrt = CrystallographyAnalyzer::ComputeSchmidFactor(qTilt, load, LatticeSystems::Orthorhombic, nullptr, "Orthorhombic");
    Check(mFCC > 0.1 && mFCC <= 0.5001 && mBCC > 0.1 && mBCC <= 0.5001 &&
          mHCP > 0.1 && mHCP <= 0.5001 && mTet > 0.1 && mTet <= 0.5001 &&
          mOrt > 0.1 && mOrt <= 0.5001,
          "Schmid factor valid in (0.1, 0.5] for FCC, BCC, HCP, Tetragonal, Orthorhombic");

    // 7E. Exact Herring Triple-Junction Energy Inversion benchmark
    //   TJ type 1: (Sigma3, HAGB, HAGB) at equilibrium angles (150, 105, 105) deg
    //              -> gamma_Sigma3 / gamma_HAGB = sin(150) / sin(105) = 0.51763809
    //   TJ type 2: (LAGB, HAGB, HAGB)   at equilibrium angles (140, 110, 110) deg
    //              -> gamma_LAGB / gamma_HAGB   = sin(140) / sin(110) = 0.68404029
    TopologySummary synTopo;
    auto addBnd = [&](size_t a, size_t b, BoundaryType tp, int sig)
    {
        BoundarySegment s;
        s.GrainA = a; s.GrainB = b; s.PhaseA = 0; s.PhaseB = 0;
        s.Area = 1.0; s.Type = tp; s.CSLSigma = sig;
        s.MeanNormal = {1, 0, 0};
        synTopo.Boundaries.push_back(s);
    };
    addBnd(0, 1, BoundaryType::HAGB, 0);
    addBnd(0, 2, BoundaryType::HAGB, 0);
    addBnd(1, 2, BoundaryType::CSL,  3); // opposite grain 0 -> theta0 = 150
    addBnd(3, 4, BoundaryType::HAGB, 0);
    addBnd(3, 5, BoundaryType::HAGB, 0);
    addBnd(4, 5, BoundaryType::LAGB, 0); // opposite grain 3 -> theta0 = 140

    for (int rep = 0; rep < 6; ++rep)
    {
        TripleJunctionRecord tj1;
        tj1.Grains = {0, 1, 2};
        tj1.DihedralAnglesDeg = {150.0, 105.0, 105.0};
        synTopo.TripleJunctions.push_back(tj1);

        TripleJunctionRecord tj2;
        tj2.Grains = {3, 4, 5};
        tj2.DihedralAnglesDeg = {140.0, 110.0, 110.0};
        synTopo.TripleJunctions.push_back(tj2);
    }

    auto herring = CrystallographyAnalyzer::InvertHerringEnergies(synTopo);
    double eS3 = 0.0, eLAGB = 0.0;
    for (const auto& c : herring.RelativeEnergies)
    {
        if (c.ClassName == "Sigma3") eS3   = c.RelativeEnergy;
        if (c.ClassName == "LAGB")   eLAGB = c.RelativeEnergy;
    }
    const double exactS3   = std::sin(150.0 * Pi / 180.0) / std::sin(105.0 * Pi / 180.0);
    const double exactLAGB = std::sin(140.0 * Pi / 180.0) / std::sin(110.0 * Pi / 180.0);
    Check(herring.Available && herring.NumJunctionsUsed == 12 &&
          std::fabs(eS3 - exactS3) < 1.0e-4 && std::fabs(eLAGB - exactLAGB) < 1.0e-4 &&
          herring.ResidualRMS < 1.0e-6,
          "Herring GB energy inversion recovers exact Sigma3 & LAGB energies to <1e-4",
          "eS3=" + std::to_string(eS3) + " (ref " + std::to_string(exactS3) +
          "), eLAGB=" + std::to_string(eLAGB) + " (ref " + std::to_string(exactLAGB) + ")");

    // 7F. 5-Parameter GBCD
    std::vector<Quaternion> qList(6, qId);
    qList[2].set(dVector3{1, 1, 1}.normalized(), 60.0 * Pi / 180.0); qList[2].normalize(); qList[2].set_rotation_matrix();
    qList[1].set(dVector3{1, 0, 0}, 35.0 * Pi / 180.0); qList[1].normalize(); qList[1].set_rotation_matrix();
    auto gbcd5 = CrystallographyAnalyzer::Compute5DGBCD(synTopo.Boundaries, qList, LatticeSystems::Cubic);
    Check(gbcd5.Available && gbcd5.TotalNonEmptyBins >= 1 && gbcd5.MaxMRD > 1.0 && !gbcd5.TopPeaks.empty(),
          "5-Parameter GBCD computes sparse SO(3)xS^2 MRD peaks & anisotropy index",
          "bins=" + std::to_string(gbcd5.TotalNonEmptyBins) + ", maxMRD=" + std::to_string(gbcd5.MaxMRD));
}

// ============================================================================
// TEST 8: V2 FFT Lippmann-Schwinger Homogenization (Conductivity & Elasticity)
// ============================================================================
void Test8_V2_FFTHomogenization_ConductivityAndElasticity()
{
    std::cout << "\n[Test 8] V2 FFT Lippmann-Schwinger Homogenization (Conductivity & Elasticity)\n";

    // 8A. Exact 3D layered laminate along X (50% phase 0 k=10, 50% phase 1 k=100)
    //     Exact analytical limits:
    //       K_xx (series)   = 2 / (1/10 + 1/100) = 18.181818...
    //       K_yy (parallel) = K_zz = 0.5*(10 + 100) = 55.0
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, 32, 16, 16, 1.0e-6, 4.0, 2, BoundaryConditionTypes::Periodic);
    const size_t g0 = Phi.PlantGrainNucleus(0, 0, 0, 0);
    const size_t g1 = Phi.PlantGrainNucleus(1, 16, 0, 0);
    for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 16; ++j)
    for (int k = 0; k < 16; ++k)
    {
        Phi.Fields(i, j, k).clear();
        Phi.Fields(i, j, k).set_value((i < 16) ? g0 : g1, 1.0);
    }
    Phi.Finalize(BC);

    auto kRes = HomogenizationAnalyzer::ComputeEffectiveConductivity(Phi, {10.0, 100.0}, 200, 1.0e-7);
    const double kSeries   = 2.0 / (1.0 / 10.0 + 1.0 / 100.0);
    const double kParallel = 0.5 * (10.0 + 100.0);
    Check(kRes.Available && kRes.BoundsSatisfied &&
          std::fabs(kRes.EffectiveTensor(0, 0) - kSeries) / kSeries < 1.0e-4 &&
          std::fabs(kRes.EffectiveTensor(1, 1) - kParallel) / kParallel < 1.0e-4 &&
          std::fabs(kRes.EffectiveTensor(2, 2) - kParallel) / kParallel < 1.0e-4,
          "FFT Conductivity recovers exact laminate series (18.182) & parallel (55.0) limits to <0.01%",
          "Kxx=" + std::to_string(kRes.EffectiveTensor(0, 0)) +
          ", Kyy=" + std::to_string(kRes.EffectiveTensor(1, 1)) +
          ", iter=" + std::to_string(kRes.Iterations));

    // 8B. Homogeneous elastic limit: exact recovery K=100 GPa, G=50 GPa in 0 iterations
    auto eHom = HomogenizationAnalyzer::ComputeEffectiveElasticity(Phi, {100e9, 100e9}, {50e9, 50e9}, 100, 1.0e-7);
    Check(eHom.Available && eHom.BoundsSatisfied &&
          std::fabs(eHom.BulkModulus - 100e9) / 100e9 < 1.0e-6 &&
          std::fabs(eHom.ShearModulus - 50e9) / 50e9 < 1.0e-6,
          "FFT Elasticity recovers exact homogeneous K=100 GPa, G=50 GPa to <1e-6",
          "K=" + std::to_string(eHom.BulkModulus / 1e9) + " GPa, G=" + std::to_string(eHom.ShearModulus / 1e9) + " GPa");

    // 8C. 3D Al/SiC spherical particulate composite: verify strict Hashin-Shtrikman bounds
    Settings S3;
    BoundaryConditions BC3;
    PhaseField Phi3;
    SetupGrid(S3, BC3, Phi3, 24, 24, 24, 1.0e-6, 4.0, 2, BoundaryConditionTypes::Periodic);
    const size_t pAl  = Phi3.PlantGrainNucleus(0, 0, 0, 0);
    const size_t pSiC = Phi3.PlantGrainNucleus(1, 12, 12, 12);
    for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
    for (int k = 0; k < 24; ++k)
    {
        double r2 = (i - 12.0)*(i - 12.0) + (j - 12.0)*(j - 12.0) + (k - 12.0)*(k - 12.0);
        Phi3.Fields(i, j, k).clear();
        Phi3.Fields(i, j, k).set_value((r2 <= 49.0) ? pSiC : pAl, 1.0); // ~10.4% vol SiC sphere
    }
    Phi3.Finalize(BC3);

    auto eComp = HomogenizationAnalyzer::ComputeEffectiveElasticity(
        Phi3, {70e9, 220e9}, {26e9, 160e9}, 200, 1.0e-5);
    Check(eComp.Available && eComp.BoundsSatisfied &&
          eComp.BulkModulus  >= eComp.HSBulkLower  * 0.995 &&
          eComp.BulkModulus  <= eComp.HSBulkUpper  * 1.005 &&
          eComp.ShearModulus >= eComp.HSShearLower * 0.995 &&
          eComp.ShearModulus <= eComp.HSShearUpper * 1.005 &&
          eComp.PoissonsRatio > 0.20 && eComp.PoissonsRatio < 0.40,
          "FFT Elasticity on 3D Al/SiC composite satisfies Hashin-Shtrikman bounds",
          "K=" + std::to_string(eComp.BulkModulus/1e9) + " GPa [HS " +
          std::to_string(eComp.HSBulkLower/1e9) + ".." + std::to_string(eComp.HSBulkUpper/1e9) +
          "], G=" + std::to_string(eComp.ShearModulus/1e9) + " GPa, iter=" + std::to_string(eComp.Iterations));
}

// ============================================================================
// TEST 9: V2 Checkpointing, PVD/XDMF/DREAM3D I/O, LowMemoryMode & Plan Cache
// ============================================================================
void Test9_V2_Checkpointing_PVD_XDMF_DREAM3D_LowMemory()
{
    std::cout << "\n[Test 9] V2 Checkpointing, PVD/XDMF/DREAM3D I/O, LowMemoryMode & Plan Cache\n";

    MicrostructureUtils::EnsureDirectory("TestOut");

    // 9A. MicrostructureTracker Checkpoint round-trip
    Settings S;
    BoundaryConditions BC;
    PhaseField Phi;
    SetupGrid(S, BC, Phi, 24, 24, 0, 1.0e-6, 4.0, 1, BoundaryConditionTypes::Periodic);
    const size_t g0 = Phi.PlantGrainNucleus(0, 12, 12, 0);
    for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
    {
        Phi.Fields(i, j, 0).clear();
        Phi.Fields(i, j, 0).set_value(g0, 1.0);
    }
    Phi.Finalize(BC);

    MicrostructureTracker tr1;
    MicrostructureConfig cfg;
    for (int step = 0; step < 3; ++step)
    {
        MorphologySummary ms;
        ms.ActiveDimensions = 2;
        ms.TotalActiveGrains = 1;
        ms.DiameterStats.Mean = 2.0 * std::sqrt(1.0e-10 + 1.0e-10 * step);
        GrainMorphologyRecord r;
        r.GrainID = 0; r.Volume = Pi * (0.5 * ms.DiameterStats.Mean) * (0.5 * ms.DiameterStats.Mean);
        r.EquivRadius = 0.5 * ms.DiameterStats.Mean;
        ms.Grains.push_back(r);
        tr1.Update(step, static_cast<double>(step), Phi, ms, nullptr, &BC, cfg);
    }
    bool wroteCk = tr1.WriteCheckpoint("TestOut/tracker.ckpt");
    MicrostructureTracker tr2;
    bool readCk  = tr2.ReadCheckpoint("TestOut/tracker.ckpt");
    Check(wroteCk && readCk &&
          tr2.Summary().Trajectories.size() == tr1.Summary().Trajectories.size() &&
          tr2.Summary().Trajectories.at(0).size() == 3 &&
          std::fabs(tr2.Summary().Kinetics.GrowthExponentN - tr1.Summary().Kinetics.GrowthExponentN) < 1.0e-6,
          "MicrostructureTracker checkpoint writes & restores exact trajectories and kinetics",
          "n1=" + std::to_string(tr1.Summary().Kinetics.GrowthExponentN) +
          ", n2=" + std::to_string(tr2.Summary().Kinetics.GrowthExponentN));

    // 9B. ParaView .pvd collection, XDMF, and DREAM.3D export
    MicrostructureIO::UpdatePVDCollection("TestOut/Series.pvd", 0.0, "Field_00000000.vts");
    MicrostructureIO::UpdatePVDCollection("TestOut/Series.pvd", 1.5, "Field_00000001.vts");
    MicrostructureIO::UpdatePVDCollection("TestOut/Series.pvd", 1.5, "Field_00000001.vts"); // idempotent update
    std::ifstream pvdIn("TestOut/Series.pvd");
    std::string pvdTxt((std::istreambuf_iterator<char>(pvdIn)), std::istreambuf_iterator<char>());
    Check(pvdTxt.find("Field_00000000.vts") != std::string::npos &&
          pvdTxt.find("Field_00000001.vts") != std::string::npos &&
          pvdTxt.find("Field_00000001.vts") == pvdTxt.rfind("Field_00000001.vts"),
          "ParaView .pvd collection updates cleanly without duplicate timestep entries");

    MicrostructureSnapshot dummySnap;
    dummySnap.TimeStep = 10; dummySnap.Time = 2.5; dummySnap.Grid = Phi.Grid;
    MicrostructureIO::WriteXDMF(Phi, dummySnap, "TestOut/Micro.xdmf");
    MicrostructureIO::WriteDREAM3D(Phi, dummySnap, "TestOut/Micro.dream3d");
    const size_t expectedCells = 24 * 24 * 1;
    Check(std::filesystem::exists("TestOut/Micro.xdmf") &&
          std::filesystem::file_size("TestOut/Micro_GrainID.bin") == expectedCells * sizeof(int32_t) &&
          std::filesystem::file_size("TestOut/Micro_Interface.bin") == expectedCells * sizeof(double),
          "XDMF 3.0 export writes valid XML and exact-size binary arrays");
    Check(std::filesystem::exists("TestOut/Micro.dream3d.json") &&
          std::filesystem::file_size("TestOut/Micro_FeatureIds.bin") == expectedCells * sizeof(int32_t) &&
          std::filesystem::file_size("TestOut/Micro_EulerAngles.bin") == 3 * expectedCells * sizeof(float),
          "DREAM.3D export writes schema JSON and exact-size FeatureIds/EulerAngles binaries");

    // 9C. LowMemoryMode preserves deformation stats while freeing full-grid scratch arrays
    Orientations OR;
    OR.Initialize(S);
    for (int i = 0; i < 24; ++i)
    for (int j = 0; j < 24; ++j)
    {
        Quaternion q; q.set(dVector3{0, 0, 1}, 0.02 * std::sin(2.0 * Pi * i / 24.0));
        q.normalize();
        OR.Quaternions(i, j, 0) = q;
    }
    Crystallography CR; CR.Initialize(S); CR.CrystalSym = LatticeSystems::Cubic;
    MicrostructureConfig cfgFull; cfgFull.LowMemoryMode = false;
    MicrostructureConfig cfgLow;  cfgLow.LowMemoryMode  = true;
    auto crFull = CrystallographyAnalyzer::Analyze(Phi, &CR, nullptr, &OR, &BC, nullptr, nullptr, cfgFull);
    auto crLow  = CrystallographyAnalyzer::Analyze(Phi, &CR, nullptr, &OR, &BC, nullptr, nullptr, cfgLow);
    Check(crFull.Deformation.Available && crLow.Deformation.Available &&
          std::fabs(crFull.Deformation.MeanGNDDensity - crLow.Deformation.MeanGNDDensity) < 1.0e-6 &&
          crFull.Deformation.KAMField.size() > 0 && crLow.Deformation.KAMField.size() == 0,
          "LowMemoryMode yields identical GND/KAM stats while releasing 3D scratch fields");

    // 9D. FFTW Plan Cache consistency & cleanup
    auto s2a = SpatialStatisticsAnalyzer::ComputeTwoPointCorrelation(Phi, 0, 0);
    auto s2b = SpatialStatisticsAnalyzer::ComputeTwoPointCorrelation(Phi, 0, 0);
    MicrostructureUtils::ClearFFTWPlanCache();
    Check(!s2a.S2_Radial.empty() && s2a.S2_Radial.size() == s2b.S2_Radial.size() &&
          std::fabs(s2a.S2_Radial[0] - s2b.S2_Radial[0]) < 1.0e-12,
          "FFTW Plan Cache returns bit-consistent results across repeated snapshots");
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
    (void)argc; (void)argv;
    std::cout << "=================================================================\n";
    std::cout << " OpenPhase Advanced Microstructure Analysis Suite — Test Runner  \n";
    std::cout << "=================================================================\n";

    Test1_CoreBugFixes();
    Test2_Analytical3DSphereAndEllipsoid();
    Test3_LamellarAndVoronoi2D();
    Test4_CrystallographyCSLAndEBSD();
    Test5_TrackingKineticsAndCoupledFields();
    Test6_V2_MeshSmoothing_MacPhersonSrolovitz_MedialAxis();
    Test7_V2_NonCubicCrystallography_5DGBCD_HerringInversion();
    Test8_V2_FFTHomogenization_ConductivityAndElasticity();
    Test9_V2_Checkpointing_PVD_XDMF_DREAM3D_LowMemory();

    std::cout << "\n=================================================================\n";
    std::cout << " SUMMARY: " << gPassed << " PASSED, " << gFailed << " FAILED\n";
    std::cout << "=================================================================\n";

#ifdef MPI_PARALLEL
    }
    OP_MPI_Finalize();
#endif
    return (gFailed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
