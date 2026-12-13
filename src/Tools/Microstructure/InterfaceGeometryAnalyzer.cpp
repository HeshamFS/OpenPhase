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

#include "Tools/Microstructure/InterfaceGeometryAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"
#include "Tools/Microstructure/MicrostructureIO.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace openphase
{

namespace
{
struct MPIXHaloDouble
{
    bool Enabled = false;
    bool HasLeft = false;
    bool HasRight = false;
    int  Ny = 1;
    int  Nz = 1;
    std::vector<double> Left;  ///< i = -1 slice (from rank r-1's i = Nx-1)
    std::vector<double> Right; ///< i = Nx slice (from rank r+1's i = 0)

    void Exchange(const Storage3D<double, 0>& field, const GridParameters& G, bool perX)
    {
        Enabled = (MicrostructureUtils::MPISize() > 1 && G.dNx && G.Nx < G.TotalNx);
        if (!Enabled) return;
        Ny = G.Ny; Nz = G.Nz;
        const size_t faceSz = static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
        std::vector<char> sendBuf(2 * faceSz * sizeof(double));
        double* dstL = reinterpret_cast<double*>(sendBuf.data());
        double* dstR = dstL + faceSz;
        for (int k = 0; k < Nz; ++k)
        for (int j = 0; j < Ny; ++j)
        {
            size_t id = static_cast<size_t>(k) * Ny + j;
            dstL[id] = field(0,        j, k); // this rank's left face
            dstR[id] = field(G.Nx - 1, j, k); // this rank's right face
        }
        auto all = MicrostructureUtils::MPIAllGatherBuffers(sendBuf);
        const int r = MicrostructureUtils::MPIRank();
        const int P = MicrostructureUtils::MPISize();
        if (r > 0 || perX)
        {
            int src = (r > 0) ? (r - 1) : (P - 1);
            Left.resize(faceSz);
            std::memcpy(Left.data(), all[static_cast<size_t>(src)].data() + faceSz * sizeof(double),
                        faceSz * sizeof(double));
            HasLeft = true;
        }
        if (r + 1 < P || perX)
        {
            int src = (r + 1 < P) ? (r + 1) : 0;
            Right.resize(faceSz);
            std::memcpy(Right.data(), all[static_cast<size_t>(src)].data(),
                        faceSz * sizeof(double));
            HasRight = true;
        }
    }
};

inline double SampleFieldSafe(const Storage3D<double, 0>& field,
                              int i, int j, int k,
                              const GridParameters& G,
                              bool perX, bool perY, bool perZ,
                              const MPIXHaloDouble* halo = nullptr)
{
    if (G.dNy)
    {
        if (j < 0 || j >= G.Ny) j = perY ? ((j % G.Ny + G.Ny) % G.Ny) : std::max(0, std::min(G.Ny - 1, j));
    }
    else j = 0;

    if (G.dNz)
    {
        if (k < 0 || k >= G.Nz) k = perZ ? ((k % G.Nz + G.Nz) % G.Nz) : std::max(0, std::min(G.Nz - 1, k));
    }
    else k = 0;

    if (G.dNx)
    {
        if (halo && halo->Enabled)
        {
            if (i < 0)     return halo->HasLeft  ? halo->Left [static_cast<size_t>(k) * halo->Ny + j] : field(0, j, k);
            if (i >= G.Nx) return halo->HasRight ? halo->Right[static_cast<size_t>(k) * halo->Ny + j] : field(G.Nx - 1, j, k);
        }
        else if (i < 0 || i >= G.Nx)
        {
            i = perX ? ((i % G.Nx + G.Nx) % G.Nx) : std::max(0, std::min(G.Nx - 1, i));
        }
    }
    else i = 0;

    return field(i, j, k);
}

bool ComputeImplicitCurvaturesWithHalo(const Storage3D<double, 0>& field,
                                       int i, int j, int k,
                                       const GridParameters& G,
                                       const BoundaryConditions* BC,
                                       const MPIXHaloDouble* halo,
                                       double& H, double& K,
                                       double& kappa1, double& kappa2,
                                       dVector3& unitNormal, double& gradMag)
{
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    auto f = [&](int ii, int jj, int kk) -> double
    {
        return SampleFieldSafe(field, ii, jj, kk, G, perX, perY, perZ, halo);
    };

    const double dx = G.dx;
    const double inv2dx  = 0.5 / dx;
    const double invdx2  = 1.0 / (dx * dx);
    const double inv4dx2 = 0.25 / (dx * dx);

    const double f0 = f(i, j, k);
    const double fx = G.dNx ? (f(i + 1, j, k) - f(i - 1, j, k)) * inv2dx : 0.0;
    const double fy = G.dNy ? (f(i, j + 1, k) - f(i, j - 1, k)) * inv2dx : 0.0;
    const double fz = G.dNz ? (f(i, j, k + 1) - f(i, j, k - 1)) * inv2dx : 0.0;

    const double g2 = fx * fx + fy * fy + fz * fz;
    gradMag = std::sqrt(g2);
    if (gradMag < 1.0e-8 / dx)
    {
        H = K = kappa1 = kappa2 = 0.0;
        unitNormal.set_to_zero();
        return false;
    }

    unitNormal = {-fx / gradMag, -fy / gradMag, -fz / gradMag};

    const double fxx = G.dNx ? (f(i + 1, j, k) + f(i - 1, j, k) - 2.0 * f0) * invdx2 : 0.0;
    const double fyy = G.dNy ? (f(i, j + 1, k) + f(i, j - 1, k) - 2.0 * f0) * invdx2 : 0.0;
    const double fzz = G.dNz ? (f(i, j, k + 1) + f(i, j, k - 1) - 2.0 * f0) * invdx2 : 0.0;

    const double fxy = (G.dNx && G.dNy)
        ? (f(i + 1, j + 1, k) - f(i + 1, j - 1, k) - f(i - 1, j + 1, k) + f(i - 1, j - 1, k)) * inv4dx2
        : 0.0;
    const double fxz = (G.dNx && G.dNz)
        ? (f(i + 1, j, k + 1) - f(i + 1, j, k - 1) - f(i - 1, j, k + 1) + f(i - 1, j, k - 1)) * inv4dx2
        : 0.0;
    const double fyz = (G.dNy && G.dNz)
        ? (f(i, j + 1, k + 1) - f(i, j + 1, k - 1) - f(i, j - 1, k + 1) + f(i, j - 1, k - 1)) * inv4dx2
        : 0.0;

    const double gHg = fx * (fxx * fx + fxy * fy + fxz * fz)
                     + fy * (fxy * fx + fyy * fy + fyz * fz)
                     + fz * (fxz * fx + fyz * fy + fzz * fz);
    const double trH = fxx + fyy + fzz;

    const int dim = G.Active();
    if (dim == 3)
    {
        H = (gHg - g2 * trH) / (2.0 * g2 * gradMag);
        const double Axx = fyy * fzz - fyz * fyz;
        const double Ayy = fxx * fzz - fxz * fxz;
        const double Azz = fxx * fyy - fxy * fxy;
        const double Axy = fxz * fyz - fxy * fzz;
        const double Axz = fxy * fyz - fxz * fyy;
        const double Ayz = fxy * fxz - fxx * fyz;
        const double gAdjg = fx * (Axx * fx + Axy * fy + Axz * fz)
                           + fy * (Axy * fx + Ayy * fy + Ayz * fz)
                           + fz * (Axz * fx + Ayz * fy + Azz * fz);
        K = gAdjg / (g2 * g2);
        const double disc = std::sqrt(std::max(0.0, H * H - K));
        kappa1 = H + disc;
        kappa2 = H - disc;
    }
    else if (dim == 2)
    {
        const double kappa = (gHg - g2 * trH) / (g2 * gradMag);
        H = kappa; K = 0.0; kappa1 = kappa; kappa2 = 0.0;
    }
    else
    {
        H = K = kappa1 = kappa2 = 0.0;
    }
    return true;
}

// Separable 1D [0.25, 0.5, 0.25] sub-voxel smoothing kernel (sigma ~ 0.707 dx)
// to suppress voxel staircasing artifacts before Goldman curvature differentiation.
Storage3D<double, 0> SubVoxelSmoothField(const Storage3D<double, 0>& src,
                                         const GridParameters& G,
                                         bool perX, bool perY, bool perZ)
{
    Storage3D<double, 0> a, b;
    a.Allocate(G, 0);
    b.Allocate(G, 0);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, src, 0, )
    {
        a(i, j, k) = src(i, j, k);
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    if (G.dNx && G.Nx > 1)
    {
        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, a, 0, )
        {
            b(i, j, k) = 0.25 * SampleFieldSafe(a, i - 1, j, k, G, perX, perY, perZ)
                       + 0.50 * a(i, j, k)
                       + 0.25 * SampleFieldSafe(a, i + 1, j, k, G, perX, perY, perZ);
        }
        OMP_PARALLEL_STORAGE_LOOP_END
        a = b;
    }
    if (G.dNy && G.Ny > 1)
    {
        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, a, 0, )
        {
            b(i, j, k) = 0.25 * SampleFieldSafe(a, i, j - 1, k, G, perX, perY, perZ)
                       + 0.50 * a(i, j, k)
                       + 0.25 * SampleFieldSafe(a, i, j + 1, k, G, perX, perY, perZ);
        }
        OMP_PARALLEL_STORAGE_LOOP_END
        a = b;
    }
    if (G.dNz && G.Nz > 1)
    {
        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, a, 0, )
        {
            b(i, j, k) = 0.25 * SampleFieldSafe(a, i, j, k - 1, G, perX, perY, perZ)
                       + 0.50 * a(i, j, k)
                       + 0.25 * SampleFieldSafe(a, i, j, k + 1, G, perX, perY, perZ);
        }
        OMP_PARALLEL_STORAGE_LOOP_END
        a = b;
    }
    return a;
}

void WeldMeshVertices(TriangleMesh& mesh, double weldTol)
{
    if (mesh.Vertices.empty() || mesh.Triangles.empty()) return;

    dVector3 vmin = mesh.Vertices[0];
    dVector3 vmax = mesh.Vertices[0];
    for (const auto& v : mesh.Vertices)
    {
        for (int c = 0; c < 3; ++c)
        {
            if (v[c] < vmin[c]) vmin[c] = v[c];
            if (v[c] > vmax[c]) vmax[c] = v[c];
        }
    }
    const double diag = (vmax - vmin).abs();
    const double tol  = std::max(weldTol, 1.0e-7 * std::max(diag, 1.0e-12));
    const double invT = 1.0 / tol;

    std::map<std::tuple<long long, long long, long long>, size_t> vmap;
    std::vector<dVector3> newVerts;
    std::vector<size_t> remap(mesh.Vertices.size(), 0);
    newVerts.reserve(mesh.Vertices.size());

    for (size_t i = 0; i < mesh.Vertices.size(); ++i)
    {
        const auto& v = mesh.Vertices[i];
        auto key = std::make_tuple(
            static_cast<long long>(std::llround(v[0] * invT)),
            static_cast<long long>(std::llround(v[1] * invT)),
            static_cast<long long>(std::llround(v[2] * invT)));
        auto it = vmap.find(key);
        if (it == vmap.end())
        {
            size_t id = newVerts.size();
            vmap.emplace(key, id);
            newVerts.push_back(v);
            remap[i] = id;
        }
        else
        {
            remap[i] = it->second;
        }
    }

    std::vector<std::array<size_t, 3>> newTris;
    newTris.reserve(mesh.Triangles.size());
    for (const auto& t : mesh.Triangles)
    {
        size_t a = remap[t[0]];
        size_t b = remap[t[1]];
        size_t c = remap[t[2]];
        if (a != b && b != c && c != a)
        {
            newTris.push_back({a, b, c});
        }
    }

    mesh.Vertices.swap(newVerts);
    mesh.Triangles.swap(newTris);
}
} // anonymous namespace

bool InterfaceGeometryAnalyzer::ComputeImplicitCurvatures(const Storage3D<double, 0>& field,
                                                          int i, int j, int k,
                                                          const GridParameters& G,
                                                          const BoundaryConditions* BC,
                                                          double& H, double& K,
                                                          double& kappa1, double& kappa2,
                                                          dVector3& unitNormal, double& gradMag)
{
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    auto f = [&](int ii, int jj, int kk) -> double
    {
        return SampleFieldSafe(field, ii, jj, kk, G, perX, perY, perZ);
    };

    const double dx = G.dx;
    const double inv2dx  = 0.5 / dx;
    const double invdx2  = 1.0 / (dx * dx);
    const double inv4dx2 = 0.25 / (dx * dx);

    const double f0 = f(i, j, k);
    const double fx = G.dNx ? (f(i + 1, j, k) - f(i - 1, j, k)) * inv2dx : 0.0;
    const double fy = G.dNy ? (f(i, j + 1, k) - f(i, j - 1, k)) * inv2dx : 0.0;
    const double fz = G.dNz ? (f(i, j, k + 1) - f(i, j, k - 1)) * inv2dx : 0.0;

    const double g2 = fx * fx + fy * fy + fz * fz;
    gradMag = std::sqrt(g2);
    if (gradMag < 1.0e-8 / dx)
    {
        H = K = kappa1 = kappa2 = 0.0;
        unitNormal.set_to_zero();
        return false;
    }

    // Outward normal of phase {phi > 0.5} points in direction of -grad(phi)
    unitNormal = {-fx / gradMag, -fy / gradMag, -fz / gradMag};

    const double fxx = G.dNx ? (f(i + 1, j, k) + f(i - 1, j, k) - 2.0 * f0) * invdx2 : 0.0;
    const double fyy = G.dNy ? (f(i, j + 1, k) + f(i, j - 1, k) - 2.0 * f0) * invdx2 : 0.0;
    const double fzz = G.dNz ? (f(i, j, k + 1) + f(i, j, k - 1) - 2.0 * f0) * invdx2 : 0.0;

    const double fxy = (G.dNx && G.dNy)
        ? (f(i + 1, j + 1, k) - f(i + 1, j - 1, k) - f(i - 1, j + 1, k) + f(i - 1, j - 1, k)) * inv4dx2
        : 0.0;
    const double fxz = (G.dNx && G.dNz)
        ? (f(i + 1, j, k + 1) - f(i + 1, j, k - 1) - f(i - 1, j, k + 1) + f(i - 1, j, k - 1)) * inv4dx2
        : 0.0;
    const double fyz = (G.dNy && G.dNz)
        ? (f(i, j + 1, k + 1) - f(i, j + 1, k - 1) - f(i, j - 1, k + 1) + f(i, j - 1, k - 1)) * inv4dx2
        : 0.0;

    // Exact Goldman (2005) implicit surface curvature formulas (singularity-free!)
    // For phi = 1 inside a convex sphere of radius R and phi = 0 outside:
    //   grad(phi) points INWARD, outward normal n = -grad(phi)/|grad(phi)|
    //   Mean curvature H = +0.5 * div(n) = (grad^T H_phi grad - |grad|^2 tr(H_phi)) / (2 |grad|^3) > 0 for convex sphere!
    const double gHg = fx * (fxx * fx + fxy * fy + fxz * fz)
                     + fy * (fxy * fx + fyy * fy + fyz * fz)
                     + fz * (fxz * fx + fyz * fy + fzz * fz);
    const double trH = fxx + fyy + fzz;

    const int dim = G.Active();
    if (dim == 3)
    {
        H = (gHg - g2 * trH) / (2.0 * g2 * gradMag);

        // Cofactor (adjugate) matrix of Hessian H_phi
        const double Axx = fyy * fzz - fyz * fyz;
        const double Ayy = fxx * fzz - fxz * fxz;
        const double Azz = fxx * fyy - fxy * fxy;
        const double Axy = fxz * fyz - fxy * fzz;
        const double Axz = fxy * fyz - fxz * fyy;
        const double Ayz = fxy * fxz - fxx * fyz;

        const double gAdjg = fx * (Axx * fx + Axy * fy + Axz * fz)
                           + fy * (Axy * fx + Ayy * fy + Ayz * fz)
                           + fz * (Axz * fx + Ayz * fy + Azz * fz);
        K = gAdjg / (g2 * g2);

        const double disc = std::sqrt(std::max(0.0, H * H - K));
        kappa1 = H + disc;
        kappa2 = H - disc;
    }
    else if (dim == 2)
    {
        // 2D curve curvature kappa = (gHg - g2 * trH) / |grad|^3 (equals 1/R for convex circle)
        const double kappa = (gHg - g2 * trH) / (g2 * gradMag);
        H = kappa;
        K = 0.0;
        kappa1 = kappa;
        kappa2 = 0.0;
    }
    else
    {
        H = K = kappa1 = kappa2 = 0.0;
    }
    return true;
}

double InterfaceGeometryAnalyzer::ComputeCubicalEulerCharacteristic(const Storage3D<int, 0>& mask,
                                                                    const GridParameters& G,
                                                                    const BoundaryConditions* BC)
{
    // Exact cubical-complex Euler characteristic:
    // 3D: chi = n_vertices - n_edges + n_faces - n_cubes (for voxelized solid where each foreground voxel is a closed unit cube)
    // Equivalently, a dual vertex (grid corner) belongs to the complex iff ANY of its 8 incident voxels is 1;
    // an edge belongs iff ANY of its 4 incident voxels is 1; a face belongs iff ANY of its 2 incident voxels is 1;
    // a cube belongs iff the voxel itself is 1!
    // Check on a single isolated voxel (1x1x1): V=8, E=12, F=6, C=1 => chi = 8 - 12 + 6 - 1 = 1!
    // (Closed 2D surface boundary of a ball has surface Euler char = 2 * chi_solid = 2 for solid ball, 2 - 2g in general.)
    // Wait: let's be crystal clear about standard convention in Minkowski functionals!
    // For a 3D solid body B (e.g. a single sphere):
    //   Solid Euler characteristic chi(B) = 1 (1 component, 0 tunnels, 0 cavities -> chi = b0 - b1 + b2 = 1 - 0 + 0 = 1)
    //   Boundary surface Euler characteristic chi(dB) = 2 * chi(B) = 2 = (1 / 2pi) * int_{dB} K dS!
    // Let's return chi(B) = b0 - b1 + b2 (solid Euler characteristic, standard in Minkowski functionals:
    //   1 sphere -> chi = 1, 1 torus -> chi = 0, 1 hollow shell -> chi = 2; in 2D: 1 disk -> chi = 1, 1 ring -> chi = 0).

    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;

    // MPI slab support: gather rank (r-1)'s i = Nx-1 face to supply exact i = -1 halo for X-split slabs
    const bool mpiSplitX = (MicrostructureUtils::MPISize() > 1 && G.dNx && Nx < G.TotalNx);
    std::vector<uint8_t> haloMinusX;
    bool hasLeftHalo = false;
    if (mpiSplitX)
    {
        const size_t faceSz = static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
        std::vector<char> rightFace(faceSz, 0);
        for (int k = 0; k < Nz; ++k)
        for (int j = 0; j < Ny; ++j)
        {
            rightFace[static_cast<size_t>(k) * Ny + j] = mask(Nx - 1, j, k) ? 1 : 0;
        }
        auto allFaces = MicrostructureUtils::MPIAllGatherBuffers(rightFace);
        int myRank = MicrostructureUtils::MPIRank();
        int nRanks = MicrostructureUtils::MPISize();
        if (myRank > 0 || perX)
        {
            int srcRank = (myRank > 0) ? (myRank - 1) : (nRanks - 1);
            const auto& src = allFaces[static_cast<size_t>(srcRank)];
            if (src.size() == faceSz)
            {
                haloMinusX.resize(faceSz);
                for (size_t idx = 0; idx < faceSz; ++idx) haloMinusX[idx] = static_cast<uint8_t>(src[idx]);
                hasLeftHalo = true;
            }
        }
    }

    auto m = [&](int i, int j, int k) -> int
    {
        if (G.dNy) { if (perY) j = (j + Ny) % Ny; else if (j < 0 || j >= Ny) return 0; } else j = 0;
        if (G.dNz) { if (perZ) k = (k + Nz) % Nz; else if (k < 0 || k >= Nz) return 0; } else k = 0;
        if (G.dNx)
        {
            if (mpiSplitX)
            {
                if (i == -1) return hasLeftHalo ? static_cast<int>(haloMinusX[static_cast<size_t>(k) * Ny + j]) : 0;
                if (i < 0 || i >= Nx) return 0;
            }
            else
            {
                if (perX) i = (i + Nx) % Nx;
                else if (i < 0 || i >= Nx) return 0;
            }
        }
        else i = 0;
        return mask(i, j, k) ? 1 : 0;
    };

    const int dim = G.Active();
    long long nV = 0, nE = 0, nF = 0, nC = 0;

    if (dim == 3)
    {
        const bool isLastRankX = (!mpiSplitX) || (G.OffsetX + Nx >= G.TotalNx);
        const int iEnd = (perX || !isLastRankX) ? Nx : (Nx + 1);
        const int jEnd = perY ? Ny : (Ny + 1);
        const int kEnd = perZ ? Nz : (Nz + 1);

        // Vertices (grid corners (i,j,k) incident to voxels i-1..i, j-1..j, k-1..k)
        #pragma omp parallel for collapse(3) reduction(+:nV)
        for (int k = 0; k < kEnd; ++k)
        for (int j = 0; j < jEnd; ++j)
        for (int i = 0; i < iEnd; ++i)
        {
            if (m(i-1,j-1,k-1) || m(i,j-1,k-1) || m(i-1,j,k-1) || m(i,j,k-1) ||
                m(i-1,j-1,k  ) || m(i,j-1,k  ) || m(i-1,j,k  ) || m(i,j,k  ))
                nV++;
        }

        // X-edges: span [i, i+1] at corner (j, k)
        #pragma omp parallel for collapse(3) reduction(+:nE)
        for (int k = 0; k < kEnd; ++k)
        for (int j = 0; j < jEnd; ++j)
        for (int i = 0; i < Nx;   ++i)
        {
            if (m(i,j-1,k-1) || m(i,j,k-1) || m(i,j-1,k) || m(i,j,k)) nE++;
        }
        // Y-edges
        #pragma omp parallel for collapse(3) reduction(+:nE)
        for (int k = 0; k < kEnd; ++k)
        for (int j = 0; j < Ny;   ++j)
        for (int i = 0; i < iEnd; ++i)
        {
            if (m(i-1,j,k-1) || m(i,j,k-1) || m(i-1,j,k) || m(i,j,k)) nE++;
        }
        // Z-edges
        #pragma omp parallel for collapse(3) reduction(+:nE)
        for (int k = 0; k < Nz;   ++k)
        for (int j = 0; j < jEnd; ++j)
        for (int i = 0; i < iEnd; ++i)
        {
            if (m(i-1,j-1,k) || m(i,j-1,k) || m(i-1,j,k) || m(i,j,k)) nE++;
        }

        // XY-faces (constant k)
        #pragma omp parallel for collapse(3) reduction(+:nF)
        for (int k = 0; k < kEnd; ++k)
        for (int j = 0; j < Ny;   ++j)
        for (int i = 0; i < Nx;   ++i)
        {
            if (m(i,j,k-1) || m(i,j,k)) nF++;
        }
        // XZ-faces (constant j)
        #pragma omp parallel for collapse(3) reduction(+:nF)
        for (int k = 0; k < Nz;   ++k)
        for (int j = 0; j < jEnd; ++j)
        for (int i = 0; i < Nx;   ++i)
        {
            if (m(i,j-1,k) || m(i,j,k)) nF++;
        }
        // YZ-faces (constant i)
        #pragma omp parallel for collapse(3) reduction(+:nF)
        for (int k = 0; k < Nz;   ++k)
        for (int j = 0; j < Ny;   ++j)
        for (int i = 0; i < iEnd; ++i)
        {
            if (m(i-1,j,k) || m(i,j,k)) nF++;
        }

        // Cubes
        #pragma omp parallel for collapse(3) reduction(+:nC)
        for (int k = 0; k < Nz; ++k)
        for (int j = 0; j < Ny; ++j)
        for (int i = 0; i < Nx; ++i)
        {
            if (m(i,j,k)) nC++;
        }

        double localChi = static_cast<double>(nV - nE + nF - nC);
        return mpiSplitX ? MicrostructureUtils::MPIAllReduceSum(localChi) : localChi;
    }
    else if (dim == 2)
    {
        // Identify the 2 active axes
        int ax0 = G.dNx ? 0 : 1;
        int ax1 = (ax0 == 0) ? (G.dNy ? 1 : 2) : 2;
        int N0 = (ax0 == 0) ? Nx : Ny;
        int N1 = (ax1 == 1) ? Ny : Nz;
        bool p0 = (ax0 == 0) ? perX : perY;
        bool p1 = (ax1 == 1) ? perY : perZ;

        auto m2 = [&](int a, int b) -> int
        {
            int c[3] = {0, 0, 0};
            c[ax0] = a;
            c[ax1] = b;
            return m(c[0], c[1], c[2]);
        };

        int e0 = p0 ? N0 : (N0 + 1);
        int e1 = p1 ? N1 : (N1 + 1);
        for (int b = 0; b < e1; ++b)
        for (int a = 0; a < e0; ++a)
        {
            if (m2(a-1,b-1) || m2(a,b-1) || m2(a-1,b) || m2(a,b)) nV++;
        }
        for (int b = 0; b < e1; ++b)
        for (int a = 0; a < N0; ++a)
        {
            if (m2(a,b-1) || m2(a,b)) nE++;
        }
        for (int b = 0; b < N1; ++b)
        for (int a = 0; a < e0; ++a)
        {
            if (m2(a-1,b) || m2(a,b)) nE++;
        }
        for (int b = 0; b < N1; ++b)
        for (int a = 0; a < N0; ++a)
        {
            if (m2(a,b)) nF++;
        }
        return static_cast<double>(nV - nE + nF);
    }

    return 0.0;
}

InterfaceGeometrySummary InterfaceGeometryAnalyzer::Analyze(const PhaseField& Phase,
                                                            const BoundaryConditions* BC,
                                                            const MicrostructureConfig& cfg)
{
    InterfaceGeometrySummary summary;
    const auto& G = Phase.Grid;
    const int dim = G.Active();
    const double cellVol = G.CellVolume();
    const double totalDomainVol = G.TotalVolume();
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);

    summary.PhaseMinkowski.resize(nPhases);

    // Collect ISD samples & Fabric tensor across all phase interfaces (or phase 0 for binary)
    std::vector<double> isdK1, isdK2, isdH, isdK, isdS, isdC, isdWeights;
    dMatrix3x3 fabricSum = dMatrix3x3::ZeroTensor();
    double fabricWeightSum = 0.0;

    // Velocity-vs-curvature dynamics samples (if FieldsDot is populated)
    std::vector<double> dynVn, dynH;
    const bool hasDot = (Phase.FieldsDot.size() > 0);

    // Allocate reusable scalar phase fraction & binary mask storages
    Storage3D<double, 0> phaseField;
    Storage3D<int, 0>    phaseMask;
    phaseField.Allocate(G, 0);
    phaseMask.Allocate(G, 0);

    for (size_t p = 0; p < nPhases; ++p)
    {
        auto& mf = summary.PhaseMinkowski[p];
        mf.PhaseIndex = p;

        double vol = 0.0;
        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, reduction(+:vol))
        {
            double val = 0.0;
            for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
            {
                if (it->index < Phase.FieldsProperties.size() &&
                    Phase.FieldsProperties[it->index].Phase == p)
                {
                    val += it->value;
                }
            }
            phaseField(i, j, k) = val;
            phaseMask(i, j, k)  = (val >= cfg.InterfaceThreshold) ? 1 : 0;
            vol += val * cellVol;
        }
        OMP_PARALLEL_STORAGE_LOOP_END

        // Optional sub-voxel smoothing before curvature differentiation to eliminate voxel staircasing
        const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
        const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
        const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;
        Storage3D<double, 0> curvField;
        const Storage3D<double, 0>* curvSrc = &phaseField;
        if (cfg.EnableSubVoxelRefinement)
        {
            curvField = SubVoxelSmoothField(phaseField, G, perX, perY, perZ);
            curvSrc   = &curvField;
        }

        MPIXHaloDouble mpiHalo;
        mpiHalo.Exchange(*curvSrc, G, perX);

        double surfArea = 0.0;
        double intMeanCurv = 0.0;
        double intGaussCurv = 0.0;

        // Avoid double-counting interfaces in 2-phase systems: collect ISD/fabric on phase 0
        // (or on all phases if nPhases == 1 / > 2, weighting by 0.5 when nPhases > 2)
        const bool collectISD = (nPhases == 2) ? (p == 0) : true;

        STORAGE_LOOP_BEGIN(i, j, k, phaseField, 0)
        {
            double val = (*curvSrc)(i, j, k);
            // Focus on interface band where gradient is well-defined
            if (val <= 1.0e-4 || val >= 1.0 - 1.0e-4) continue;

            double H = 0.0, K = 0.0, k1 = 0.0, k2 = 0.0, gradMag = 0.0;
            dVector3 unitN;
            if (!ComputeImplicitCurvaturesWithHalo(*curvSrc, i, j, k, G, BC, &mpiHalo, H, K, k1, k2, unitN, gradMag))
            {
                continue;
            }

            const double dS = gradMag * cellVol;
            surfArea += dS;

            // Only integrate curvature in the core of the interface (0.15..0.85) to avoid
            // numerical derivative noise at diffuse-interface tails where |grad phi| -> 0,
            // rescaled so weights still match total surface area.
            if (val >= 0.10 && val <= 0.90)
            {
                intMeanCurv  += H * dS;
                intGaussCurv += K * dS;

                if (collectISD)
                {
                    for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                    {
                        fabricSum(a, b) += dS * unitN[a] * unitN[b];
                    }
                    fabricWeightSum += dS;

                    // Koenderink Shape Index S in [-1, 1] and Curvedness C >= 0
                    const double denom = k1 - k2;
                    double S = (std::fabs(denom) > 1.0e-12)
                             ? (2.0 / Pi) * std::atan((k1 + k2) / denom)
                             : ((k1 >= 0.0) ? 1.0 : -1.0);
                    double C = std::sqrt(0.5 * (k1 * k1 + k2 * k2));

                    isdK1.push_back(k1);
                    isdK2.push_back(k2);
                    isdH.push_back(H);
                    isdK.push_back(K);
                    isdS.push_back(S);
                    isdC.push_back(C);
                    isdWeights.push_back(dS);

                    if (hasDot && val >= 0.25 && val <= 0.75)
                    {
                        double phiDot = 0.0;
                        for (auto dit = Phase.FieldsDot(i, j, k).cbegin();
                                  dit != Phase.FieldsDot(i, j, k).cend(); ++dit)
                        {
                            if (dit->indexA < Phase.FieldsProperties.size() &&
                                Phase.FieldsProperties[dit->indexA].Phase == p)
                                phiDot += dit->value1;
                            if (dit->indexB < Phase.FieldsProperties.size() &&
                                Phase.FieldsProperties[dit->indexB].Phase == p)
                                phiDot += dit->value2;
                        }
                        if (std::fabs(phiDot) > 0.0)
                        {
                            double vn = phiDot / gradMag;
                            dynVn.push_back(vn);
                            dynH.push_back(H);
                        }
                    }
                }
            }
        }
        STORAGE_LOOP_END

        // Rescale curvature integrals from core band [0.10, 0.90] to full surface area
        // (for symmetric profile, core captures ~0.8 of int |grad phi| dV)
        double coreArea = 0.0;
        STORAGE_LOOP_BEGIN(i, j, k, phaseField, 0)
        {
            double val = (*curvSrc)(i, j, k);
            if (val >= 0.10 && val <= 0.90)
            {
                double H, K, k1, k2, gm;
                dVector3 un;
                if (ComputeImplicitCurvaturesWithHalo(*curvSrc, i, j, k, G, BC, &mpiHalo, H, K, k1, k2, un, gm))
                    coreArea += gm * cellVol;
            }
        }
        STORAGE_LOOP_END

        vol          = MicrostructureUtils::MPIAllReduceSum(vol);
        surfArea     = MicrostructureUtils::MPIAllReduceSum(surfArea);
        coreArea     = MicrostructureUtils::MPIAllReduceSum(coreArea);
        intMeanCurv  = MicrostructureUtils::MPIAllReduceSum(intMeanCurv);
        intGaussCurv = MicrostructureUtils::MPIAllReduceSum(intGaussCurv);

        const double bandScale = (coreArea > 1.0e-30) ? (surfArea / coreArea) : 1.0;

        mf.W0_Volume           = vol;
        mf.W1_SurfaceArea      = surfArea;
        mf.W2_IntMeanCurv      = intMeanCurv * bandScale;
        mf.EulerCharIntegral   = (dim == 3) ? ((intGaussCurv * bandScale) / (4.0 * Pi)) : 0.0;
        mf.W3_EulerChar        = ComputeCubicalEulerCharacteristic(phaseMask, G, BC);
        mf.SpecificSurfaceArea = (totalDomainVol > 0.0) ? (surfArea / totalDomainVol) : 0.0;
        mf.Genus               = (dim == 3) ? (1.0 - mf.W3_EulerChar) : 0.0;
        mf.SpecificGenus       = (totalDomainVol > 0.0) ? (mf.Genus / totalDomainVol) : 0.0;
    }

    // If single-phase polycrystal (nPhases == 1), phaseField is identically 1 everywhere;
    // compute ISD & Fabric Tensor across individual grain interfaces instead!
    if (nPhases == 1 && isdWeights.empty())
    {
        const size_t nFields = Phase.FieldsProperties.size();
        for (size_t idx = 0; idx < nFields; ++idx)
        {
            if (!Phase.FieldsProperties[idx].Exist || Phase.FieldsProperties[idx].Volume < cfg.MinGrainVolumeCells)
                continue;

            OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
            {
                phaseField(i, j, k) = Phase.Fields(i, j, k).get_value(idx);
            }
            OMP_PARALLEL_STORAGE_LOOP_END

            STORAGE_LOOP_BEGIN(i, j, k, phaseField, 0)
            {
                double val = phaseField(i, j, k);
                if (val < 0.15 || val > 0.85) continue;
                double H = 0.0, K = 0.0, k1 = 0.0, k2 = 0.0, gradMag = 0.0;
                dVector3 unitN;
                if (!ComputeImplicitCurvatures(phaseField, i, j, k, G, BC, H, K, k1, k2, unitN, gradMag))
                    continue;
                const double dS = 0.5 * gradMag * cellVol; // half-weight per grain side
                for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    fabricSum(a, b) += dS * unitN[a] * unitN[b];
                fabricWeightSum += dS;

                const double denom = k1 - k2;
                double S = (std::fabs(denom) > 1.0e-12)
                         ? (2.0 / Pi) * std::atan((k1 + k2) / denom)
                         : ((k1 >= 0.0) ? 1.0 : -1.0);
                double C = std::sqrt(0.5 * (k1 * k1 + k2 * k2));
                isdK1.push_back(k1);
                isdK2.push_back(k2);
                isdH.push_back(H);
                isdK.push_back(K);
                isdS.push_back(S);
                isdC.push_back(C);
                isdWeights.push_back(dS);
            }
            STORAGE_LOOP_END
        }
    }

    // Assemble Fabric Tensor
    fabricWeightSum = MicrostructureUtils::MPIAllReduceSum(fabricWeightSum);
    for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
    {
        fabricSum(a, b) = MicrostructureUtils::MPIAllReduceSum(fabricSum(a, b));
    }

    if (fabricWeightSum > 1.0e-30)
    {
        summary.InterfaceFabric.SecondOrder = fabricSum * (1.0 / fabricWeightSum);
        dMatrix3x3 eigVecs;
        MicrostructureUtils::SymmetricEigen3x3(summary.InterfaceFabric.SecondOrder,
                                               summary.InterfaceFabric.EigenValues,
                                               eigVecs);
        summary.InterfaceFabric.PrincipalDir = {eigVecs(0, 0), eigVecs(1, 0), eigVecs(2, 0)};
        const double l1 = summary.InterfaceFabric.EigenValues[0];
        const double l2 = summary.InterfaceFabric.EigenValues[1];
        const double l3 = summary.InterfaceFabric.EigenValues[2];
        if (l1 > 1.0e-15)
        {
            const double lmin = (dim == 3) ? l3 : l2;
            summary.InterfaceFabric.AnisotropyIndex = std::max(0.0, 1.0 - lmin / l1);
            summary.InterfaceFabric.LinearityIndex  = std::max(0.0, (l1 - l2) / l1);
            summary.InterfaceFabric.PlanarityIndex  = (dim == 3) ? std::max(0.0, (l2 - l3) / l1) : 0.0;
        }
    }

    // Assemble ISD
    if (!isdWeights.empty())
    {
        summary.ISD.MeanCurvatureStats  = MicrostructureUtils::ComputeStats(isdH, isdWeights);
        summary.ISD.GaussCurvatureStats = MicrostructureUtils::ComputeStats(isdK, isdWeights);
        summary.ISD.CurvednessStats     = MicrostructureUtils::ComputeStats(isdC, isdWeights);

        summary.ISD.Kappa1Kappa2 = MicrostructureUtils::BuildHistogram2D(
            isdK2, isdK1, cfg.ISDBins, cfg.ISDBins, 0.0, 0.0, 0.0, 0.0, true, isdWeights);

        double maxC = std::max(summary.ISD.CurvednessStats.D95 * 1.2, 1.0e-12);
        summary.ISD.ShapeIndexCurvedness = MicrostructureUtils::BuildHistogram2D(
            isdS, isdC, cfg.ISDBins, cfg.ISDBins, -1.0, 1.0, 0.0, maxC, false, isdWeights);

        double wTot = 0.0, wSph = 0.0, wCyl = 0.0, wSad = 0.0, wPln = 0.0;
        const double planarThresh = 0.05 / (G.iWidth * G.dx);
        for (size_t i = 0; i < isdWeights.size(); ++i)
        {
            const double w = isdWeights[i];
            wTot += w;
            if (isdC[i] < planarThresh) { wPln += w; continue; }
            const double aS = std::fabs(isdS[i]);
            if (aS > 0.75)      wSph += w;
            else if (aS > 0.25) wCyl += w;
            else                wSad += w;
        }
        if (wTot > 0.0)
        {
            summary.ISD.PlanarFraction      = wPln / wTot;
            summary.ISD.SphericalFraction   = wSph / wTot;
            summary.ISD.CylindricalFraction = wCyl / wTot;
            summary.ISD.SaddleFraction      = wSad / wTot;
        }
    }

    // Interface dynamics
    if (dynVn.size() >= 3)
    {
        summary.Dynamics.Available = true;
        summary.Dynamics.NormalVelocityStats = MicrostructureUtils::ComputeStats(dynVn);
        auto fit = MicrostructureUtils::LinearRegression(dynH, dynVn);
        if (fit.Valid)
        {
            // v_n = -M * gamma * H (in curvature-driven growth)
            summary.Dynamics.EffectiveReducedMobility   = -fit.Slope;
            summary.Dynamics.VelocityCurvatureIntercept =  fit.Intercept;
            summary.Dynamics.VelocityCurvatureR2        =  fit.R2;
        }
    }

    // Optional sub-voxel smoothed surface mesh discrete curvature analysis (3D)
    if (cfg.EnableSubVoxelRefinement && dim == 3 && nPhases >= 2)
    {
        TriangleMesh mesh = MicrostructureIO::ExtractPhaseSurfaceMesh(Phase, 0, cfg.InterfaceThreshold);
        if (!mesh.Triangles.empty())
        {
            SmoothMeshTaubin(mesh, cfg.TaubinSmoothIterations);
            summary.SmoothedMeshStats = ComputeMeshCurvatures(mesh);
        }
    }

    return summary;
}

void InterfaceGeometryAnalyzer::SmoothMeshTaubin(TriangleMesh& mesh,
                                                 int iterations,
                                                 double lambda,
                                                 double mu,
                                                 double weldTol)
{
    if (mesh.Vertices.empty() || mesh.Triangles.empty()) return;

    // 1. Weld coincident Marching-Tetrahedra vertices into a manifold vertex index
    WeldMeshVertices(mesh, weldTol);
    const size_t nV = mesh.Vertices.size();
    if (nV == 0 || iterations <= 0) return;

    // 2. Build 1-ring vertex adjacency + detect boundary edges (keep boundary vertices pinned)
    std::vector<std::vector<size_t>> adj(nV);
    std::map<std::pair<size_t, size_t>, int> edgeCount;
    for (const auto& t : mesh.Triangles)
    {
        for (int e = 0; e < 3; ++e)
        {
            size_t a = t[e];
            size_t b = t[(e + 1) % 3];
            adj[a].push_back(b);
            adj[b].push_back(a);
            auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
            edgeCount[key]++;
        }
    }
    for (size_t i = 0; i < nV; ++i)
    {
        auto& nb = adj[i];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    std::vector<bool> isBoundary(nV, false);
    for (const auto& kv : edgeCount)
    {
        if (kv.second == 1)
        {
            isBoundary[kv.first.first]  = true;
            isBoundary[kv.first.second] = true;
        }
    }

    std::vector<dVector3> next(nV);
    auto laplacianPass = [&](double factor)
    {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nV; ++i)
        {
            if (isBoundary[i] || adj[i].empty())
            {
                next[i] = mesh.Vertices[i];
                continue;
            }
            dVector3 avg = dVector3::ZeroVector();
            for (size_t nb : adj[i]) avg += mesh.Vertices[nb];
            avg *= (1.0 / static_cast<double>(adj[i].size()));
            next[i] = mesh.Vertices[i] + (avg - mesh.Vertices[i]) * factor;
        }
        mesh.Vertices.swap(next);
    };

    for (int it = 0; it < iterations; ++it)
    {
        laplacianPass(lambda);
        laplacianPass(mu);
    }
}

MeshCurvatureStats InterfaceGeometryAnalyzer::ComputeMeshCurvatures(const TriangleMesh& meshIn)
{
    MeshCurvatureStats stats;
    if (meshIn.Vertices.empty() || meshIn.Triangles.empty()) return stats;

    TriangleMesh mesh = meshIn;
    WeldMeshVertices(mesh, 1.0e-12);
    const size_t nV = mesh.Vertices.size();
    const size_t nF = mesh.Triangles.size();
    if (nV == 0 || nF == 0) return stats;

    stats.Available    = true;
    stats.NumVertices  = nV;
    stats.NumTriangles = nF;

    std::vector<dVector3> faceNormal(nF, dVector3::ZeroVector());
    std::vector<dVector3> faceCentroid(nF, dVector3::ZeroVector());
    std::vector<double>   faceArea(nF, 0.0);

    double totalArea   = 0.0;
    double signedVol6  = 0.0;

    for (size_t f = 0; f < nF; ++f)
    {
        const auto& t = mesh.Triangles[f];
        const dVector3& v0 = mesh.Vertices[t[0]];
        const dVector3& v1 = mesh.Vertices[t[1]];
        const dVector3& v2 = mesh.Vertices[t[2]];

        dVector3 e1 = v1 - v0;
        dVector3 e2 = v2 - v0;
        dVector3 cr = e1.cross(e2);
        double mag  = cr.abs();
        double area = 0.5 * mag;
        faceArea[f] = area;
        totalArea  += area;
        faceCentroid[f] = (v0 + v1 + v2) * (1.0 / 3.0);
        if (mag > 1.0e-30) faceNormal[f] = cr * (1.0 / mag);
        signedVol6 += v0 * cr;
    }

    // Orient face normals consistently outward if closed signed volume is negative
    const double orientSign = (signedVol6 < 0.0) ? -1.0 : 1.0;
    if (orientSign < 0.0)
    {
        for (size_t f = 0; f < nF; ++f) faceNormal[f] *= -1.0;
    }

    stats.MeshArea   = totalArea;
    stats.MeshVolume = std::fabs(signedVol6) / 6.0;

    // Build edge incidence for dihedral mean curvature integral and Euler characteristic
    std::map<std::pair<size_t, size_t>, std::vector<size_t>> edgeFaces;
    std::vector<double>   vertArea(nV, 0.0);
    std::vector<double>   angleSum(nV, 0.0);
    std::vector<dVector3> vertNormal(nV, dVector3::ZeroVector());
    std::vector<dVector3> cotLap(nV, dVector3::ZeroVector());

    auto safeCot = [](const dVector3& u, const dVector3& v) -> double
    {
        double dot = u * v;
        double cr  = u.cross(v).abs();
        if (cr < 1.0e-18) return 0.0;
        double c = dot / cr;
        return std::max(-20.0, std::min(20.0, c));
    };

    for (size_t f = 0; f < nF; ++f)
    {
        const auto& t = mesh.Triangles[f];
        const size_t i0 = t[0], i1 = t[1], i2 = t[2];
        const dVector3& v0 = mesh.Vertices[i0];
        const dVector3& v1 = mesh.Vertices[i1];
        const dVector3& v2 = mesh.Vertices[i2];

        const double a3 = faceArea[f] / 3.0;
        vertArea[i0] += a3; vertArea[i1] += a3; vertArea[i2] += a3;
        vertNormal[i0] += faceNormal[f] * faceArea[f];
        vertNormal[i1] += faceNormal[f] * faceArea[f];
        vertNormal[i2] += faceNormal[f] * faceArea[f];

        auto addAngle = [&](size_t idx, const dVector3& p, const dVector3& q, const dVector3& r)
        {
            dVector3 u = q - p;
            dVector3 w = r - p;
            double lu = u.abs(), lw = w.abs();
            if (lu > 1.0e-30 && lw > 1.0e-30)
            {
                double cs = std::max(-1.0, std::min(1.0, (u * w) / (lu * lw)));
                angleSum[idx] += std::acos(cs);
            }
        };
        addAngle(i0, v0, v1, v2);
        addAngle(i1, v1, v2, v0);
        addAngle(i2, v2, v0, v1);

        // Cotangent weights
        double cot0 = safeCot(v1 - v0, v2 - v0);
        double cot1 = safeCot(v2 - v1, v0 - v1);
        double cot2 = safeCot(v0 - v2, v1 - v2);

        cotLap[i0] += (v1 - v0) * (0.5 * cot2) + (v2 - v0) * (0.5 * cot1);
        cotLap[i1] += (v2 - v1) * (0.5 * cot0) + (v0 - v1) * (0.5 * cot2);
        cotLap[i2] += (v0 - v2) * (0.5 * cot1) + (v1 - v2) * (0.5 * cot0);

        for (int e = 0; e < 3; ++e)
        {
            size_t a = t[e];
            size_t b = t[(e + 1) % 3];
            auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
            edgeFaces[key].push_back(f);
        }
    }

    const size_t nE = edgeFaces.size();
    stats.EulerCharMesh = static_cast<double>(static_cast<long long>(nV)
                                            - static_cast<long long>(nE)
                                            + static_cast<long long>(nF));

    // Identify boundary vertices and accumulate Steiner edge-dihedral int H dS
    std::vector<bool> isBoundary(nV, false);
    double intH_dihedral = 0.0;
    for (const auto& kv : edgeFaces)
    {
        const size_t a = kv.first.first;
        const size_t b = kv.first.second;
        const auto& flist = kv.second;
        if (flist.size() == 1)
        {
            isBoundary[a] = true;
            isBoundary[b] = true;
        }
        else if (flist.size() == 2)
        {
            const size_t f1 = flist[0];
            const size_t f2 = flist[1];
            const double ell = (mesh.Vertices[b] - mesh.Vertices[a]).abs();
            const double dotN = std::max(-1.0, std::min(1.0, faceNormal[f1] * faceNormal[f2]));
            double beta = std::acos(dotN);
            // Convex if neighbor centroid bends opposite to outward normal
            dVector3 cdiff = faceCentroid[f2] - faceCentroid[f1];
            double sign = (cdiff * faceNormal[f1] <= 0.0) ? 1.0 : -1.0;
            intH_dihedral += 0.5 * ell * sign * beta;
        }
    }

    std::vector<double> vH, vK, vW;
    vH.reserve(nV); vK.reserve(nV); vW.reserve(nV);
    double intK_defect = 0.0;

    for (size_t i = 0; i < nV; ++i)
    {
        if (isBoundary[i] || vertArea[i] <= 1.0e-30) continue;
        double nmag = vertNormal[i].abs();
        if (nmag <= 1.0e-30) continue;
        dVector3 nHat = vertNormal[i] * (1.0 / nmag);

        // Positive H for convex surface (cotLap points inward)
        double Hi = -0.5 * (cotLap[i] * nHat) / vertArea[i];
        double defect = 2.0 * Pi - angleSum[i];
        double Ki = defect / vertArea[i];
        intK_defect += defect;

        vH.push_back(Hi);
        vK.push_back(Ki);
        vW.push_back(vertArea[i]);
    }

    stats.MeanCurvatureIntegral     = intH_dihedral;
    stats.GaussianCurvatureIntegral = intK_defect;
    if (!vW.empty())
    {
        stats.MeanCurvatureStats  = MicrostructureUtils::ComputeStats(vH, vW);
        stats.GaussCurvatureStats = MicrostructureUtils::ComputeStats(vK, vW);
    }
    return stats;
}

double InterfaceGeometryAnalyzer::ComputeMeshMeanWidth(const TriangleMesh& mesh)
{
    MeshCurvatureStats mc = ComputeMeshCurvatures(mesh);
    if (!mc.Available) return 0.0;
    // Exact Steiner / Hadwiger mean width L(D) = (1 / 2pi) * int H dS
    return mc.MeanCurvatureIntegral / (2.0 * Pi);
}

MacPhersonSrolovitzStats InterfaceGeometryAnalyzer::ComputeMacPhersonSrolovitz(
    const PhaseField& Phase,
    const TopologySummary* topology,
    const MorphologySummary* morphology,
    const TrackingSummary* tracking,
    const BoundaryConditions* BC,
    const MicrostructureConfig& cfg)
{
    MacPhersonSrolovitzStats ms;
    const auto& G = Phase.Grid;
    if (G.Active() != 3) return ms; // Strictly a 3D grain growth theorem

    const double cellVol = G.CellVolume();
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    // Accumulate triple-line length incident to each grain from TopologySummary
    std::map<size_t, double> grainTripleSum;
    std::map<size_t, size_t> grainTripleCount;
    if (topology != nullptr)
    {
        for (const auto& tj : topology->TripleJunctions)
        {
            for (int m = 0; m < 3; ++m)
            {
                grainTripleSum[tj.Grains[m]]   += tj.LineLength;
                grainTripleCount[tj.Grains[m]] += 1;
            }
        }
    }

    // Lookup latest observed dV/dt per grain from tracker trajectories if available
    std::map<size_t, double> grainDVdt;
    if (tracking != nullptr)
    {
        for (const auto& kv : tracking->Trajectories)
        {
            if (!kv.second.empty())
            {
                grainDVdt[kv.first] = kv.second.back().dV_dt;
            }
        }
    }

    // Lookup physical volume per grain from morphology if available
    std::map<size_t, double> grainVolMap;
    if (morphology != nullptr)
    {
        for (const auto& gr : morphology->Grains)
        {
            grainVolMap[gr.GrainID] = gr.Volume;
        }
    }

    Storage3D<double, 0> gField;
    gField.Allocate(G, 0);

    const size_t nFields = Phase.FieldsProperties.size();
    std::vector<double> predX, obsY;
    double sumL = 0.0;

    for (size_t idx = 0; idx < nFields; ++idx)
    {
        if (!Phase.FieldsProperties[idx].Exist ||
            Phase.FieldsProperties[idx].Volume < cfg.MinGrainVolumeCells)
            continue;

        double vol = 0.0;
        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, reduction(+:vol))
        {
            double v = Phase.Fields(i, j, k).get_value(idx);
            gField(i, j, k) = v;
            vol += v * cellVol;
        }
        OMP_PARALLEL_STORAGE_LOOP_END
        vol = MicrostructureUtils::MPIAllReduceSum(vol);
        if (vol <= 0.0) continue;

        const Storage3D<double, 0>* src = &gField;
        Storage3D<double, 0> smoothBuf;
        if (cfg.EnableSubVoxelRefinement)
        {
            smoothBuf = SubVoxelSmoothField(gField, G, perX, perY, perZ);
            src = &smoothBuf;
        }

        double totalArea = 0.0;
        double coreArea  = 0.0;
        double intHCore  = 0.0;

        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, gField, 0, reduction(+:totalArea, coreArea, intHCore))
        {
            double val = (*src)(i, j, k);
            if (val <= 1.0e-4 || val >= 1.0 - 1.0e-4) continue;
            double H = 0.0, K = 0.0, k1 = 0.0, k2 = 0.0, gm = 0.0;
            dVector3 un;
            if (!ComputeImplicitCurvatures(*src, i, j, k, G, BC, H, K, k1, k2, un, gm))
                continue;
            const double dS = gm * cellVol;
            totalArea += dS;
            if (val >= 0.10 && val <= 0.90)
            {
                coreArea += dS;
                intHCore += H * dS;
            }
        }
        OMP_PARALLEL_STORAGE_LOOP_END

        totalArea = MicrostructureUtils::MPIAllReduceSum(totalArea);
        coreArea  = MicrostructureUtils::MPIAllReduceSum(coreArea);
        intHCore  = MicrostructureUtils::MPIAllReduceSum(intHCore);

        const double scale = (coreArea > 1.0e-30) ? (totalArea / coreArea) : 1.0;
        const double intH  = intHCore * scale;
        const double meanWidth = intH / (2.0 * Pi); // L(D) = (1 / 2pi) int H dS

        MacPhersonSrolovitzGrainRecord rec;
        rec.GrainID        = idx;
        rec.PhaseIndex     = Phase.FieldsProperties[idx].Phase;
        rec.Volume         = (grainVolMap.count(idx) ? grainVolMap[idx] : vol);
        rec.MeanWidth      = meanWidth;
        rec.TripleLineSum  = grainTripleSum.count(idx) ? grainTripleSum[idx] : 0.0;
        rec.NumTripleEdges = grainTripleCount.count(idx) ? grainTripleCount[idx] : 0;
        // Exact MacPherson-Srolovitz topological-geometric factor:
        // dV/dt = -2*pi*M*gamma * (L(D) - (1/6) * sum_i e_i(D))
        rec.PredictedFactor = -2.0 * Pi * (rec.MeanWidth - rec.TripleLineSum / 6.0);
        if (grainDVdt.count(idx))
        {
            rec.ActualDVdt = grainDVdt[idx];
            if (std::fabs(rec.ActualDVdt) > 0.0)
            {
                predX.push_back(rec.PredictedFactor);
                obsY.push_back(rec.ActualDVdt);
            }
        }
        sumL += rec.MeanWidth;
        ms.Grains.push_back(rec);
    }

    if (!ms.Grains.empty())
    {
        ms.Available        = true;
        ms.MeanWidthAverage = sumL / static_cast<double>(ms.Grains.size());
    }
    if (predX.size() >= 3)
    {
        auto fit = MicrostructureUtils::LinearRegression(predX, obsY);
        if (fit.Valid)
        {
            ms.EffectiveReducedMobility = fit.Slope;
            ms.CorrelationR2            = fit.R2;
        }
    }
    return ms;
}

} // namespace openphase
