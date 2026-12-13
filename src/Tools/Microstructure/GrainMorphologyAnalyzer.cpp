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

#include "Tools/Microstructure/GrainMorphologyAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace openphase
{

namespace
{
inline double GetPhiSafe(const PhaseField& Phase,
                         int i, int j, int k,
                         size_t idx,
                         bool perX, bool perY, bool perZ)
{
    const auto& G = Phase.Grid;
    const int bc = Phase.Fields.Bcells();

    auto wrapOrClamp = [bc](int c, int N, bool per, int dN) -> int
    {
        if (dN == 0) return 0;
        if (c >= -bc && c < N + bc) return c;
        if (per)
        {
            c %= N;
            if (c < 0) c += N;
            return c;
        }
        return std::max(0, std::min(N - 1, c));
    };

    const int ii = wrapOrClamp(i, G.Nx, perX, G.dNx);
    const int jj = wrapOrClamp(j, G.Ny, perY, G.dNy);
    const int kk = wrapOrClamp(k, G.Nz, perZ, G.dNz);

    // If ghost cells exist but weren't populated on non-MPI periodic single-rank,
    // use explicit periodic index when out of [0, N) and bc == 0
    return Phase.Fields(ii, jj, kk).get_value(idx);
}

inline dVector3 ComputePhiGradient(const PhaseField& Phase,
                                   int i, int j, int k,
                                   size_t idx,
                                   bool perX, bool perY, bool perZ)
{
    const auto& G = Phase.Grid;
    const double inv2dx = 0.5 / G.dx;
    dVector3 grad = dVector3::ZeroVector();

    auto sample = [&](int ii, int jj, int kk) -> double
    {
        if (G.dNx && (ii < 0 || ii >= G.Nx))
        {
            if (Phase.Fields.Bcells() >= 1) return Phase.Fields(ii, jj, kk).get_value(idx);
            ii = perX ? ((ii % G.Nx + G.Nx) % G.Nx) : std::max(0, std::min(G.Nx - 1, ii));
        }
        if (G.dNy && (jj < 0 || jj >= G.Ny))
        {
            if (Phase.Fields.Bcells() >= 1) return Phase.Fields(ii, jj, kk).get_value(idx);
            jj = perY ? ((jj % G.Ny + G.Ny) % G.Ny) : std::max(0, std::min(G.Ny - 1, jj));
        }
        if (G.dNz && (kk < 0 || kk >= G.Nz))
        {
            if (Phase.Fields.Bcells() >= 1) return Phase.Fields(ii, jj, kk).get_value(idx);
            kk = perZ ? ((kk % G.Nz + G.Nz) % G.Nz) : std::max(0, std::min(G.Nz - 1, kk));
        }
        return Phase.Fields(ii, jj, kk).get_value(idx);
    };

    if (G.dNx) grad[0] = (sample(i + 1, j, k) - sample(i - 1, j, k)) * inv2dx;
    if (G.dNy) grad[1] = (sample(i, j + 1, k) - sample(i, j - 1, k)) * inv2dx;
    if (G.dNz) grad[2] = (sample(i, j, k + 1) - sample(i, j, k - 1)) * inv2dx;
    return grad;
}

struct UnionFind
{
    std::vector<int> parent;
    explicit UnionFind(size_t n = 1) : parent(n)
    {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int makeSet()
    {
        int id = static_cast<int>(parent.size());
        parent.push_back(id);
        return id;
    }
    int find(int x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int a, int b)
    {
        a = find(a);
        b = find(b);
        if (a != b)
        {
            if (a < b) parent[b] = a;
            else       parent[a] = b;
        }
    }
};
} // anonymous namespace

std::vector<double> GrainMorphologyAnalyzer::ComputeGrainSurfaceAreas(const PhaseField& Phase,
                                                                      const BoundaryConditions* BC)
{
    const auto& G = Phase.Grid;
    const size_t nFields = Phase.FieldsProperties.size();
    const double cellVol = G.CellVolume();
    const bool perX = MicrostructureUtils::IsPeriodicX(BC);
    const bool perY = MicrostructureUtils::IsPeriodicY(BC);
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC);

    int nThreads = 1;
#ifdef _OPENMP
    nThreads = omp_get_max_threads();
#endif
    std::vector<std::vector<double>> tAreas(nThreads, std::vector<double>(nFields, 0.0));

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const NodePF& node = Phase.Fields(i, j, k);
        if (node.size() > 1 || node.interface())
        {
            for (auto it = node.cbegin(); it != node.cend(); ++it)
            {
                if (it->index < nFields)
                {
                    dVector3 g = ComputePhiGradient(Phase, i, j, k, it->index, perX, perY, perZ);
                    tAreas[tid][it->index] += g.abs() * cellVol;
                }
            }
        }
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::vector<double> areas(nFields, 0.0);
    for (int t = 0; t < nThreads; ++t)
    {
        for (size_t idx = 0; idx < nFields; ++idx) areas[idx] += tAreas[t][idx];
    }

    MicrostructureUtils::MPIAllReduceSumVector(areas);
    return areas;
}

LinearInterceptStats GrainMorphologyAnalyzer::ComputeLinearIntercepts(const PhaseField& Phase,
                                                                      const BoundaryConditions* BC,
                                                                      int numBins)
{
    LinearInterceptStats res;
    const auto& G = Phase.Grid;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC);
    const bool perY = MicrostructureUtils::IsPeriodicY(BC);
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC);

    std::vector<double> allChords;

    // Helper: scan lines along an axis
    auto scanAxis = [&](int axis, bool periodic, double& mliOut, size_t& countOut)
    {
        size_t totalIntercepts = 0;
        double totalLength = 0.0;

        if (axis == 0 && G.dNx && G.Nx > 1)
        {
            for (int k = 0; k < G.Nz; ++k)
            for (int j = 0; j < G.Ny; ++j)
            {
                int prev = Phase.Fields(0, j, k).majority_index();
                int runLen = 1;
                int firstRun = -1;
                for (int i = 1; i < G.Nx; ++i)
                {
                    int cur = Phase.Fields(i, j, k).majority_index();
                    if (cur != prev)
                    {
                        totalIntercepts++;
                        if (firstRun < 0) firstRun = runLen;
                        else allChords.push_back(runLen * G.dx);
                        runLen = 1;
                        prev = cur;
                    }
                    else runLen++;
                }
                if (periodic && G.Nx > 1)
                {
                    int first = Phase.Fields(0, j, k).majority_index();
                    if (prev != first)
                    {
                        totalIntercepts++;
                        if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                        allChords.push_back(runLen * G.dx);
                    }
                    else if (firstRun >= 0)
                    {
                        allChords.push_back((firstRun + runLen) * G.dx);
                    }
                    else
                    {
                        allChords.push_back(G.Nx * G.dx);
                    }
                }
                else
                {
                    if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                    allChords.push_back(runLen * G.dx);
                }
                totalLength += G.Nx * G.dx;
            }
        }
        else if (axis == 1 && G.dNy && G.Ny > 1)
        {
            for (int k = 0; k < G.Nz; ++k)
            for (int i = 0; i < G.Nx; ++i)
            {
                int prev = Phase.Fields(i, 0, k).majority_index();
                int runLen = 1;
                int firstRun = -1;
                for (int j = 1; j < G.Ny; ++j)
                {
                    int cur = Phase.Fields(i, j, k).majority_index();
                    if (cur != prev)
                    {
                        totalIntercepts++;
                        if (firstRun < 0) firstRun = runLen;
                        else allChords.push_back(runLen * G.dx);
                        runLen = 1;
                        prev = cur;
                    }
                    else runLen++;
                }
                if (periodic && G.Ny > 1)
                {
                    int first = Phase.Fields(i, 0, k).majority_index();
                    if (prev != first)
                    {
                        totalIntercepts++;
                        if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                        allChords.push_back(runLen * G.dx);
                    }
                    else if (firstRun >= 0)
                    {
                        allChords.push_back((firstRun + runLen) * G.dx);
                    }
                    else
                    {
                        allChords.push_back(G.Ny * G.dx);
                    }
                }
                else
                {
                    if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                    allChords.push_back(runLen * G.dx);
                }
                totalLength += G.Ny * G.dx;
            }
        }
        else if (axis == 2 && G.dNz && G.Nz > 1)
        {
            for (int j = 0; j < G.Ny; ++j)
            for (int i = 0; i < G.Nx; ++i)
            {
                int prev = Phase.Fields(i, j, 0).majority_index();
                int runLen = 1;
                int firstRun = -1;
                for (int k = 1; k < G.Nz; ++k)
                {
                    int cur = Phase.Fields(i, j, k).majority_index();
                    if (cur != prev)
                    {
                        totalIntercepts++;
                        if (firstRun < 0) firstRun = runLen;
                        else allChords.push_back(runLen * G.dx);
                        runLen = 1;
                        prev = cur;
                    }
                    else runLen++;
                }
                if (periodic && G.Nz > 1)
                {
                    int first = Phase.Fields(i, j, 0).majority_index();
                    if (prev != first)
                    {
                        totalIntercepts++;
                        if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                        allChords.push_back(runLen * G.dx);
                    }
                    else if (firstRun >= 0)
                    {
                        allChords.push_back((firstRun + runLen) * G.dx);
                    }
                    else
                    {
                        allChords.push_back(G.Nz * G.dx);
                    }
                }
                else
                {
                    if (firstRun >= 0) allChords.push_back(firstRun * G.dx);
                    allChords.push_back(runLen * G.dx);
                }
                totalLength += G.Nz * G.dx;
            }
        }

        totalIntercepts = MicrostructureUtils::MPIAllReduceSum(totalIntercepts);
        totalLength     = MicrostructureUtils::MPIAllReduceSum(totalLength);

        countOut = totalIntercepts;
        if (totalIntercepts > 0) mliOut = totalLength / static_cast<double>(totalIntercepts);
        else if (totalLength > 0.0)
        {
            const int nLines = (axis == 0) ? (G.TotalNy * G.TotalNz)
                             : (axis == 1) ? (G.TotalNx * G.TotalNz)
                                           : (G.TotalNx * G.TotalNy);
            mliOut = (nLines > 0) ? (totalLength / static_cast<double>(nLines)) : 0.0;
        }
    };

    scanAxis(0, perX, res.MLI_X, res.TotalInterceptsX);
    scanAxis(1, perY, res.MLI_Y, res.TotalInterceptsY);
    scanAxis(2, perZ, res.MLI_Z, res.TotalInterceptsZ);

    std::vector<double> activeMLIs;
    if (G.dNx && G.Nx > 1 && res.MLI_X > 0.0) activeMLIs.push_back(res.MLI_X);
    if (G.dNy && G.Ny > 1 && res.MLI_Y > 0.0) activeMLIs.push_back(res.MLI_Y);
    if (G.dNz && G.Nz > 1 && res.MLI_Z > 0.0) activeMLIs.push_back(res.MLI_Z);

    if (!activeMLIs.empty())
    {
        double prod = 1.0;
        double mn = activeMLIs[0], mx = activeMLIs[0];
        for (double v : activeMLIs)
        {
            prod *= v;
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        res.MLI_Mean = std::pow(prod, 1.0 / static_cast<double>(activeMLIs.size()));
        res.AnisotropyRatio = (mn > 0.0) ? (mx / mn) : 1.0;

        // ASTM E112 grain size number G = -3.2877 - 6.643856 * log10(MLI_mm)
        const double mli_mm = res.MLI_Mean * 1.0e3;
        if (mli_mm > 0.0)
        {
            res.ASTMGrainSizeG = -3.2877 - 6.643856 * std::log10(mli_mm);
        }
    }

    if (!allChords.empty())
    {
        res.ChordHistogram = MicrostructureUtils::BuildHistogram1D(allChords, numBins);
    }
    return res;
}

ConnectedComponentResult GrainMorphologyAnalyzer::LabelBinaryMask(const Storage3D<int, 0>& mask,
                                                                  const GridParameters& grid,
                                                                  const BoundaryConditions* BC,
                                                                  int connectivity)
{
    ConnectedComponentResult result;
    const int Nx = grid.Nx, Ny = grid.Ny, Nz = grid.Nz;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && grid.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && grid.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && grid.dNz;

    result.Labels.Allocate(grid, 0);
    UnionFind uf(1); // 0 = background

    // Build backward-neighbor offsets for first pass
    std::vector<iVector3> backOffsets;
    for (int dz = -grid.dNz; dz <= 0; ++dz)
    for (int dy = -grid.dNy; dy <= grid.dNy; ++dy)
    for (int dx = -grid.dNx; dx <= grid.dNx; ++dx)
    {
        // Only strictly earlier voxels in lexicographical (k, j, i) order
        if (dz > 0) continue;
        if (dz == 0 && dy > 0) continue;
        if (dz == 0 && dy == 0 && dx >= 0) continue;

        int manhattan = std::abs(dx) + std::abs(dy) + std::abs(dz);
        if (connectivity == 6 || connectivity == 4)
        {
            if (manhattan != 1) continue;
        }
        else if (connectivity == 18)
        {
            if (manhattan > 2) continue;
        }
        backOffsets.push_back({dx, dy, dz});
    }

    // Pass 1: label assignment & union
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        if (!mask(i, j, k))
        {
            result.Labels(i, j, k) = 0;
            continue;
        }

        int minLabel = 0;
        for (const auto& off : backOffsets)
        {
            int ni = i + off[0];
            int nj = j + off[1];
            int nk = k + off[2];
            if (ni < 0 || ni >= Nx || nj < 0 || nj >= Ny || nk < 0 || nk >= Nz) continue;
            int nl = result.Labels(ni, nj, nk);
            if (nl > 0)
            {
                int r = uf.find(nl);
                if (minLabel == 0 || r < minLabel) minLabel = r;
            }
        }

        if (minLabel == 0)
        {
            minLabel = uf.makeSet();
        }
        else
        {
            for (const auto& off : backOffsets)
            {
                int ni = i + off[0];
                int nj = j + off[1];
                int nk = k + off[2];
                if (ni < 0 || ni >= Nx || nj < 0 || nj >= Ny || nk < 0 || nk >= Nz) continue;
                int nl = result.Labels(ni, nj, nk);
                if (nl > 0) uf.unite(minLabel, nl);
            }
        }
        result.Labels(i, j, k) = minLabel;
    }

    // Periodic wrap-around stitching (single-rank domain)
    if (perX && Nx > 1)
    {
        for (int k = 0; k < Nz; ++k)
        for (int j = 0; j < Ny; ++j)
        {
            int l0 = result.Labels(0, j, k);
            int l1 = result.Labels(Nx - 1, j, k);
            if (l0 > 0 && l1 > 0) uf.unite(l0, l1);
        }
    }
    if (perY && Ny > 1)
    {
        for (int k = 0; k < Nz; ++k)
        for (int i = 0; i < Nx; ++i)
        {
            int l0 = result.Labels(i, 0, k);
            int l1 = result.Labels(i, Ny - 1, k);
            if (l0 > 0 && l1 > 0) uf.unite(l0, l1);
        }
    }
    if (perZ && Nz > 1)
    {
        for (int j = 0; j < Ny; ++j)
        for (int i = 0; i < Nx; ++i)
        {
            int l0 = result.Labels(i, j, 0);
            int l1 = result.Labels(i, j, Nz - 1);
            if (l0 > 0 && l1 > 0) uf.unite(l0, l1);
        }
    }

    // Pass 2: compress to contiguous labels 1..M
    std::unordered_map<int, int> rootToCompact;
    int nextId = 0;
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        int l = result.Labels(i, j, k);
        if (l > 0)
        {
            int root = uf.find(l);
            auto it = rootToCompact.find(root);
            if (it == rootToCompact.end())
            {
                nextId++;
                rootToCompact[root] = nextId;
                result.Labels(i, j, k) = nextId;
            }
            else
            {
                result.Labels(i, j, k) = it->second;
            }
        }
    }

    const size_t nComp = static_cast<size_t>(nextId);
    result.NumComponents = nComp;
    if (nComp == 0) return result;

    result.Components.resize(nComp);
    std::vector<std::vector<uint8_t>> seenX(nComp, std::vector<uint8_t>(Nx, 0));
    std::vector<std::vector<uint8_t>> seenY(nComp, std::vector<uint8_t>(Ny, 0));
    std::vector<std::vector<uint8_t>> seenZ(nComp, std::vector<uint8_t>(Nz, 0));
    std::vector<double> sumCosX(nComp, 0.0), sumSinX(nComp, 0.0), sumX(nComp, 0.0);
    std::vector<double> sumCosY(nComp, 0.0), sumSinY(nComp, 0.0), sumY(nComp, 0.0);
    std::vector<double> sumCosZ(nComp, 0.0), sumSinZ(nComp, 0.0), sumZ(nComp, 0.0);

    size_t totalForeground = 0;
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        int id = result.Labels(i, j, k);
        if (id <= 0) continue;
        size_t c = static_cast<size_t>(id - 1);
        totalForeground++;
        result.Components[c].ComponentID = static_cast<size_t>(id);
        result.Components[c].VoxelCount++;
        seenX[c][i] = 1;
        seenY[c][j] = 1;
        seenZ[c][k] = 1;

        if ((!perX && grid.dNx && Nx > 1 && (i == 0 || i == Nx - 1)) ||
            (!perY && grid.dNy && Ny > 1 && (j == 0 || j == Ny - 1)) ||
            (!perZ && grid.dNz && Nz > 1 && (k == 0 || k == Nz - 1)))
        {
            result.Components[c].TouchesBoundary = true;
        }

        const double gx = (i + grid.OffsetX + 0.5) * grid.dx;
        const double gy = (j + grid.OffsetY + 0.5) * grid.dx;
        const double gz = (k + grid.OffsetZ + 0.5) * grid.dx;

        if (perX) { double ang = 2.0 * Pi * (i + grid.OffsetX + 0.5) / grid.TotalNx; sumCosX[c] += std::cos(ang); sumSinX[c] += std::sin(ang); }
        else      { sumX[c] += gx; }
        if (perY) { double ang = 2.0 * Pi * (j + grid.OffsetY + 0.5) / grid.TotalNy; sumCosY[c] += std::cos(ang); sumSinY[c] += std::sin(ang); }
        else      { sumY[c] += gy; }
        if (perZ) { double ang = 2.0 * Pi * (k + grid.OffsetZ + 0.5) / grid.TotalNz; sumCosZ[c] += std::cos(ang); sumSinZ[c] += std::sin(ang); }
        else      { sumZ[c] += gz; }
    }

    const double cellVol = grid.CellVolume();
    const int dim = grid.Active();
    size_t maxVoxels = 0;

    for (size_t c = 0; c < nComp; ++c)
    {
        auto& comp = result.Components[c];
        comp.Volume = comp.VoxelCount * cellVol;
        comp.EquivDiameter = 2.0 * MicrostructureUtils::VolumeToEquivRadius(comp.Volume, dim);
        maxVoxels = std::max(maxVoxels, comp.VoxelCount);

        // Spanning check: occupies every slice along that axis (only for active axes with N > 1)
        if (grid.dNx && Nx > 1)
        {
            bool allX = true;
            for (int i = 0; i < Nx; ++i) if (!seenX[c][i]) { allX = false; break; }
            comp.SpansX = allX;
            if (allX) result.PercolatesX = true;
        }
        if (grid.dNy && Ny > 1)
        {
            bool allY = true;
            for (int j = 0; j < Ny; ++j) if (!seenY[c][j]) { allY = false; break; }
            comp.SpansY = allY;
            if (allY) result.PercolatesY = true;
        }
        if (grid.dNz && Nz > 1)
        {
            bool allZ = true;
            for (int k = 0; k < Nz; ++k) if (!seenZ[c][k]) { allZ = false; break; }
            comp.SpansZ = allZ;
            if (allZ) result.PercolatesZ = true;
        }

        double cnt = static_cast<double>(comp.VoxelCount);
        if (perX)
        {
            double ang = std::atan2(sumSinX[c], sumCosX[c]);
            if (ang < 0.0) ang += 2.0 * Pi;
            comp.Centroid[0] = (ang / (2.0 * Pi)) * grid.TotalNx * grid.dx;
        }
        else comp.Centroid[0] = sumX[c] / cnt;

        if (perY)
        {
            double ang = std::atan2(sumSinY[c], sumCosY[c]);
            if (ang < 0.0) ang += 2.0 * Pi;
            comp.Centroid[1] = (ang / (2.0 * Pi)) * grid.TotalNy * grid.dx;
        }
        else comp.Centroid[1] = sumY[c] / cnt;

        if (perZ)
        {
            double ang = std::atan2(sumSinZ[c], sumCosZ[c]);
            if (ang < 0.0) ang += 2.0 * Pi;
            comp.Centroid[2] = (ang / (2.0 * Pi)) * grid.TotalNz * grid.dx;
        }
        else comp.Centroid[2] = sumZ[c] / cnt;
    }

    result.GiantComponentFrac = (totalForeground > 0)
                              ? (static_cast<double>(maxVoxels) / static_cast<double>(totalForeground))
                              : 0.0;
    return result;
}

ConnectedComponentResult GrainMorphologyAnalyzer::LabelConnectedComponents(const PhaseField& Phase,
                                                                           size_t targetPhase,
                                                                           const BoundaryConditions* BC,
                                                                           double threshold,
                                                                           int connectivity)
{
    Storage3D<int, 0> mask;
    mask.Allocate(Phase.Grid, 0);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        double pVal = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == targetPhase)
            {
                pVal += it->value;
            }
        }
        mask(i, j, k) = (pVal >= threshold) ? 1 : 0;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    auto res = LabelBinaryMask(mask, Phase.Grid, BC, connectivity);
    for (auto& comp : res.Components) comp.PhaseIndex = targetPhase;
    return res;
}

MorphologySummary GrainMorphologyAnalyzer::Analyze(const PhaseField& Phase,
                                                   const BoundaryConditions* BC,
                                                   const MicrostructureConfig& cfg)
{
    MorphologySummary summary;
    const auto& G = Phase.Grid;
    const int dim = G.Active();
    summary.ActiveDimensions = dim;

    const size_t nFields = Phase.FieldsProperties.size();
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    const double cellVol = G.CellVolume();
    const double totalDomainVol = G.TotalVolume();
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    const double Lx = G.TotalNx * G.dx;
    const double Ly = G.TotalNy * G.dx;
    const double Lz = G.TotalNz * G.dx;

    summary.GrainsPerPhase.assign(nPhases, 0);
    summary.PhaseVolumeFractions.assign(nPhases, 0.0);
    summary.PhaseSpecificSurfaceArea.assign(nPhases, 0.0);

    int nThreads = 1;
#ifdef _OPENMP
    nThreads = omp_get_max_threads();
#endif

    // Pass 1: volumes, majority counts, diffuse & DO surface areas, periodic centroids, boundary touches
    std::vector<std::vector<double>> tVolCells(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tMajCells(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tAreaGrad(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tAreaDO  (nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tCosX(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSinX(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tCosY(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSinY(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tCosZ(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSinZ(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSumX(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSumY(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tSumZ(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<size_t>> tTouch(nThreads, std::vector<size_t>(nFields, 0));

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const NodePF& node = Phase.Fields(i, j, k);
        const int maj = node.majority_index();
        if (maj >= 0 && static_cast<size_t>(maj) < nFields)
        {
            tMajCells[tid][static_cast<size_t>(maj)] += 1.0;
        }

        const double gx = (i + G.OffsetX + 0.5) * G.dx;
        const double gy = (j + G.OffsetY + 0.5) * G.dx;
        const double gz = (k + G.OffsetZ + 0.5) * G.dx;

        const double ax = perX ? (2.0 * Pi * (i + G.OffsetX + 0.5) / G.TotalNx) : 0.0;
        const double ay = perY ? (2.0 * Pi * (j + G.OffsetY + 0.5) / G.TotalNy) : 0.0;
        const double az = perZ ? (2.0 * Pi * (k + G.OffsetZ + 0.5) / G.TotalNz) : 0.0;
        const double cx = perX ? std::cos(ax) : 0.0, sx = perX ? std::sin(ax) : 0.0;
        const double cy = perY ? std::cos(ay) : 0.0, sy = perY ? std::sin(ay) : 0.0;
        const double cz = perZ ? std::cos(az) : 0.0, sz = perZ ? std::sin(az) : 0.0;

        const bool onNonPerBoundary =
            (!perX && G.dNx && (i + G.OffsetX == 0 || i + G.OffsetX == G.TotalNx - 1)) ||
            (!perY && G.dNy && (j + G.OffsetY == 0 || j + G.OffsetY == G.TotalNy - 1)) ||
            (!perZ && G.dNz && (k + G.OffsetZ == 0 || k + G.OffsetZ == G.TotalNz - 1));

        // Precompute gradients for interface nodes
        const bool isInterface = (node.size() > 1 || node.interface());
        std::vector<dVector3> grads;
        if (isInterface)
        {
            grads.resize(node.size());
            size_t m = 0;
            for (auto it = node.cbegin(); it != node.cend(); ++it, ++m)
            {
                grads[m] = ComputePhiGradient(Phase, i, j, k, it->index, perX, perY, perZ);
            }
        }

        size_t m = 0;
        for (auto it = node.cbegin(); it != node.cend(); ++it, ++m)
        {
            const size_t idx = it->index;
            if (idx >= nFields) continue;
            const double phi = it->value;
            tVolCells[tid][idx] += phi;

            if (onNonPerBoundary && phi >= 0.5) tTouch[tid][idx] = 1;

            if (perX) { tCosX[tid][idx] += phi * cx; tSinX[tid][idx] += phi * sx; }
            else      { tSumX[tid][idx] += phi * gx; }
            if (perY) { tCosY[tid][idx] += phi * cy; tSinY[tid][idx] += phi * sy; }
            else      { tSumY[tid][idx] += phi * gy; }
            if (perZ) { tCosZ[tid][idx] += phi * cz; tSinZ[tid][idx] += phi * sz; }
            else      { tSumZ[tid][idx] += phi * gz; }

            if (isInterface)
            {
                tAreaGrad[tid][idx] += grads[m].abs() * cellVol;
                // Pairwise double-obstacle integral: (4/pi) * sqrt(phi_a * phi_b) * |phi_b grad_a - phi_a grad_b| / (phi_a+phi_b)
                // For binary double-obstacle profile phi(x) = 0.5*(1 - sin(pi*x/eta)),
                // integral_{-eta/2}^{eta/2} (4/pi) * |grad phi| / ... Wait: exact identity:
                // integral_{-eta/2}^{eta/2} sqrt(phi(1-phi)) * (pi/eta) dx = pi/4 * (pi/eta) * (eta/pi) -> wait:
                // phi(1-phi) = 0.25*cos^2(pi*x/eta), sqrt(phi(1-phi)) = 0.5*cos(pi*x/eta),
                // integral_{-eta/2}^{eta/2} 0.5*cos(pi*x/eta) dx = eta / pi.
                // So (pi / eta) * sqrt(phi_a * phi_b) integrates to 1 across a flat 1D double-obstacle interface!
                // Even more general (independent of eta!): |grad phi_a| integrates to 1 across ANY monotone 0->1 profile,
                // and (4/pi)*sqrt(phi_a*phi_b)*|grad phi_a - grad phi_b| / (phi_a+phi_b)... actually:
                // |phi_b grad_a - phi_a grad_b| = |grad_a| for binary pair, so integral_{-eta/2}^{eta/2} (4/pi)*sqrt(phi(1-phi))*|grad phi| dx
                // = (4/pi) * integral_0^1 sqrt(u(1-u)) du = (4/pi) * (pi/8) = 1/2! Thus (8/pi)*sqrt(phi_a*phi_b)*|phi_b grad_a - phi_a grad_b| integrates to 1!
                size_t n = 0;
                for (auto jt = node.cbegin(); jt != node.cend(); ++jt, ++n)
                {
                    if (jt->index == idx) continue;
                    const double prod = phi * jt->value;
                    if (prod > 0.0)
                    {
                        dVector3 diffGrad = grads[m] * jt->value - grads[n] * phi;
                        const double sumPair = phi + jt->value;
                        const double weight = (sumPair > 1.0e-12) ? (8.0 / Pi) * std::sqrt(prod) * diffGrad.abs() / (sumPair * sumPair) : 0.0;
                        tAreaDO[tid][idx] += weight * cellVol;
                    }
                }
            }
        }
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::vector<double> volCells(nFields, 0.0), majCells(nFields, 0.0);
    std::vector<double> areaGrad(nFields, 0.0), areaDO(nFields, 0.0);
    std::vector<double> cosX(nFields, 0.0), sinX(nFields, 0.0), sumX(nFields, 0.0);
    std::vector<double> cosY(nFields, 0.0), sinY(nFields, 0.0), sumY(nFields, 0.0);
    std::vector<double> cosZ(nFields, 0.0), sinZ(nFields, 0.0), sumZ(nFields, 0.0);
    std::vector<size_t> touch(nFields, 0);

    for (int t = 0; t < nThreads; ++t)
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        volCells[idx] += tVolCells[t][idx];
        majCells[idx] += tMajCells[t][idx];
        areaGrad[idx] += tAreaGrad[t][idx];
        areaDO[idx]   += tAreaDO[t][idx];
        cosX[idx]     += tCosX[t][idx]; sinX[idx] += tSinX[t][idx]; sumX[idx] += tSumX[t][idx];
        cosY[idx]     += tCosY[t][idx]; sinY[idx] += tSinY[t][idx]; sumY[idx] += tSumY[t][idx];
        cosZ[idx]     += tCosZ[t][idx]; sinZ[idx] += tSinZ[t][idx]; sumZ[idx] += tSumZ[t][idx];
        touch[idx]    += tTouch[t][idx];
    }

    MicrostructureUtils::MPIAllReduceSumVector(volCells);
    MicrostructureUtils::MPIAllReduceSumVector(majCells);
    MicrostructureUtils::MPIAllReduceSumVector(areaGrad);
    MicrostructureUtils::MPIAllReduceSumVector(areaDO);
    MicrostructureUtils::MPIAllReduceSumVector(cosX); MicrostructureUtils::MPIAllReduceSumVector(sinX); MicrostructureUtils::MPIAllReduceSumVector(sumX);
    MicrostructureUtils::MPIAllReduceSumVector(cosY); MicrostructureUtils::MPIAllReduceSumVector(sinY); MicrostructureUtils::MPIAllReduceSumVector(sumY);
    MicrostructureUtils::MPIAllReduceSumVector(cosZ); MicrostructureUtils::MPIAllReduceSumVector(sinZ); MicrostructureUtils::MPIAllReduceSumVector(sumZ);
    MicrostructureUtils::MPIAllReduceSumVector(touch);

    // Compute periodic-safe centroids for all grains
    std::vector<dVector3> centroids(nFields, dVector3::ZeroVector());
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        if (volCells[idx] <= 0.0) continue;
        if (perX)
        {
            double ang = std::atan2(sinX[idx], cosX[idx]);
            if (ang < 0.0) ang += 2.0 * Pi;
            centroids[idx][0] = (ang / (2.0 * Pi)) * Lx;
        }
        else centroids[idx][0] = sumX[idx] / volCells[idx];

        if (perY)
        {
            double ang = std::atan2(sinY[idx], cosY[idx]);
            if (ang < 0.0) ang += 2.0 * Pi;
            centroids[idx][1] = (ang / (2.0 * Pi)) * Ly;
        }
        else centroids[idx][1] = sumY[idx] / volCells[idx];

        if (perZ)
        {
            double ang = std::atan2(sinZ[idx], cosZ[idx]);
            if (ang < 0.0) ang += 2.0 * Pi;
            centroids[idx][2] = (ang / (2.0 * Pi)) * Lz;
        }
        else centroids[idx][2] = sumZ[idx] / volCells[idx];
    }

    // Pass 2: periodic-safe gyration tensor (6 unique symmetric components) & unwrapped bounding box
    std::vector<std::vector<double>> tGxx(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tGyy(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tGzz(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tGxy(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tGxz(nThreads, std::vector<double>(nFields, 0.0));
    std::vector<std::vector<double>> tGyz(nThreads, std::vector<double>(nFields, 0.0));

    const double bigPos =  std::numeric_limits<double>::max();
    const double bigNeg = -std::numeric_limits<double>::max();
    std::vector<std::vector<double>> tMinX(nThreads, std::vector<double>(nFields, bigPos));
    std::vector<std::vector<double>> tMaxX(nThreads, std::vector<double>(nFields, bigNeg));
    std::vector<std::vector<double>> tMinY(nThreads, std::vector<double>(nFields, bigPos));
    std::vector<std::vector<double>> tMaxY(nThreads, std::vector<double>(nFields, bigNeg));
    std::vector<std::vector<double>> tMinZ(nThreads, std::vector<double>(nFields, bigPos));
    std::vector<std::vector<double>> tMaxZ(nThreads, std::vector<double>(nFields, bigNeg));

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const double gx = (i + G.OffsetX + 0.5) * G.dx;
        const double gy = (j + G.OffsetY + 0.5) * G.dx;
        const double gz = (k + G.OffsetZ + 0.5) * G.dx;

        const NodePF& node = Phase.Fields(i, j, k);
        for (auto it = node.cbegin(); it != node.cend(); ++it)
        {
            const size_t idx = it->index;
            if (idx >= nFields || volCells[idx] <= 0.0) continue;
            const double phi = it->value;

            const double dx = G.dNx ? MicrostructureUtils::PeriodicDelta(gx - centroids[idx][0], Lx, perX) : 0.0;
            const double dy = G.dNy ? MicrostructureUtils::PeriodicDelta(gy - centroids[idx][1], Ly, perY) : 0.0;
            const double dz = G.dNz ? MicrostructureUtils::PeriodicDelta(gz - centroids[idx][2], Lz, perZ) : 0.0;

            tGxx[tid][idx] += phi * dx * dx;
            tGyy[tid][idx] += phi * dy * dy;
            tGzz[tid][idx] += phi * dz * dz;
            tGxy[tid][idx] += phi * dx * dy;
            tGxz[tid][idx] += phi * dx * dz;
            tGyz[tid][idx] += phi * dy * dz;

            if (phi >= 0.5)
            {
                if (dx < tMinX[tid][idx]) tMinX[tid][idx] = dx;
                if (dx > tMaxX[tid][idx]) tMaxX[tid][idx] = dx;
                if (dy < tMinY[tid][idx]) tMinY[tid][idx] = dy;
                if (dy > tMaxY[tid][idx]) tMaxY[tid][idx] = dy;
                if (dz < tMinZ[tid][idx]) tMinZ[tid][idx] = dz;
                if (dz > tMaxZ[tid][idx]) tMaxZ[tid][idx] = dz;
            }
        }
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::vector<double> Gxx(nFields, 0.0), Gyy(nFields, 0.0), Gzz(nFields, 0.0);
    std::vector<double> Gxy(nFields, 0.0), Gxz(nFields, 0.0), Gyz(nFields, 0.0);
    std::vector<double> minX(nFields, bigPos), maxX(nFields, bigNeg);
    std::vector<double> minY(nFields, bigPos), maxY(nFields, bigNeg);
    std::vector<double> minZ(nFields, bigPos), maxZ(nFields, bigNeg);

    for (int t = 0; t < nThreads; ++t)
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        Gxx[idx] += tGxx[t][idx]; Gyy[idx] += tGyy[t][idx]; Gzz[idx] += tGzz[t][idx];
        Gxy[idx] += tGxy[t][idx]; Gxz[idx] += tGxz[t][idx]; Gyz[idx] += tGyz[t][idx];
        minX[idx] = std::min(minX[idx], tMinX[t][idx]); maxX[idx] = std::max(maxX[idx], tMaxX[t][idx]);
        minY[idx] = std::min(minY[idx], tMinY[t][idx]); maxY[idx] = std::max(maxY[idx], tMaxY[t][idx]);
        minZ[idx] = std::min(minZ[idx], tMinZ[t][idx]); maxZ[idx] = std::max(maxZ[idx], tMaxZ[t][idx]);
    }

    MicrostructureUtils::MPIAllReduceSumVector(Gxx);
    MicrostructureUtils::MPIAllReduceSumVector(Gyy);
    MicrostructureUtils::MPIAllReduceSumVector(Gzz);
    MicrostructureUtils::MPIAllReduceSumVector(Gxy);
    MicrostructureUtils::MPIAllReduceSumVector(Gxz);
    MicrostructureUtils::MPIAllReduceSumVector(Gyz);
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        minX[idx] = MicrostructureUtils::MPIAllReduceMin(minX[idx]);
        maxX[idx] = MicrostructureUtils::MPIAllReduceMax(maxX[idx]);
        minY[idx] = MicrostructureUtils::MPIAllReduceMin(minY[idx]);
        maxY[idx] = MicrostructureUtils::MPIAllReduceMax(maxY[idx]);
        minZ[idx] = MicrostructureUtils::MPIAllReduceMin(minZ[idx]);
        maxZ[idx] = MicrostructureUtils::MPIAllReduceMax(maxZ[idx]);
    }

    // Assemble GrainMorphologyRecords and population statistics
    std::vector<double> diameters, radii, volumes, aspectRatios, sphericities;
    std::vector<double> phaseAreas(nPhases, 0.0), phaseVols(nPhases, 0.0);
    double totalBoundaryArea = 0.0;
    dMatrix3x3 orientTensor = dMatrix3x3::ZeroTensor();
    double orientWeightSum = 0.0;
    double cos2X = 0.0, cos2Y = 0.0, cos2Z = 0.0;

    // Semi-axis scale factor: for a uniform ellipsoid in 3D, lambda_k = a_k^2 / 5 -> a_k = sqrt(5 * lambda_k)
    // In 2D ellipse: lambda_k = a_k^2 / 4 -> a_k = sqrt(4 * lambda_k)
    // In 1D segment: lambda_k = a_k^2 / 3 -> a_k = sqrt(3 * lambda_k)
    const double ellipsoidFactor = (dim == 3) ? 5.0 : ((dim == 2) ? 4.0 : 3.0);

    summary.Grains.reserve(nFields);
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        if (volCells[idx] < cfg.MinGrainVolumeCells) continue;

        GrainMorphologyRecord rec;
        rec.GrainID = idx;
        rec.PhaseIndex = Phase.FieldsProperties[idx].Phase;
        rec.VariantIndex = Phase.FieldsProperties[idx].Variant;
        rec.ParentID = Phase.FieldsProperties[idx].Parent;
        rec.Exists = true;
        rec.TouchesBoundary = (touch[idx] > 0);

        rec.VolumeCells = volCells[idx];
        rec.MajorityCells = majCells[idx];
        rec.Volume = volCells[idx] * cellVol;
        rec.SurfaceArea = areaGrad[idx];
        rec.SurfaceAreaDO = areaDO[idx];
        rec.EquivRadius = MicrostructureUtils::VolumeToEquivRadius(rec.Volume, dim);
        rec.EquivDiameter = 2.0 * rec.EquivRadius;
        rec.Centroid = centroids[idx];

        const double invV = 1.0 / volCells[idx];
        rec.GyrationTensor(0, 0) = Gxx[idx] * invV;
        rec.GyrationTensor(1, 1) = Gyy[idx] * invV;
        rec.GyrationTensor(2, 2) = Gzz[idx] * invV;
        rec.GyrationTensor(0, 1) = rec.GyrationTensor(1, 0) = Gxy[idx] * invV;
        rec.GyrationTensor(0, 2) = rec.GyrationTensor(2, 0) = Gxz[idx] * invV;
        rec.GyrationTensor(1, 2) = rec.GyrationTensor(2, 1) = Gyz[idx] * invV;

        dVector3 eigVals;
        dMatrix3x3 eigVecs;
        MicrostructureUtils::SymmetricEigen3x3(rec.GyrationTensor, eigVals, eigVecs);

        for (int a = 0; a < 3; ++a)
        {
            rec.SemiAxes[a] = std::sqrt(std::max(0.0, ellipsoidFactor * eigVals[a]));
        }
        rec.MajorAxis  = {eigVecs(0, 0), eigVecs(1, 0), eigVecs(2, 0)};
        rec.MediumAxis = {eigVecs(0, 1), eigVecs(1, 1), eigVecs(2, 1)};
        rec.MinorAxis  = {eigVecs(0, 2), eigVecs(1, 2), eigVecs(2, 2)};

        const double a = rec.SemiAxes[0];
        const double b = rec.SemiAxes[1];
        const double c = rec.SemiAxes[2];

        if (dim == 3)
        {
            rec.AspectRatioAB = (b > 1.0e-30) ? (a / b) : 1.0;
            rec.AspectRatioBC = (c > 1.0e-30) ? (b / c) : 1.0;
            rec.AspectRatioAC = (c > 1.0e-30) ? (a / c) : 1.0;
            rec.Elongation    = (a > 1.0e-30) ? (1.0 - b / a) : 0.0;
            rec.Flatness      = (b > 1.0e-30) ? (1.0 - c / b) : 0.0;

            const double ba = (a > 1.0e-30) ? (b / a) : 1.0;
            const double cb = (b > 1.0e-30) ? (c / b) : 1.0;
            const double thresh = 2.0 / 3.0;
            if (ba >= thresh && cb >= thresh)      rec.ShapeClass = ZinggShapeClass::Equiaxed;
            else if (ba < thresh && cb >= thresh)  rec.ShapeClass = ZinggShapeClass::Prolate;
            else if (ba >= thresh && cb < thresh)  rec.ShapeClass = ZinggShapeClass::Oblate;
            else                                   rec.ShapeClass = ZinggShapeClass::Bladed;
        }
        else if (dim == 2)
        {
            rec.AspectRatioAB = (b > 1.0e-30) ? (a / b) : 1.0;
            rec.AspectRatioBC = 1.0;
            rec.AspectRatioAC = rec.AspectRatioAB;
            rec.Elongation    = (a > 1.0e-30) ? (1.0 - b / a) : 0.0;
            rec.Flatness      = 0.0;
            rec.ShapeClass    = (rec.AspectRatioAB <= 1.5) ? ZinggShapeClass::Equiaxed : ZinggShapeClass::Prolate;
        }

        rec.Sphericity  = MicrostructureUtils::ComputeSphericity(rec.Volume, rec.SurfaceArea, dim);
        rec.Compactness = (dim == 3 && rec.SurfaceArea > 0.0)
                        ? std::min(1.0, 36.0 * Pi * rec.Volume * rec.Volume / (rec.SurfaceArea * rec.SurfaceArea * rec.SurfaceArea))
                        : rec.Sphericity;

        if (maxX[idx] >= minX[idx]) rec.BoundingBoxSize[0] = (maxX[idx] - minX[idx]) + G.dx;
        if (maxY[idx] >= minY[idx]) rec.BoundingBoxSize[1] = (maxY[idx] - minY[idx]) + G.dx;
        if (maxZ[idx] >= minZ[idx]) rec.BoundingBoxSize[2] = (maxZ[idx] - minZ[idx]) + G.dx;

        rec.FeretMax = 2.0 * a;
        rec.FeretMin = (dim == 3) ? (2.0 * c) : ((dim == 2) ? (2.0 * b) : (2.0 * a));

        summary.ZinggCounts[static_cast<size_t>(rec.ShapeClass)]++;

        if (rec.PhaseIndex < nPhases)
        {
            summary.GrainsPerPhase[rec.PhaseIndex]++;
            phaseVols[rec.PhaseIndex] += rec.Volume;
            phaseAreas[rec.PhaseIndex] += rec.SurfaceArea;
        }
        totalBoundaryArea += 0.5 * rec.SurfaceArea; // each internal boundary counted twice

        // Morphological orientation tensor weighted by volume * elongation
        const double w = rec.Volume;
        orientWeightSum += w;
        for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q)
        {
            orientTensor(p, q) += w * rec.MajorAxis[p] * rec.MajorAxis[q];
        }
        cos2X += w * rec.MajorAxis[0] * rec.MajorAxis[0];
        cos2Y += w * rec.MajorAxis[1] * rec.MajorAxis[1];
        cos2Z += w * rec.MajorAxis[2] * rec.MajorAxis[2];

        diameters.push_back(rec.EquivDiameter);
        radii.push_back(rec.EquivRadius);
        volumes.push_back(rec.Volume);
        aspectRatios.push_back(rec.AspectRatioAC);
        sphericities.push_back(rec.Sphericity);

        summary.Grains.push_back(rec);
    }

    summary.TotalActiveGrains = summary.Grains.size();
    if (totalDomainVol > 0.0)
    {
        for (size_t p = 0; p < nPhases; ++p)
        {
            summary.PhaseVolumeFractions[p] = phaseVols[p] / totalDomainVol;
            summary.PhaseSpecificSurfaceArea[p] = phaseAreas[p] / totalDomainVol;
        }
        summary.TotalSpecificSurfaceArea = totalBoundaryArea / totalDomainVol;
    }

    if (orientWeightSum > 0.0)
    {
        orientTensor *= (1.0 / orientWeightSum);
        summary.MorphologicalOrientationTensor = orientTensor;
        dVector3 mVals;
        dMatrix3x3 mVecs;
        MicrostructureUtils::SymmetricEigen3x3(orientTensor, mVals, mVecs);
        summary.PreferredElongationDir = {mVecs(0, 0), mVecs(1, 0), mVecs(2, 0)};

        summary.HermansOrientationFactorX = 0.5 * (3.0 * (cos2X / orientWeightSum) - 1.0);
        summary.HermansOrientationFactorY = 0.5 * (3.0 * (cos2Y / orientWeightSum) - 1.0);
        summary.HermansOrientationFactorZ = 0.5 * (3.0 * (cos2Z / orientWeightSum) - 1.0);
    }

    summary.DiameterStats    = MicrostructureUtils::ComputeStats(diameters, volumes);
    summary.VolumeStats      = MicrostructureUtils::ComputeStats(volumes);
    summary.AspectRatioStats = MicrostructureUtils::ComputeStats(aspectRatios, volumes);
    summary.SphericityStats  = MicrostructureUtils::ComputeStats(sphericities, volumes);
    summary.SizeFit          = MicrostructureUtils::FitGrainSizeDistributions(radii, volumes, dim);

    if (!diameters.empty())
    {
        summary.DiameterHistogram = MicrostructureUtils::BuildHistogram1D(diameters, cfg.HistogramBins);
        const double meanR = 0.5 * summary.DiameterStats.Mean;
        if (meanR > 0.0)
        {
            std::vector<double> normR(radii.size());
            for (size_t i = 0; i < radii.size(); ++i) normR[i] = radii[i] / meanR;
            summary.NormalizedRadiusHistogram = MicrostructureUtils::BuildHistogram1D(normR, cfg.HistogramBins, 0.0, 3.0, false);
        }
    }

    summary.Intercepts = ComputeLinearIntercepts(Phase, BC, cfg.HistogramBins);
    return summary;
}

} // namespace openphase
