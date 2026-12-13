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

#include "Tools/Microstructure/GrainTopologyAnalyzer.h"
#include "Tools/Microstructure/GrainMorphologyAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_map>

namespace openphase
{

namespace
{
struct PairKeyHash
{
    size_t operator()(const std::pair<size_t, size_t>& p) const noexcept
    {
        return (p.first * 2654435761ULL) ^ (p.second + 0x9e3779b97f4a7c15ULL + (p.first << 6) + (p.first >> 2));
    }
};

struct TripleKeyHash
{
    size_t operator()(const std::array<size_t, 3>& t) const noexcept
    {
        size_t h = t[0] * 2654435761ULL;
        h ^= t[1] * 2246822519ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= t[2] * 3266489917ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct BoundaryAccum
{
    size_t Voxels = 0;
    size_t FaceCount = 0;
    double Area = 0.0;
    dVector3 NormalSum = dVector3::ZeroVector();
    double CurvatureSum = 0.0;
};

struct TripleAccum
{
    size_t Voxels = 0;
    size_t DualCount = 0;
    dVector3 PosSum = dVector3::ZeroVector();
    dVector3 NAB = dVector3::ZeroVector();
    dVector3 NBC = dVector3::ZeroVector();
    dVector3 NAC = dVector3::ZeroVector();
};

inline dVector3 GradPhiSafe(const PhaseField& Phase, int i, int j, int k, size_t idx,
                            bool perX, bool perY, bool perZ)
{
    const auto& G = Phase.Grid;
    const double inv2dx = 0.5 / G.dx;
    dVector3 g = dVector3::ZeroVector();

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

    if (G.dNx) g[0] = (sample(i + 1, j, k) - sample(i - 1, j, k)) * inv2dx;
    if (G.dNy) g[1] = (sample(i, j + 1, k) - sample(i, j - 1, k)) * inv2dx;
    if (G.dNz) g[2] = (sample(i, j, k + 1) - sample(i, j, k - 1)) * inv2dx;
    return g;
}

inline double LapPhiSafe(const PhaseField& Phase, int i, int j, int k, size_t idx,
                         bool perX, bool perY, bool perZ)
{
    const auto& G = Phase.Grid;
    const double invdx2 = 1.0 / (G.dx * G.dx);
    const double c = Phase.Fields(i, j, k).get_value(idx);
    double lap = 0.0;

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

    if (G.dNx) lap += (sample(i + 1, j, k) + sample(i - 1, j, k) - 2.0 * c) * invdx2;
    if (G.dNy) lap += (sample(i, j + 1, k) + sample(i, j - 1, k) - 2.0 * c) * invdx2;
    if (G.dNz) lap += (sample(i, j, k + 1) + sample(i, j, k - 1) - 2.0 * c) * invdx2;
    return lap;
}
} // anonymous namespace

double GrainTopologyAnalyzer::ComputeGeometricTortuosity(const Storage3D<int, 0>& mask,
                                                         const GridParameters& grid,
                                                         int axis,
                                                         const BoundaryConditions* BC)
{
    const int Nx = grid.Nx, Ny = grid.Ny, Nz = grid.Nz;
    if ((axis == 0 && (!grid.dNx || Nx < 2)) ||
        (axis == 1 && (!grid.dNy || Ny < 2)) ||
        (axis == 2 && (!grid.dNz || Nz < 2)))
    {
        return -1.0;
    }

    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && grid.dNx && (axis != 0);
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && grid.dNy && (axis != 1);
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && grid.dNz && (axis != 2);

    const size_t total = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
    const double INF = std::numeric_limits<double>::max();
    std::vector<double> dist(total, INF);

    auto linearIdx = [Nx, Ny](int i, int j, int k) -> size_t
    {
        return (static_cast<size_t>(k) * static_cast<size_t>(Ny) + static_cast<size_t>(j)) * static_cast<size_t>(Nx) + static_cast<size_t>(i);
    };

    using PQElem = std::pair<double, size_t>;
    std::priority_queue<PQElem, std::vector<PQElem>, std::greater<PQElem>> pq;

    // Seed all foreground voxels on the inlet face
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        bool isStart = (axis == 0 && i == 0) || (axis == 1 && j == 0) || (axis == 2 && k == 0);
        if (isStart && mask(i, j, k))
        {
            size_t id = linearIdx(i, j, k);
            dist[id] = 0.0;
            pq.push({0.0, id});
        }
    }
    if (pq.empty()) return -1.0;

    // Precompute neighbor offsets & Euclidean step lengths
    struct Step { int dx, dy, dz; double w; };
    std::vector<Step> steps;
    for (int dz = -grid.dNz; dz <= grid.dNz; ++dz)
    for (int dy = -grid.dNy; dy <= grid.dNy; ++dy)
    for (int dx = -grid.dNx; dx <= grid.dNx; ++dx)
    {
        if (dx == 0 && dy == 0 && dz == 0) continue;
        steps.push_back({dx, dy, dz, std::sqrt(static_cast<double>(dx*dx + dy*dy + dz*dz))});
    }

    while (!pq.empty())
    {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;

        int i = static_cast<int>(u % static_cast<size_t>(Nx));
        size_t rem = u / static_cast<size_t>(Nx);
        int j = static_cast<int>(rem % static_cast<size_t>(Ny));
        int k = static_cast<int>(rem / static_cast<size_t>(Ny));

        for (const auto& s : steps)
        {
            int ni = i + s.dx;
            int nj = j + s.dy;
            int nk = k + s.dz;

            if (perX) ni = (ni + Nx) % Nx;
            if (perY) nj = (nj + Ny) % Ny;
            if (perZ) nk = (nk + Nz) % Nz;

            if (ni < 0 || ni >= Nx || nj < 0 || nj >= Ny || nk < 0 || nk >= Nz) continue;
            if (!mask(ni, nj, nk)) continue;

            size_t v = linearIdx(ni, nj, nk);
            double nd = d + s.w;
            if (nd < dist[v])
            {
                dist[v] = nd;
                pq.push({nd, v});
            }
        }
    }

    double sumOutletDist = 0.0;
    size_t reachedCount = 0;
    const double straightLen = static_cast<double>((axis == 0 ? Nx : (axis == 1 ? Ny : Nz)) - 1);

    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        bool isEnd = (axis == 0 && i == Nx - 1) || (axis == 1 && j == Ny - 1) || (axis == 2 && k == Nz - 1);
        if (isEnd && mask(i, j, k))
        {
            double d = dist[linearIdx(i, j, k)];
            if (d < 0.5 * INF)
            {
                sumOutletDist += d;
                reachedCount++;
            }
        }
    }

    if (reachedCount == 0 || straightLen <= 0.0) return -1.0;
    return (sumOutletDist / static_cast<double>(reachedCount)) / straightLen;
}

TopologySummary GrainTopologyAnalyzer::Analyze(const PhaseField& Phase,
                                               const BoundaryConditions* BC,
                                               const MorphologySummary* morphology,
                                               const MicrostructureConfig& cfg)
{
    TopologySummary summary;
    const auto& G = Phase.Grid;
    const int dim = G.Active();
    const double cellVol = G.CellVolume();
    const double faceArea = (dim == 3) ? (G.dx * G.dx) : ((dim == 2) ? G.dx : 1.0);
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;
    const size_t nFields = Phase.FieldsProperties.size();

    // Cache majority grain ID field for fast face adjacency & dual junction detection
    Storage3D<int, 0> majID;
    majID.Allocate(G, 0);
    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        majID(i, j, k) = Phase.Fields(i, j, k).majority_index();
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::unordered_map<std::pair<size_t, size_t>, BoundaryAccum, PairKeyHash> bMap;
    std::unordered_map<std::array<size_t, 3>, TripleAccum, TripleKeyHash> tMap;
    std::map<std::vector<size_t>, std::pair<size_t, dVector3>> qMap;

    // Pass 1: diffuse interface pairs, triple & quadruple junctions (OpenMP thread-local)
    #pragma omp parallel
    {
        std::unordered_map<std::pair<size_t, size_t>, BoundaryAccum, PairKeyHash> locB;
        std::unordered_map<std::array<size_t, 3>, TripleAccum, TripleKeyHash> locT;
        std::map<std::vector<size_t>, std::pair<size_t, dVector3>> locQ;

        #pragma omp for collapse(3) schedule(dynamic, 4)
        for (int i = 0; i < G.Nx; ++i)
        for (int j = 0; j < G.Ny; ++j)
        for (int k = 0; k < G.Nz; ++k)
        {
            const NodePF& node = Phase.Fields(i, j, k);
            const size_t sz = node.size();
            if (sz < 2) continue;

            const double gx = (i + G.OffsetX + 0.5) * G.dx;
            const double gy = (j + G.OffsetY + 0.5) * G.dx;
            const double gz = (k + G.OffsetZ + 0.5) * G.dx;

            struct Entry { size_t idx; double val; dVector3 grad; double lap; };
            std::vector<Entry> entries;
            entries.reserve(sz);
            for (auto it = node.cbegin(); it != node.cend(); ++it)
            {
                if (it->index < nFields && it->value > 1.0e-4)
                {
                    dVector3 gr = GradPhiSafe(Phase, i, j, k, it->index, perX, perY, perZ);
                    double   lp = LapPhiSafe (Phase, i, j, k, it->index, perX, perY, perZ);
                    entries.push_back({it->index, it->value, gr, lp});
                }
            }
            std::sort(entries.begin(), entries.end(),
                      [](const Entry& a, const Entry& b){ return a.idx < b.idx; });

            const size_t m = entries.size();
            if (m < 2) continue;

            for (size_t a = 0; a < m; ++a)
            for (size_t b = a + 1; b < m; ++b)
            {
                const auto& ea = entries[a];
                const auto& eb = entries[b];
                const double sumAB = ea.val + eb.val;
                if (sumAB <= 1.0e-12) continue;

                dVector3 v = eb.grad * ea.val - ea.grad * eb.val;
                const double vNorm = v.abs();
                const double dA = (vNorm / sumAB) * cellVol;

                auto& acc = locB[{ea.idx, eb.idx}];
                acc.Voxels++;
                acc.Area += dA;
                if (vNorm > 1.0e-15)
                {
                    dVector3 nHat = v / vNorm;
                    acc.NormalSum += nHat * dA;

                    const double denom = ea.grad.abs() + eb.grad.abs();
                    if (denom > 1.0e-12)
                    {
                        const double Hloc = 0.5 * (eb.lap - ea.lap) / denom;
                        acc.CurvatureSum += Hloc * dA;
                    }
                }
            }

            if (m >= 3)
            {
                for (size_t a = 0; a < m; ++a)
                for (size_t b = a + 1; b < m; ++b)
                for (size_t c = b + 1; c < m; ++c)
                {
                    if (entries[a].val > 0.05 && entries[b].val > 0.05 && entries[c].val > 0.05)
                    {
                        std::array<size_t, 3> key = {entries[a].idx, entries[b].idx, entries[c].idx};
                        auto& tacc = locT[key];
                        tacc.Voxels++;
                        tacc.PosSum += dVector3{gx, gy, gz};

                        dVector3 vAB = entries[b].grad * entries[a].val - entries[a].grad * entries[b].val;
                        dVector3 vBC = entries[c].grad * entries[b].val - entries[b].grad * entries[c].val;
                        dVector3 vAC = entries[c].grad * entries[a].val - entries[a].grad * entries[c].val;
                        if (vAB.abs() > 1.0e-15) tacc.NAB += vAB.normalized();
                        if (vBC.abs() > 1.0e-15) tacc.NBC += vBC.normalized();
                        if (vAC.abs() > 1.0e-15) tacc.NAC += vAC.normalized();
                    }
                }
            }

            if (m >= 4)
            {
                std::vector<size_t> qKey;
                for (const auto& e : entries)
                {
                    if (e.val > 0.05) qKey.push_back(e.idx);
                }
                if (qKey.size() >= 4)
                {
                    auto& qacc = locQ[qKey];
                    qacc.first++;
                    qacc.second += dVector3{gx, gy, gz};
                }
            }
        }

        #pragma omp critical
        {
            for (const auto& [k, v] : locB)
            {
                auto& dst = bMap[k];
                dst.Voxels       += v.Voxels;
                dst.FaceCount    += v.FaceCount;
                dst.Area         += v.Area;
                dst.NormalSum    += v.NormalSum;
                dst.CurvatureSum += v.CurvatureSum;
            }
            for (const auto& [k, v] : locT)
            {
                auto& dst = tMap[k];
                dst.Voxels    += v.Voxels;
                dst.DualCount += v.DualCount;
                dst.PosSum    += v.PosSum;
                dst.NAB       += v.NAB;
                dst.NBC       += v.NBC;
                dst.NAC       += v.NAC;
            }
            for (const auto& [k, v] : locQ)
            {
                auto& dst = qMap[k];
                dst.first  += v.first;
                dst.second += v.second;
            }
        }
    }

    // Pass 2: Majority-voxel face adjacency & dual 2x2 plaquette triple junction line length
    const bool mpiSplitX = (MicrostructureUtils::MPISize() > 1 && G.dNx && G.Nx < G.TotalNx);
    std::vector<int> rightHaloMaj;
    bool hasRightHalo = false;
    if (mpiSplitX)
    {
        const size_t faceSz = static_cast<size_t>(G.Ny) * static_cast<size_t>(G.Nz);
        std::vector<char> leftFace(faceSz * sizeof(int));
        for (int k = 0; k < G.Nz; ++k)
        for (int j = 0; j < G.Ny; ++j)
        {
            int v = majID(0, j, k);
            std::memcpy(leftFace.data() + (static_cast<size_t>(k) * G.Ny + j) * sizeof(int), &v, sizeof(int));
        }
        auto allLeft = MicrostructureUtils::MPIAllGatherBuffers(leftFace);
        int myRank = MicrostructureUtils::MPIRank();
        int nRanks = MicrostructureUtils::MPISize();
        if (myRank + 1 < nRanks || perX)
        {
            int srcRank = (myRank + 1 < nRanks) ? (myRank + 1) : 0;
            const auto& src = allLeft[static_cast<size_t>(srcRank)];
            if (src.size() == faceSz * sizeof(int))
            {
                rightHaloMaj.resize(faceSz);
                std::memcpy(rightHaloMaj.data(), src.data(), src.size());
                hasRightHalo = true;
            }
        }
    }

    auto getMaj = [&](int i, int j, int k) -> int
    {
        if (G.dNy) { if (perY) j = (j + G.Ny) % G.Ny; else if (j < 0 || j >= G.Ny) return -1; } else j = 0;
        if (G.dNz) { if (perZ) k = (k + G.Nz) % G.Nz; else if (k < 0 || k >= G.Nz) return -1; } else k = 0;
        if (G.dNx)
        {
            if (mpiSplitX)
            {
                if (i == G.Nx) return hasRightHalo ? rightHaloMaj[static_cast<size_t>(k) * G.Ny + j] : -1;
                if (i < 0 || i >= G.Nx) return -1;
            }
            else
            {
                if (perX) i = (i + G.Nx) % G.Nx;
                else if (i < 0 || i >= G.Nx) return -1;
            }
        }
        else i = 0;
        return majID(i, j, k);
    };

    const bool lastRankX = (!mpiSplitX) || (G.OffsetX + G.Nx >= G.TotalNx);
    const int iMax = (perX || !lastRankX) ? G.Nx : (G.dNx ? G.Nx - 1 : 1);
    const int jMax = perY ? G.Ny : (G.dNy ? G.Ny - 1 : 1);
    const int kMax = perZ ? G.Nz : (G.dNz ? G.Nz - 1 : 1);

    // Face adjacencies ensure even sharp (0-width) boundaries appear in RAG
    for (int k = 0; k < G.Nz; ++k)
    for (int j = 0; j < G.Ny; ++j)
    for (int i = 0; i < G.Nx; ++i)
    {
        int id0 = majID(i, j, k);
        if (id0 < 0 || static_cast<size_t>(id0) >= nFields) continue;

        auto checkFace = [&](int ni, int nj, int nk)
        {
            int id1 = getMaj(ni, nj, nk);
            if (id1 >= 0 && id1 != id0 && static_cast<size_t>(id1) < nFields)
            {
                size_t a = std::min(static_cast<size_t>(id0), static_cast<size_t>(id1));
                size_t b = std::max(static_cast<size_t>(id0), static_cast<size_t>(id1));
                bMap[{a, b}].FaceCount++;
            }
        };

        if (G.dNx && (perX || !lastRankX || i + 1 < G.Nx)) checkFace(i + 1, j, k);
        if (G.dNy && (perY || j + 1 < G.Ny)) checkFace(i, j + 1, k);
        if (G.dNz && (perZ || k + 1 < G.Nz)) checkFace(i, j, k + 1);
    }

    // Dual 2x2 plaquette scan for unbiased triple line length (3D) or triple point count (2D)
    auto recordPlaquette = [&](int a, int b, int c, int d, double px, double py, double pz)
    {
        int vals[4] = {a, b, c, d};
        std::array<size_t, 4> uniq;
        size_t nu = 0;
        for (int v : vals)
        {
            if (v < 0 || static_cast<size_t>(v) >= nFields) return;
            size_t sv = static_cast<size_t>(v);
            bool found = false;
            for (size_t q = 0; q < nu; ++q) if (uniq[q] == sv) { found = true; break; }
            if (!found) uniq[nu++] = sv;
        }
        if (nu == 3)
        {
            std::sort(uniq.begin(), uniq.begin() + 3);
            std::array<size_t, 3> key = {uniq[0], uniq[1], uniq[2]};
            auto& tacc = tMap[key];
            tacc.DualCount++;
            if (tacc.Voxels == 0) tacc.PosSum += dVector3{px, py, pz};
        }
        else if (nu == 4)
        {
            std::sort(uniq.begin(), uniq.end());
            std::vector<size_t> qKey = {uniq[0], uniq[1], uniq[2], uniq[3]};
            if (qMap.find(qKey) == qMap.end())
            {
                qMap[qKey] = {1, dVector3{px, py, pz}};
            }
        }
    };

    if (G.dNx && G.dNy)
    {
        for (int k = 0; k < G.Nz; ++k)
        for (int j = 0; j < jMax; ++j)
        for (int i = 0; i < iMax; ++i)
        {
            recordPlaquette(getMaj(i, j, k), getMaj(i + 1, j, k),
                            getMaj(i, j + 1, k), getMaj(i + 1, j + 1, k),
                            (i + 1.0 + G.OffsetX) * G.dx, (j + 1.0 + G.OffsetY) * G.dx, (k + 0.5 + G.OffsetZ) * G.dx);
        }
    }
    if (G.dNx && G.dNz)
    {
        for (int k = 0; k < kMax; ++k)
        for (int j = 0; j < G.Ny; ++j)
        for (int i = 0; i < iMax; ++i)
        {
            recordPlaquette(getMaj(i, j, k), getMaj(i + 1, j, k),
                            getMaj(i, j, k + 1), getMaj(i + 1, j, k + 1),
                            (i + 1.0 + G.OffsetX) * G.dx, (j + 0.5 + G.OffsetY) * G.dx, (k + 1.0 + G.OffsetZ) * G.dx);
        }
    }
    if (G.dNy && G.dNz)
    {
        for (int k = 0; k < kMax; ++k)
        for (int j = 0; j < jMax; ++j)
        for (int i = 0; i < G.Nx; ++i)
        {
            recordPlaquette(getMaj(i, j, k), getMaj(i, j + 1, k),
                            getMaj(i, j, k + 1), getMaj(i, j + 1, k + 1),
                            (i + 0.5 + G.OffsetX) * G.dx, (j + 1.0 + G.OffsetY) * G.dx, (k + 1.0 + G.OffsetZ) * G.dx);
        }
    }

    // Distributed MPI reduction of bMap, tMap, and qMap across all ranks
    if (MicrostructureUtils::MPISize() > 1)
    {
        std::vector<char> buf;
        auto pushPod = [&](const auto& v)
        {
            const char* p = reinterpret_cast<const char*>(&v);
            buf.insert(buf.end(), p, p + sizeof(v));
        };

        uint64_t nB = bMap.size();
        pushPod(nB);
        for (const auto& [k, a] : bMap)
        {
            uint64_t gA = k.first, gB = k.second, vox = a.Voxels, fc = a.FaceCount;
            pushPod(gA); pushPod(gB); pushPod(vox); pushPod(fc);
            pushPod(a.Area);
            double nx = a.NormalSum[0], ny = a.NormalSum[1], nz = a.NormalSum[2];
            pushPod(nx); pushPod(ny); pushPod(nz);
            pushPod(a.CurvatureSum);
        }

        uint64_t nT = tMap.size();
        pushPod(nT);
        for (const auto& [k, a] : tMap)
        {
            uint64_t g0 = k[0], g1 = k[1], g2 = k[2], vox = a.Voxels, dc = a.DualCount;
            pushPod(g0); pushPod(g1); pushPod(g2); pushPod(vox); pushPod(dc);
            double v12[12] = {a.PosSum[0], a.PosSum[1], a.PosSum[2],
                              a.NAB[0], a.NAB[1], a.NAB[2],
                              a.NBC[0], a.NBC[1], a.NBC[2],
                              a.NAC[0], a.NAC[1], a.NAC[2]};
            for (double d : v12) pushPod(d);
        }

        uint64_t nQ = qMap.size();
        pushPod(nQ);
        for (const auto& [k, a] : qMap)
        {
            uint64_t sz = k.size();
            pushPod(sz);
            for (size_t g : k) { uint64_t gg = g; pushPod(gg); }
            uint64_t cnt = a.first;
            pushPod(cnt);
            double px = a.second[0], py = a.second[1], pz = a.second[2];
            pushPod(px); pushPod(py); pushPod(pz);
        }

        auto allBufs = MicrostructureUtils::MPIAllGatherBuffers(buf);
        bMap.clear(); tMap.clear(); qMap.clear();
        for (const auto& rbuf : allBufs)
        {
            size_t off = 0;
            auto readPod = [&](auto& v) -> bool
            {
                if (off + sizeof(v) > rbuf.size()) return false;
                std::memcpy(&v, rbuf.data() + off, sizeof(v));
                off += sizeof(v);
                return true;
            };
            uint64_t rNB = 0;
            if (!readPod(rNB)) continue;
            for (uint64_t m = 0; m < rNB; ++m)
            {
                uint64_t gA = 0, gB = 0, vox = 0, fc = 0;
                double area = 0.0, nx = 0.0, ny = 0.0, nz = 0.0, curv = 0.0;
                readPod(gA); readPod(gB); readPod(vox); readPod(fc);
                readPod(area); readPod(nx); readPod(ny); readPod(nz); readPod(curv);
                auto& dst = bMap[{static_cast<size_t>(gA), static_cast<size_t>(gB)}];
                dst.Voxels       += static_cast<size_t>(vox);
                dst.FaceCount    += static_cast<size_t>(fc);
                dst.Area         += area;
                dst.NormalSum    += dVector3{nx, ny, nz};
                dst.CurvatureSum += curv;
            }
            uint64_t rNT = 0;
            if (!readPod(rNT)) continue;
            for (uint64_t m = 0; m < rNT; ++m)
            {
                uint64_t g0 = 0, g1 = 0, g2 = 0, vox = 0, dc = 0;
                double v12[12] = {0.0};
                readPod(g0); readPod(g1); readPod(g2); readPod(vox); readPod(dc);
                for (double& d : v12) readPod(d);
                auto& dst = tMap[{static_cast<size_t>(g0), static_cast<size_t>(g1), static_cast<size_t>(g2)}];
                dst.Voxels    += static_cast<size_t>(vox);
                dst.DualCount += static_cast<size_t>(dc);
                dst.PosSum    += dVector3{v12[0], v12[1], v12[2]};
                dst.NAB       += dVector3{v12[3], v12[4], v12[5]};
                dst.NBC       += dVector3{v12[6], v12[7], v12[8]};
                dst.NAC       += dVector3{v12[9], v12[10], v12[11]};
            }
            uint64_t rNQ = 0;
            if (!readPod(rNQ)) continue;
            for (uint64_t m = 0; m < rNQ; ++m)
            {
                uint64_t sz = 0; readPod(sz);
                std::vector<size_t> qk(static_cast<size_t>(sz));
                for (size_t q = 0; q < qk.size(); ++q) { uint64_t gg = 0; readPod(gg); qk[q] = static_cast<size_t>(gg); }
                uint64_t cnt = 0; double px = 0.0, py = 0.0, pz = 0.0;
                readPod(cnt); readPod(px); readPod(py); readPod(pz);
                auto& dst = qMap[qk];
                dst.first  += static_cast<size_t>(cnt);
                dst.second += dVector3{px, py, pz};
            }
        }
    }

    // Build BoundarySegments & Adjacency List
    std::unordered_map<std::pair<size_t, size_t>, size_t, PairKeyHash> boundaryIdxMap;
    summary.Boundaries.reserve(bMap.size());
    for (const auto& [key, acc] : bMap)
    {
        BoundarySegment seg;
        seg.GrainA = key.first;
        seg.GrainB = key.second;
        seg.PhaseA = Phase.FieldsProperties[seg.GrainA].Phase;
        seg.PhaseB = Phase.FieldsProperties[seg.GrainB].Phase;
        seg.InterfaceVoxels = std::max(acc.Voxels, acc.FaceCount);
        seg.Area = (acc.Area > 0.0) ? acc.Area : (acc.FaceCount * faceArea);

        if (acc.NormalSum.abs() > 1.0e-15)
        {
            seg.MeanNormal = acc.NormalSum.normalized();
            seg.NormalCoherence = (seg.Area > 0.0) ? std::min(1.0, acc.NormalSum.abs() / seg.Area) : 1.0;
        }
        if (acc.Area > 0.0)
        {
            seg.MeanCurvature = acc.CurvatureSum / acc.Area;
        }
        seg.Type = (seg.PhaseA != seg.PhaseB) ? BoundaryType::Interphase : BoundaryType::Unknown;

        boundaryIdxMap[key] = summary.Boundaries.size();
        summary.Boundaries.push_back(seg);
        summary.AdjacencyList[seg.GrainA].push_back(seg.GrainB);
        summary.AdjacencyList[seg.GrainB].push_back(seg.GrainA);
    }

    // Sort adjacency lists & compute coordination numbers
    for (auto& [gid, nbrs] : summary.AdjacencyList)
    {
        std::sort(nbrs.begin(), nbrs.end());
        summary.CoordinationNumbers[gid] = nbrs.size();
    }
    // Include isolated active grains with coordination 0
    if (morphology)
    {
        for (const auto& gr : morphology->Grains)
        {
            if (summary.CoordinationNumbers.find(gr.GrainID) == summary.CoordinationNumbers.end())
            {
                summary.CoordinationNumbers[gr.GrainID] = 0;
            }
        }
    }

    // Build TripleJunctionRecords & Dihedral angles
    std::vector<double> allDihedrals;
    double totalTJMeasure = 0.0;
    const double crofton3D = 2.0 / 3.0; // unbiased Manhattan -> Euclidean factor in 3D

    summary.TripleJunctions.reserve(tMap.size());
    for (const auto& [key, acc] : tMap)
    {
        TripleJunctionRecord tj;
        tj.Grains = key;
        tj.Phases = {Phase.FieldsProperties[key[0]].Phase,
                     Phase.FieldsProperties[key[1]].Phase,
                     Phase.FieldsProperties[key[2]].Phase};
        tj.VoxelCount = std::max(acc.Voxels, acc.DualCount);
        const double posDenom = (acc.Voxels > 0) ? static_cast<double>(acc.Voxels)
                                                 : static_cast<double>(std::max<size_t>(acc.DualCount, 1));
        tj.Centroid = acc.PosSum / posDenom;

        if (dim == 3)
        {
            tj.LineLength = (acc.DualCount > 0)
                          ? (crofton3D * static_cast<double>(acc.DualCount) * G.dx)
                          : (static_cast<double>(acc.Voxels) * G.dx / std::max(1.0, G.iWidth * G.iWidth));
            totalTJMeasure += tj.LineLength;
        }
        else if (dim == 2)
        {
            tj.LineLength = 1.0;
            totalTJMeasure += 1.0;
        }

        // Compute dihedral angles using local TJ normals (fallback to adjacent boundary mean normals)
        dVector3 nAB = acc.NAB;
        dVector3 nBC = acc.NBC;
        dVector3 nAC = acc.NAC;

        if (nAB.abs() < 1.0e-12) { auto it = boundaryIdxMap.find({key[0], key[1]}); if (it != boundaryIdxMap.end()) nAB = summary.Boundaries[it->second].MeanNormal; }
        if (nBC.abs() < 1.0e-12) { auto it = boundaryIdxMap.find({key[1], key[2]}); if (it != boundaryIdxMap.end()) nBC = summary.Boundaries[it->second].MeanNormal; }
        if (nAC.abs() < 1.0e-12) { auto it = boundaryIdxMap.find({key[0], key[2]}); if (it != boundaryIdxMap.end()) nAC = summary.Boundaries[it->second].MeanNormal; }

        if (nAB.abs() > 1.0e-12 && nBC.abs() > 1.0e-12 && nAC.abs() > 1.0e-12)
        {
            nAB.normalize();
            nBC.normalize();
            nAC.normalize();

            auto dihedralDeg = [](const dVector3& nOut1, const dVector3& nOut2) -> double
            {
                double dot = std::max(-1.0, std::min(1.0, nOut1 * nOut2));
                return 180.0 - std::acos(dot) * (180.0 / Pi);
            };

            // Outward normals from A: nAB, nAC
            // Outward normals from B: -nAB, nBC
            // Outward normals from C: -nAC, -nBC
            tj.DihedralAnglesDeg[0] = dihedralDeg(nAB, nAC);
            tj.DihedralAnglesDeg[1] = dihedralDeg(nAB * (-1.0), nBC);
            tj.DihedralAnglesDeg[2] = dihedralDeg(nAC * (-1.0), nBC * (-1.0));

            for (int q = 0; q < 3; ++q) allDihedrals.push_back(tj.DihedralAnglesDeg[q]);
        }

        summary.TripleJunctions.push_back(tj);
    }

    // Quadruple points
    summary.QuadruplePoints.reserve(qMap.size());
    for (const auto& [qKey, val] : qMap)
    {
        QuadruplePointRecord qp;
        qp.Grains = qKey;
        qp.VoxelCount = val.first;
        qp.Centroid = (val.first > 0) ? (val.second / static_cast<double>(val.first)) : dVector3::ZeroVector();
        summary.QuadruplePoints.push_back(qp);
    }

    summary.NumBoundaries      = summary.Boundaries.size();
    summary.NumTripleJunctions = summary.TripleJunctions.size();
    summary.NumQuadPoints      = summary.QuadruplePoints.size();

    const double totalVol = G.TotalVolume();
    if (totalVol > 0.0)
    {
        summary.TripleJunctionLengthDensity = totalTJMeasure / totalVol;
        summary.QuadPointNumberDensity      = static_cast<double>(summary.NumQuadPoints) / totalVol;
    }

    // Dihedral angle stats
    if (!allDihedrals.empty())
    {
        auto dStats = MicrostructureUtils::ComputeStats(allDihedrals);
        summary.MeanDihedralAngleDeg = dStats.Mean;
        summary.StdDihedralAngleDeg  = dStats.StdDev;
        summary.DihedralAngleHistogram = MicrostructureUtils::BuildHistogram1D(allDihedrals, cfg.HistogramBins, 0.0, 180.0, false);
    }

    // Coordination stats & Classical Topological Laws (Aboav-Weaire, Lewis, von Neumann-Mullins)
    std::vector<double> coordVals;
    coordVals.reserve(summary.CoordinationNumbers.size());
    for (const auto& [gid, deg] : summary.CoordinationNumbers)
    {
        coordVals.push_back(static_cast<double>(deg));
    }
    summary.CoordinationStats = MicrostructureUtils::ComputeStats(coordVals);
    if (!coordVals.empty())
    {
        double maxDeg = summary.CoordinationStats.Max;
        int nBins = std::max(1, static_cast<int>(maxDeg) + 1);
        summary.CoordinationHistogram = MicrostructureUtils::BuildHistogram1D(coordVals, nBins, -0.5, maxDeg + 0.5, false);
    }

    summary.Laws.MeanCoordination = summary.CoordinationStats.Mean;
    summary.Laws.VarCoordination  = summary.CoordinationStats.Variance;

    // Aboav-Weaire: n * m(n) vs n  =>  slope = (F0 - a)  =>  a = F0 - slope
    std::map<size_t, std::pair<double, size_t>> nbrSumByN;
    for (const auto& [gid, nbrs] : summary.AdjacencyList)
    {
        size_t n = nbrs.size();
        if (n == 0) continue;
        double sumNbrDeg = 0.0;
        for (size_t nb : nbrs) sumNbrDeg += static_cast<double>(summary.CoordinationNumbers[nb]);
        nbrSumByN[n].first  += sumNbrDeg / static_cast<double>(n);
        nbrSumByN[n].second += 1;
    }
    std::vector<double> awX, awY;
    for (const auto& [n, p] : nbrSumByN)
    {
        if (p.second > 0)
        {
            double mn = p.first / static_cast<double>(p.second);
            summary.Laws.MeanNeighborFacesByFaces[n] = mn;
            awX.push_back(static_cast<double>(n));
            awY.push_back(static_cast<double>(n) * mn);
        }
    }
    auto awFit = MicrostructureUtils::LinearRegression(awX, awY);
    if (awFit.Valid)
    {
        const double F0 = (dim == 2) ? 6.0 : summary.Laws.MeanCoordination;
        summary.Laws.AboavWeaireA  = F0 - awFit.Slope;
        summary.Laws.AboavWeaireR2 = awFit.R2;
    }

    // Lewis's law: <V(n)> / <V> vs n
    std::map<size_t, double> volByGrain;
    if (morphology)
    {
        for (const auto& gr : morphology->Grains) volByGrain[gr.GrainID] = gr.Volume;
    }
    else
    {
        for (size_t idx = 0; idx < nFields; ++idx)
        {
            if (Phase.FieldsProperties[idx].Exist && Phase.FieldsProperties[idx].Volume > 0.0)
            {
                volByGrain[idx] = Phase.FieldsProperties[idx].Volume * cellVol;
            }
        }
    }

    double meanVol = 0.0;
    size_t volCount = 0;
    std::map<size_t, std::pair<double, size_t>> volSumByN;
    for (const auto& [gid, deg] : summary.CoordinationNumbers)
    {
        auto vit = volByGrain.find(gid);
        if (vit == volByGrain.end() || vit->second <= 0.0) continue;
        meanVol += vit->second;
        volCount++;
        volSumByN[deg].first += vit->second;
        volSumByN[deg].second++;
    }
    if (volCount > 0) meanVol /= static_cast<double>(volCount);

    std::vector<double> lewisX, lewisY;
    for (const auto& [n, p] : volSumByN)
    {
        if (p.second > 0 && meanVol > 0.0)
        {
            double avgV = p.first / static_cast<double>(p.second);
            summary.Laws.MeanVolumeByFaces[n] = avgV;
            lewisX.push_back(static_cast<double>(n));
            lewisY.push_back(avgV / meanVol);
        }
    }
    auto lewisFit = MicrostructureUtils::LinearRegression(lewisX, lewisY);
    if (lewisFit.Valid)
    {
        summary.Laws.LewisSlope     = lewisFit.Slope;
        summary.Laws.LewisIntercept = lewisFit.Intercept;
        summary.Laws.LewisR2        = lewisFit.R2;
    }

    // von Neumann-Mullins correlation if FieldsDot has data
    if (Phase.FieldsDot.size() > 0)
    {
        std::vector<double> dVdt(nFields, 0.0);
        bool anyDot = false;
        STORAGE_LOOP_BEGIN(i, j, k, Phase.FieldsDot, 0)
        {
            for (auto it = Phase.FieldsDot(i, j, k).cbegin(); it != Phase.FieldsDot(i, j, k).cend(); ++it)
            {
                if (it->indexA < nFields) { dVdt[it->indexA] += it->value1 * cellVol; if (std::fabs(it->value1) > 0.0) anyDot = true; }
                if (it->indexB < nFields) { dVdt[it->indexB] += it->value2 * cellVol; if (std::fabs(it->value2) > 0.0) anyDot = true; }
            }
        }
        STORAGE_LOOP_END

        MicrostructureUtils::MPIAllReduceSumVector(dVdt);
        size_t anyDotInt = MicrostructureUtils::MPIAllReduceSum(static_cast<size_t>(anyDot ? 1 : 0));
        anyDot = (anyDotInt > 0);

        if (anyDot)
        {
            std::vector<double> vnX, vnY;
            for (const auto& [gid, deg] : summary.CoordinationNumbers)
            {
                if (gid < nFields && deg > 0)
                {
                    vnX.push_back(static_cast<double>(deg) - 6.0);
                    vnY.push_back(dVdt[gid]);
                }
            }
            auto vnFit = MicrostructureUtils::LinearRegression(vnX, vnY);
            if (vnFit.Valid)
            {
                double r = std::sqrt(std::max(0.0, vnFit.R2));
                summary.Laws.VonNeumannCorr = (vnFit.Slope >= 0.0) ? r : -r;
            }
        }
    }

    // Per-phase percolation & geometric tortuosity
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    summary.PhasePercolation.reserve(nPhases);
    for (size_t p = 0; p < nPhases; ++p)
    {
        PercolationStats ps;
        ps.TargetPhase = p;
        auto ccl = GrainMorphologyAnalyzer::LabelConnectedComponents(Phase, p, BC, cfg.InterfaceThreshold, (dim == 3 ? 6 : 4));
        ps.NumClusters      = ccl.NumComponents;
        ps.PercolatesX      = ccl.PercolatesX;
        ps.PercolatesY      = ccl.PercolatesY;
        ps.PercolatesZ      = ccl.PercolatesZ;
        ps.GiantClusterFrac = ccl.GiantComponentFrac;

        if (ps.PercolatesX || ps.PercolatesY || ps.PercolatesZ)
        {
            Storage3D<int, 0> mask;
            mask.Allocate(G, 0);
            OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, ccl.Labels, 0, )
            {
                mask(i, j, k) = (ccl.Labels(i, j, k) > 0) ? 1 : 0;
            }
            OMP_PARALLEL_STORAGE_LOOP_END

            if (ps.PercolatesX) ps.TortuosityX = ComputeGeometricTortuosity(mask, G, 0, BC);
            if (ps.PercolatesY) ps.TortuosityY = ComputeGeometricTortuosity(mask, G, 1, BC);
            if (ps.PercolatesZ) ps.TortuosityZ = ComputeGeometricTortuosity(mask, G, 2, BC);
        }
        summary.PhasePercolation.push_back(ps);
    }

    return summary;
}

} // namespace openphase
