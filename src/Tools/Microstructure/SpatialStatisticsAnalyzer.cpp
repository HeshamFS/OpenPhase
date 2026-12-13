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

#include "Tools/Microstructure/SpatialStatisticsAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <vector>

namespace openphase
{

namespace
{
// Exact O(n) 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
void EDT1D_NonPeriodic(const std::vector<double>& f, std::vector<double>& d)
{
    const int n = static_cast<int>(f.size());
    d.resize(n);
    if (n == 0) return;

    std::vector<int>    v(n, 0);
    std::vector<double> z(n + 1, 0.0);
    const double INF = 1.0e20;

    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] =  INF;

    for (int q = 1; q < n; ++q)
    {
        if (f[q] >= 0.5 * INF) continue;
        while (true)
        {
            const int r = v[k];
            if (f[r] >= 0.5 * INF)
            {
                v[k] = q;
                break;
            }
            double s = ((f[q] + static_cast<double>(q)*q) - (f[r] + static_cast<double>(r)*r))
                     / (2.0 * static_cast<double>(q - r));
            if (s <= z[k])
            {
                if (k == 0) { v[0] = q; break; }
                --k;
            }
            else
            {
                ++k;
                v[k] = q;
                z[k] = s;
                z[k + 1] = INF;
                break;
            }
        }
    }

    k = 0;
    for (int q = 0; q < n; ++q)
    {
        while (z[k + 1] < static_cast<double>(q)) ++k;
        const int r = v[k];
        if (f[r] >= 0.5 * INF) d[q] = INF;
        else
        {
            double diff = static_cast<double>(q - r);
            d[q] = diff * diff + f[r];
        }
    }
}

void EDT1D_Periodic(const std::vector<double>& f, std::vector<double>& d)
{
    const int n = static_cast<int>(f.size());
    if (n <= 1) { d = f; return; }
    // Tiling 3 copies guarantees exact periodic wrap-around in O(3n) = O(n)
    std::vector<double> f3(3 * n), d3;
    for (int i = 0; i < n; ++i)
    {
        f3[i] = f3[i + n] = f3[i + 2 * n] = f[i];
    }
    EDT1D_NonPeriodic(f3, d3);
    d.resize(n);
    for (int i = 0; i < n; ++i) d[i] = d3[i + n];
}

void ExtractPhaseFieldFlat(const PhaseField& Phase, size_t phaseIdx, std::vector<double>& buf)
{
    const auto& G = Phase.Grid;
    const size_t total = static_cast<size_t>(G.Nx) * static_cast<size_t>(G.Ny) * static_cast<size_t>(G.Nz);
    buf.assign(total, 0.0);

    for (int i = 0; i < G.Nx; ++i)
    for (int j = 0; j < G.Ny; ++j)
    for (int k = 0; k < G.Nz; ++k)
    {
        double val = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == phaseIdx)
            {
                val += it->value;
            }
        }
        size_t idx = (static_cast<size_t>(i) * static_cast<size_t>(G.Ny) + static_cast<size_t>(j)) * static_cast<size_t>(G.Nz) + static_cast<size_t>(k);
        buf[idx] = val;
    }
}
} // anonymous namespace

SpatialCorrelationData SpatialStatisticsAnalyzer::ComputeTwoPointCorrelation(const PhaseField& Phase,
                                                                             size_t phaseA,
                                                                             size_t phaseB)
{
    SpatialCorrelationData data;
    data.PhaseA = phaseA;
    data.PhaseB = phaseB;

    const auto& G = Phase.Grid;
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const size_t nLocal = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
    if (nLocal == 0) return data;

    int totNx = Nx, totNy = Ny, totNz = Nz, offX = 0;
    bool useMPI = false;
#ifdef MPI_PARALLEL
    if (MPI_SIZE > 1 && !MPI_3D_DECOMPOSITION && Ny == G.TotalNy && Nz == G.TotalNz)
    {
        op_fftw_mpi_init();
        ptrdiff_t ln0 = 0, l0s = 0;
        ptrdiff_t allocC = op_fftw_mpi_local_size_3d(
            G.TotalNx, G.TotalNy, G.TotalNz / 2 + 1, OP_MPI_COMM_WORLD, &ln0, &l0s);
        if (static_cast<int>(ln0) == Nx && static_cast<int>(l0s) == G.OffsetX && allocC > 0)
        {
            useMPI = true;
            totNx  = G.TotalNx;
            totNy  = G.TotalNy;
            totNz  = G.TotalNz;
            offX   = G.OffsetX;
        }
    }
#endif

    const size_t Ntot    = static_cast<size_t>(totNx) * static_cast<size_t>(totNy) * static_cast<size_t>(totNz);
    const int    NzHalf  = totNz / 2 + 1;
    const size_t padZ    = useMPI ? static_cast<size_t>(2 * NzHalf) : static_cast<size_t>(totNz);
    size_t nRealAlloc    = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * padZ;
    size_t nCplxAlloc    = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(NzHalf);
#ifdef MPI_PARALLEL
    if (useMPI)
    {
        ptrdiff_t ln0 = 0, l0s = 0;
        ptrdiff_t allocC = op_fftw_mpi_local_size_3d(totNx, totNy, NzHalf, OP_MPI_COMM_WORLD, &ln0, &l0s);
        nCplxAlloc = static_cast<size_t>(std::max<ptrdiff_t>(1, allocC));
        nRealAlloc = 2 * nCplxAlloc;
    }
#endif

    std::vector<double> fA;
    ExtractPhaseFieldFlat(Phase, phaseA, fA);
    double sumA = std::accumulate(fA.begin(), fA.end(), 0.0);
    if (useMPI) sumA = MicrostructureUtils::MPIAllReduceSum(sumA);
    const double meanA = sumA / static_cast<double>(Ntot);

    double* inA = fftw_alloc_real(nRealAlloc);
    fftw_complex* outA = fftw_alloc_complex(nCplxAlloc);
    std::fill(inA, inA + nRealAlloc, 0.0);
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        size_t src = (static_cast<size_t>(i) * Ny + j) * Nz + k;
        size_t dst = (static_cast<size_t>(i) * totNy + j) * padZ + k;
        inA[dst] = fA[src];
    }

#ifdef MPI_PARALLEL
    fftw_plan pFwdMPI = nullptr;
    fftw_plan pInvMPI = nullptr;
    if (useMPI)
    {
        pFwdMPI = op_fftw_mpi_plan_dft_r2c_3d(totNx, totNy, totNz, inA, outA, OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
        fftw_execute(pFwdMPI);
    }
    else
#endif
    {
        MicrostructureUtils::ExecuteCachedFFT3D_R2C(totNx, totNy, totNz, inA, outA);
    }

    double meanB = meanA;
    const size_t nCplxActive = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(NzHalf);
    if (phaseA == phaseB)
    {
        #pragma omp parallel for
        for (size_t idx = 0; idx < nCplxActive; ++idx)
        {
            double re = outA[idx][0], im = outA[idx][1];
            outA[idx][0] = re * re + im * im;
            outA[idx][1] = 0.0;
        }
    }
    else
    {
        std::vector<double> fB;
        ExtractPhaseFieldFlat(Phase, phaseB, fB);
        double sumB = std::accumulate(fB.begin(), fB.end(), 0.0);
        if (useMPI) sumB = MicrostructureUtils::MPIAllReduceSum(sumB);
        meanB = sumB / static_cast<double>(Ntot);

        double* inB = fftw_alloc_real(nRealAlloc);
        fftw_complex* outB = fftw_alloc_complex(nCplxAlloc);
        std::fill(inB, inB + nRealAlloc, 0.0);
        #pragma omp parallel for collapse(3)
        for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j)
        for (int k = 0; k < Nz; ++k)
        {
            size_t src = (static_cast<size_t>(i) * Ny + j) * Nz + k;
            size_t dst = (static_cast<size_t>(i) * totNy + j) * padZ + k;
            inB[dst] = fB[src];
        }
#ifdef MPI_PARALLEL
        if (useMPI)
        {
            fftw_plan pFwdB = op_fftw_mpi_plan_dft_r2c_3d(totNx, totNy, totNz, inB, outB, OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
            fftw_execute(pFwdB);
            fftw_destroy_plan(pFwdB);
        }
        else
#endif
        {
            MicrostructureUtils::ExecuteCachedFFT3D_R2C(totNx, totNy, totNz, inB, outB);
        }
        fftw_free(inB);

        #pragma omp parallel for
        for (size_t idx = 0; idx < nCplxActive; ++idx)
        {
            double aRe = outA[idx][0], aIm = outA[idx][1];
            double bRe = outB[idx][0], bIm = outB[idx][1];
            outA[idx][0] = aRe * bRe + aIm * bIm;
            outA[idx][1] = aRe * bIm - aIm * bRe;
        }
        fftw_free(outB);
    }

    double* s2Map = fftw_alloc_real(nRealAlloc);
#ifdef MPI_PARALLEL
    if (useMPI)
    {
        pInvMPI = op_fftw_mpi_plan_dft_c2r_3d(totNx, totNy, totNz, outA, s2Map, OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
        fftw_execute(pInvMPI);
        if (pFwdMPI) fftw_destroy_plan(pFwdMPI);
        if (pInvMPI) fftw_destroy_plan(pInvMPI);
    }
    else
#endif
    {
        MicrostructureUtils::ExecuteCachedFFT3D_C2R(totNx, totNy, totNz, outA, s2Map);
    }
    fftw_free(inA);
    fftw_free(outA);

    const double norm = 1.0 / (static_cast<double>(Ntot) * static_cast<double>(Ntot));

    // Directional profiles (MPI-safe via reduction across slabs)
    if (G.dNx)
    {
        int maxRx = totNx / 2;
        data.S2_X.assign(maxRx + 1, 0.0);
        for (int i = 0; i < Nx; ++i)
        {
            int gx = i + offX;
            if (gx <= maxRx)
            {
                size_t idx = (static_cast<size_t>(i) * totNy) * padZ;
                data.S2_X[gx] = s2Map[idx] * norm;
            }
        }
        if (useMPI) MicrostructureUtils::MPIAllReduceSumVector(data.S2_X);
    }
    if (G.dNy)
    {
        int maxRy = totNy / 2;
        data.S2_Y.assign(maxRy + 1, 0.0);
        if (offX == 0)
        {
            for (int ry = 0; ry <= maxRy; ++ry)
            {
                size_t idx = static_cast<size_t>(ry) * padZ;
                data.S2_Y[ry] = s2Map[idx] * norm;
            }
        }
        if (useMPI) MicrostructureUtils::MPIAllReduceSumVector(data.S2_Y);
    }
    if (G.dNz)
    {
        int maxRz = totNz / 2;
        data.S2_Z.assign(maxRz + 1, 0.0);
        if (offX == 0)
        {
            for (int rz = 0; rz <= maxRz; ++rz)
            {
                data.S2_Z[rz] = s2Map[rz] * norm;
            }
        }
        if (useMPI) MicrostructureUtils::MPIAllReduceSumVector(data.S2_Z);
    }

    // Radially averaged S2(r) up to half of smallest active box dimension
    int maxRCells = std::numeric_limits<int>::max();
    if (G.dNx) maxRCells = std::min(maxRCells, totNx / 2);
    if (G.dNy) maxRCells = std::min(maxRCells, totNy / 2);
    if (G.dNz) maxRCells = std::min(maxRCells, totNz / 2);
    if (maxRCells == std::numeric_limits<int>::max() || maxRCells < 1) maxRCells = 1;

    std::vector<double> rSum(maxRCells + 1, 0.0);
    std::vector<size_t> rCnt(maxRCells + 1, 0);

    #pragma omp parallel
    {
        std::vector<double> locSum(maxRCells + 1, 0.0);
        std::vector<size_t> locCnt(maxRCells + 1, 0);
        #pragma omp for schedule(static)
        for (int i = 0; i < Nx; ++i)
        {
            int gx = i + offX;
            int dx = (gx <= totNx / 2) ? gx : (gx - totNx);
            for (int j = 0; j < totNy; ++j)
            {
                int dy = (j <= totNy / 2) ? j : (j - totNy);
                for (int k = 0; k < totNz; ++k)
                {
                    int dz = (k <= totNz / 2) ? k : (k - totNz);
                    double r = std::sqrt(static_cast<double>(dx*dx + dy*dy + dz*dz));
                    int bin = static_cast<int>(std::llround(r));
                    if (bin <= maxRCells)
                    {
                        size_t idx = (static_cast<size_t>(i) * totNy + j) * padZ + k;
                        locSum[bin] += s2Map[idx] * norm;
                        locCnt[bin]++;
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b <= maxRCells; ++b) { rSum[b] += locSum[b]; rCnt[b] += locCnt[b]; }
        }
    }
    fftw_free(s2Map);

    if (useMPI)
    {
        MicrostructureUtils::MPIAllReduceSumVector(rSum);
        MicrostructureUtils::MPIAllReduceSumVector(rCnt);
    }

    data.Radius.reserve(maxRCells + 1);
    data.S2_Radial.reserve(maxRCells + 1);
    data.Covariance.reserve(maxRCells + 1);

    for (int b = 0; b <= maxRCells; ++b)
    {
        if (rCnt[b] == 0) continue;
        double s2 = rSum[b] / static_cast<double>(rCnt[b]);
        data.Radius.push_back(b * G.dx);
        data.S2_Radial.push_back(s2);
        data.Covariance.push_back(s2 - meanA * meanB);
    }

    // Integral correlation length & first minimum
    if (data.Covariance.size() >= 2 && data.Covariance[0] > 1.0e-15)
    {
        const double c0 = data.Covariance[0];
        double xi = 0.0;
        for (size_t i = 1; i < data.Covariance.size(); ++i)
        {
            double dr = data.Radius[i] - data.Radius[i - 1];
            if (data.Covariance[i] <= 0.0)
            {
                // Linear zero crossing
                double frac = data.Covariance[i - 1] / (data.Covariance[i - 1] - data.Covariance[i]);
                xi += 0.5 * (data.Covariance[i - 1] / c0) * (frac * dr);
                break;
            }
            xi += 0.5 * ((data.Covariance[i - 1] + data.Covariance[i]) / c0) * dr;
        }
        data.CorrelationLength = xi;

        for (size_t i = 1; i + 1 < data.Covariance.size(); ++i)
        {
            if (data.Covariance[i] < data.Covariance[i - 1] && data.Covariance[i] <= data.Covariance[i + 1])
            {
                data.FirstMinimumRadius = data.Radius[i];
                break;
            }
        }
    }

    return data;
}

StructureFactorData SpatialStatisticsAnalyzer::ComputeStructureFactor(const PhaseField& Phase,
                                                                      size_t phaseIdx)
{
    StructureFactorData data;
    data.PhaseIndex = phaseIdx;

    const auto& G = Phase.Grid;
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const int dim = G.Active();
    const size_t nLocal = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
    if (nLocal == 0) return data;

    int totNx = Nx, totNy = Ny, totNz = Nz, offX = 0;
    bool useMPI = false;
#ifdef MPI_PARALLEL
    if (MPI_SIZE > 1 && !MPI_3D_DECOMPOSITION && Ny == G.TotalNy && Nz == G.TotalNz)
    {
        op_fftw_mpi_init();
        ptrdiff_t ln0 = 0, l0s = 0;
        ptrdiff_t allocC = op_fftw_mpi_local_size_3d(
            G.TotalNx, G.TotalNy, G.TotalNz / 2 + 1, OP_MPI_COMM_WORLD, &ln0, &l0s);
        if (static_cast<int>(ln0) == Nx && static_cast<int>(l0s) == G.OffsetX && allocC > 0)
        {
            useMPI = true;
            totNx  = G.TotalNx;
            totNy  = G.TotalNy;
            totNz  = G.TotalNz;
            offX   = G.OffsetX;
        }
    }
#endif

    const size_t Ntot   = static_cast<size_t>(totNx) * static_cast<size_t>(totNy) * static_cast<size_t>(totNz);
    const int    NzHalf = totNz / 2 + 1;
    const size_t padZ   = useMPI ? static_cast<size_t>(2 * NzHalf) : static_cast<size_t>(totNz);
    size_t nRealAlloc   = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * padZ;
    size_t nCplxAlloc   = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(NzHalf);
#ifdef MPI_PARALLEL
    if (useMPI)
    {
        ptrdiff_t ln0 = 0, l0s = 0;
        ptrdiff_t allocC = op_fftw_mpi_local_size_3d(totNx, totNy, NzHalf, OP_MPI_COMM_WORLD, &ln0, &l0s);
        nCplxAlloc = static_cast<size_t>(std::max<ptrdiff_t>(1, allocC));
        nRealAlloc = 2 * nCplxAlloc;
    }
#endif

    std::vector<double> f;
    ExtractPhaseFieldFlat(Phase, phaseIdx, f);
    double sumF = std::accumulate(f.begin(), f.end(), 0.0);
    if (useMPI) sumF = MicrostructureUtils::MPIAllReduceSum(sumF);
    const double meanF = sumF / static_cast<double>(Ntot);

    double* in = fftw_alloc_real(nRealAlloc);
    fftw_complex* out = fftw_alloc_complex(nCplxAlloc);
    std::fill(in, in + nRealAlloc, 0.0);
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        size_t src = (static_cast<size_t>(i) * Ny + j) * Nz + k;
        size_t dst = (static_cast<size_t>(i) * totNy + j) * padZ + k;
        in[dst] = f[src] - meanF;
    }

#ifdef MPI_PARALLEL
    if (useMPI)
    {
        fftw_plan plan = op_fftw_mpi_plan_dft_r2c_3d(totNx, totNy, totNz, in, out, OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
        fftw_execute(plan);
        fftw_destroy_plan(plan);
    }
    else
#endif
    {
        MicrostructureUtils::ExecuteCachedFFT3D_R2C(totNx, totNy, totNz, in, out);
    }
    fftw_free(in);

    const double dkx = G.dNx ? (2.0 * Pi / (totNx * G.dx)) : 0.0;
    const double dky = G.dNy ? (2.0 * Pi / (totNy * G.dx)) : 0.0;
    const double dkz = G.dNz ? (2.0 * Pi / (totNz * G.dx)) : 0.0;
    const double kNyq = Pi / G.dx;

    const int nBins = std::max(8, std::min(64, std::max({totNx, totNy, totNz}) / 2));
    const double dkBin = kNyq / static_cast<double>(nBins);
    std::vector<double> kSum(nBins, 0.0), sSum(nBins, 0.0);
    std::vector<size_t> kCnt(nBins, 0);

    const double invN = 1.0 / static_cast<double>(Ntot);

    #pragma omp parallel
    {
        std::vector<double> lkSum(nBins, 0.0), lsSum(nBins, 0.0);
        std::vector<size_t> lkCnt(nBins, 0);
        #pragma omp for schedule(static)
        for (int i = 0; i < Nx; ++i)
        {
            const int gx = i + offX;
            const int mx = (gx <= totNx / 2) ? gx : (gx - totNx);
            const double kx = mx * dkx;
            for (int j = 0; j < totNy; ++j)
            {
                const int my = (j <= totNy / 2) ? j : (j - totNy);
                const double ky = my * dky;
                for (int k = 0; k < NzHalf; ++k)
                {
                    const double kz = k * dkz;
                    const double kmag = std::sqrt(kx * kx + ky * ky + kz * kz);
                    if (kmag <= 1.0e-15 || kmag > kNyq) continue;

                    const double mult = (k > 0 && k < totNz - k) ? 2.0 : 1.0;
                    const size_t idx = (static_cast<size_t>(i) * totNy + j) * static_cast<size_t>(NzHalf) + k;
                    const double re = out[idx][0], im = out[idx][1];
                    const double Sk = (re * re + im * im) * invN;

                    int bin = static_cast<int>(kmag / dkBin);
                    if (bin >= nBins) bin = nBins - 1;
                    lkSum[bin] += mult * kmag;
                    lsSum[bin] += mult * Sk;
                    lkCnt[bin] += static_cast<size_t>(mult);
                }
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < nBins; ++b)
            {
                kSum[b] += lkSum[b]; sSum[b] += lsSum[b]; kCnt[b] += lkCnt[b];
            }
        }
    }
    fftw_free(out);

    if (useMPI)
    {
        MicrostructureUtils::MPIAllReduceSumVector(kSum);
        MicrostructureUtils::MPIAllReduceSumVector(sSum);
        MicrostructureUtils::MPIAllReduceSumVector(kCnt);
    }

    double maxSk = -1.0;
    double numK1 = 0.0, denK1 = 0.0;
    for (int b = 0; b < nBins; ++b)
    {
        if (kCnt[b] == 0) continue;
        double kb = kSum[b] / static_cast<double>(kCnt[b]);
        double sb = sSum[b] / static_cast<double>(kCnt[b]);
        data.Wavenumber.push_back(kb);
        data.Sk_Radial.push_back(sb);
        if (sb > maxSk) { maxSk = sb; data.PeakWavenumber = kb; }
        numK1 += kb * sb;
        denK1 += sb;
    }

    if (denK1 > 1.0e-30)
    {
        data.FirstMomentK1 = numK1 / denK1;
        data.CharacteristicLength = (data.FirstMomentK1 > 0.0) ? (2.0 * Pi / data.FirstMomentK1) : 0.0;

        const double k1d = std::pow(data.FirstMomentK1, dim);
        data.ScaledK.resize(data.Wavenumber.size());
        data.ScaledSk.resize(data.Sk_Radial.size());
        for (size_t i = 0; i < data.Wavenumber.size(); ++i)
        {
            data.ScaledK[i]  = data.Wavenumber[i] / data.FirstMomentK1;
            data.ScaledSk[i] = k1d * data.Sk_Radial[i];
        }
    }

    // Porod's law high-k tail: fit log(S(k)) vs log(k) over upper half of non-zero spectrum (up to 0.75*kNyq)
    std::vector<double> logK, logS;
    double porodSum = 0.0;
    size_t porodCnt = 0;
    const double kLow  = std::max(data.PeakWavenumber * 1.5, 0.25 * kNyq);
    const double kHigh = 0.75 * kNyq;
    for (size_t i = 0; i < data.Wavenumber.size(); ++i)
    {
        if (data.Wavenumber[i] >= kLow && data.Wavenumber[i] <= kHigh && data.Sk_Radial[i] > 1.0e-20)
        {
            logK.push_back(std::log(data.Wavenumber[i]));
            logS.push_back(std::log(data.Sk_Radial[i]));
            porodSum += std::pow(data.Wavenumber[i], dim + 1) * data.Sk_Radial[i];
            porodCnt++;
        }
    }
    auto pFit = MicrostructureUtils::LinearRegression(logK, logS);
    if (pFit.Valid) data.PorodSlope = pFit.Slope;
    if (porodCnt > 0) data.PorodConstant = porodSum / static_cast<double>(porodCnt);

    return data;
}

ChordLengthData SpatialStatisticsAnalyzer::ComputeChordLengthAndLinealPath(const PhaseField& Phase,
                                                                           size_t phaseIdx,
                                                                           const BoundaryConditions* BC,
                                                                           double threshold,
                                                                           int numBins)
{
    ChordLengthData data;
    data.PhaseIndex = phaseIdx;
    const auto& G = Phase.Grid;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    Storage3D<int, 0> mask;
    mask.Allocate(G, 0);
    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        double val = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == phaseIdx)
            {
                val += it->value;
            }
        }
        mask(i, j, k) = (val >= threshold) ? 1 : 0;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::vector<int> chordsX, chordsY, chordsZ;
    size_t totalCellsScanned = 0;
    int maxChordCells = 0;

    auto extractLineChords = [&](const std::vector<int>& line, bool periodic, std::vector<int>& out)
    {
        const int L = static_cast<int>(line.size());
        if (L == 0) return;
        totalCellsScanned += static_cast<size_t>(L);

        int i = 0;
        int firstRun = 0;
        bool startsIn = (line[0] != 0);
        if (periodic && startsIn)
        {
            while (i < L && line[i] != 0) { firstRun++; i++; }
            if (i == L)
            {
                out.push_back(L);
                if (L > maxChordCells) maxChordCells = L;
                return;
            }
        }

        int lastRun = 0;
        while (i < L)
        {
            if (line[i] != 0)
            {
                int run = 0;
                while (i < L && line[i] != 0) { run++; i++; }
                if (periodic && i == L && startsIn)
                {
                    lastRun = run;
                }
                else
                {
                    out.push_back(run);
                    if (run > maxChordCells) maxChordCells = run;
                }
            }
            else i++;
        }
        if (periodic && startsIn)
        {
            int wrapped = firstRun + lastRun;
            if (wrapped > 0)
            {
                out.push_back(wrapped);
                if (wrapped > maxChordCells) maxChordCells = wrapped;
            }
        }
    };

    if (G.dNx)
    {
        std::vector<int> line(G.Nx);
        for (int k = 0; k < G.Nz; ++k)
        for (int j = 0; j < G.Ny; ++j)
        {
            for (int i = 0; i < G.Nx; ++i) line[i] = mask(i, j, k);
            extractLineChords(line, perX, chordsX);
        }
    }
    if (G.dNy)
    {
        std::vector<int> line(G.Ny);
        for (int k = 0; k < G.Nz; ++k)
        for (int i = 0; i < G.Nx; ++i)
        {
            for (int j = 0; j < G.Ny; ++j) line[j] = mask(i, j, k);
            extractLineChords(line, perY, chordsY);
        }
    }
    if (G.dNz)
    {
        std::vector<int> line(G.Nz);
        for (int j = 0; j < G.Ny; ++j)
        for (int i = 0; i < G.Nx; ++i)
        {
            for (int k = 0; k < G.Nz; ++k) line[k] = mask(i, j, k);
            extractLineChords(line, perZ, chordsZ);
        }
    }

    auto meanPhys = [&](const std::vector<int>& ch) -> double
    {
        if (ch.empty()) return 0.0;
        double s = 0.0;
        for (int c : ch) s += static_cast<double>(c);
        return (s / static_cast<double>(ch.size())) * G.dx;
    };

    data.MeanChordX = meanPhys(chordsX);
    data.MeanChordY = meanPhys(chordsY);
    data.MeanChordZ = meanPhys(chordsZ);

    std::vector<double> allChordsPhys;
    allChordsPhys.reserve(chordsX.size() + chordsY.size() + chordsZ.size());
    std::vector<int> allChordsInt;
    allChordsInt.reserve(allChordsPhys.capacity());
    for (int c : chordsX) { allChordsInt.push_back(c); allChordsPhys.push_back(c * G.dx); }
    for (int c : chordsY) { allChordsInt.push_back(c); allChordsPhys.push_back(c * G.dx); }
    for (int c : chordsZ) { allChordsInt.push_back(c); allChordsPhys.push_back(c * G.dx); }

    if (!allChordsPhys.empty())
    {
        double s = std::accumulate(allChordsPhys.begin(), allChordsPhys.end(), 0.0);
        data.MeanChordAll = s / static_cast<double>(allChordsPhys.size());
        data.ChordHistogram = MicrostructureUtils::BuildHistogram1D(allChordsPhys, numBins);
    }

    // Exact Lineal-Path function L(r): probability a segment of length r cells lies inside phase
    const int maxLP = std::min(maxChordCells, std::max({G.Nx, G.Ny, G.Nz}) / 2);
    if (maxLP >= 1 && totalCellsScanned > 0)
    {
        data.LinealPathR.resize(maxLP + 1);
        data.LinealPathL.assign(maxLP + 1, 0.0);
        for (int r = 0; r <= maxLP; ++r) data.LinealPathR[r] = r * G.dx;

        // Exact O(maxLP + Nchords) evaluation: chord of length c contributes (c - r) valid start positions
        // for segment length r (with L(0) = phase fraction = sum(c)/totalCellsScanned)
        for (int c : allChordsInt)
        {
            const int lim = std::min(c, maxLP + 1);
            for (int r = 0; r < lim; ++r)
            {
                data.LinealPathL[r] += static_cast<double>(c - r);
            }
        }
        for (int r = 0; r <= maxLP; ++r)
        {
            data.LinealPathL[r] /= static_cast<double>(totalCellsScanned);
        }
    }

    return data;
}

Storage3D<double, 0> SpatialStatisticsAnalyzer::ComputeExactEDT(const Storage3D<int, 0>& mask,
                                                                const GridParameters& G,
                                                                const BoundaryConditions* BC)
{
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;
    const double INF = 1.0e20;

    Storage3D<double, 0> distSq;
    distSq.Allocate(G, 0);

    bool anyZero = false;
    STORAGE_LOOP_BEGIN(i, j, k, distSq, 0)
    {
        if (mask(i, j, k) == 0) { distSq(i, j, k) = 0.0; anyZero = true; }
        else                    { distSq(i, j, k) = INF; }
    }
    STORAGE_LOOP_END

    if (!anyZero)
    {
        // Entire domain is foreground
        double maxD = std::sqrt(static_cast<double>(Nx*Nx + Ny*Ny + Nz*Nz)) * G.dx;
        STORAGE_LOOP_BEGIN(i, j, k, distSq, 0) { distSq(i, j, k) = maxD; } STORAGE_LOOP_END
        return distSq;
    }

    // Separable 1D passes: X -> Y -> Z
    if (G.dNx && Nx > 1)
    {
        #pragma omp parallel
        {
            std::vector<double> f(Nx), d(Nx);
            #pragma omp for collapse(2)
            for (int k = 0; k < Nz; ++k)
            for (int j = 0; j < Ny; ++j)
            {
                for (int i = 0; i < Nx; ++i) f[i] = distSq(i, j, k);
                if (perX) EDT1D_Periodic(f, d);
                else      EDT1D_NonPeriodic(f, d);
                for (int i = 0; i < Nx; ++i) distSq(i, j, k) = d[i];
            }
        }
    }
    if (G.dNy && Ny > 1)
    {
        #pragma omp parallel
        {
            std::vector<double> f(Ny), d(Ny);
            #pragma omp for collapse(2)
            for (int k = 0; k < Nz; ++k)
            for (int i = 0; i < Nx; ++i)
            {
                for (int j = 0; j < Ny; ++j) f[j] = distSq(i, j, k);
                if (perY) EDT1D_Periodic(f, d);
                else      EDT1D_NonPeriodic(f, d);
                for (int j = 0; j < Ny; ++j) distSq(i, j, k) = d[j];
            }
        }
    }
    if (G.dNz && Nz > 1)
    {
        #pragma omp parallel
        {
            std::vector<double> f(Nz), d(Nz);
            #pragma omp for collapse(2)
            for (int j = 0; j < Ny; ++j)
            for (int i = 0; i < Nx; ++i)
            {
                for (int k = 0; k < Nz; ++k) f[k] = distSq(i, j, k);
                if (perZ) EDT1D_Periodic(f, d);
                else      EDT1D_NonPeriodic(f, d);
                for (int k = 0; k < Nz; ++k) distSq(i, j, k) = d[k];
            }
        }
    }

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, distSq, 0, )
    {
        distSq(i, j, k) = std::sqrt(std::max(0.0, distSq(i, j, k))) * G.dx;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    return distSq;
}

Storage3D<double, 0> SpatialStatisticsAnalyzer::ComputeLocalThickness(const Storage3D<double, 0>& edtField,
                                                                      const GridParameters& G,
                                                                      const BoundaryConditions* BC)
{
    // Hildebrand & Ruegsegger (1997) maximal inscribed sphere diameter
    // Keep ridge/local-maxima centers + sort descending by radius so each voxel gets stamped once by largest ball
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    Storage3D<double, 0> thick;
    thick.Allocate(G, 0);
    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, thick, 0, ) { thick(i, j, k) = 0.0; } OMP_PARALLEL_STORAGE_LOOP_END

    struct Ball { int i, j, k; double rCells; };
    std::vector<Ball> balls;

    auto getR = [&](int i, int j, int k) -> double
    {
        if (G.dNx) { if (perX) i = (i + Nx) % Nx; else if (i < 0 || i >= Nx) return 0.0; } else i = 0;
        if (G.dNy) { if (perY) j = (j + Ny) % Ny; else if (j < 0 || j >= Ny) return 0.0; } else j = 0;
        if (G.dNz) { if (perZ) k = (k + Nz) % Nz; else if (k < 0 || k >= Nz) return 0.0; } else k = 0;
        return edtField(i, j, k) / G.dx;
    };

    // Distance-ridge pruning: a voxel (i,j,k) with radius r cannot be a maximal ball center if
    // any face neighbor has radius >= r + 1.0 (because the neighbor's ball strictly contains ours!)
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        double r = edtField(i, j, k) / G.dx;
        if (r <= 0.0) continue;
        bool subsumed = false;
        if (G.dNx && (getR(i+1,j,k) >= r + 0.999 || getR(i-1,j,k) >= r + 0.999)) subsumed = true;
        if (!subsumed && G.dNy && (getR(i,j+1,k) >= r + 0.999 || getR(i,j-1,k) >= r + 0.999)) subsumed = true;
        if (!subsumed && G.dNz && (getR(i,j,k+1) >= r + 0.999 || getR(i,j,k-1) >= r + 0.999)) subsumed = true;
        if (!subsumed) balls.push_back({i, j, k, r});
    }

    std::sort(balls.begin(), balls.end(),
              [](const Ball& a, const Ball& b){ return a.rCells > b.rCells; });

    for (const auto& b : balls)
    {
        const double diam = 2.0 * b.rCells * G.dx;
        const int radInt = static_cast<int>(std::ceil(b.rCells));
        const double r2 = b.rCells * b.rCells;

        const int dzMin = G.dNz ? -radInt : 0, dzMax = G.dNz ? radInt : 0;
        const int dyMin = G.dNy ? -radInt : 0, dyMax = G.dNy ? radInt : 0;
        const int dxMin = G.dNx ? -radInt : 0, dxMax = G.dNx ? radInt : 0;

        for (int dz = dzMin; dz <= dzMax; ++dz)
        {
            int nk = b.k + dz;
            if (G.dNz) { if (perZ) nk = (nk % Nz + Nz) % Nz; else if (nk < 0 || nk >= Nz) continue; }
            for (int dy = dyMin; dy <= dyMax; ++dy)
            {
                if (dz*dz + dy*dy > r2) continue;
                int nj = b.j + dy;
                if (G.dNy) { if (perY) nj = (nj % Ny + Ny) % Ny; else if (nj < 0 || nj >= Ny) continue; }
                for (int dx = dxMin; dx <= dxMax; ++dx)
                {
                    if (dx*dx + dy*dy + dz*dz > r2) continue;
                    int ni = b.i + dx;
                    if (G.dNx) { if (perX) ni = (ni % Nx + Nx) % Nx; else if (ni < 0 || ni >= Nx) continue; }
                    if (edtField(ni, nj, nk) > 0.0 && diam > thick(ni, nj, nk))
                    {
                        thick(ni, nj, nk) = diam;
                    }
                }
            }
        }
    }

    return thick;
}

DistanceTransformStats SpatialStatisticsAnalyzer::ComputeDistanceStats(const PhaseField& Phase,
                                                                       size_t phaseIdx,
                                                                       const BoundaryConditions* BC,
                                                                       const MorphologySummary* morphology,
                                                                       double threshold,
                                                                       int numBins)
{
    DistanceTransformStats stats;
    stats.PhaseIndex = phaseIdx;
    const auto& G = Phase.Grid;
    const int dim = G.Active();

    Storage3D<int, 0> fgMask, bgMask;
    fgMask.Allocate(G, 0);
    bgMask.Allocate(G, 0);

    size_t fgCount = 0, bgCount = 0;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        double val = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == phaseIdx)
            {
                val += it->value;
            }
        }
        if (val >= threshold) { fgMask(i, j, k) = 1; bgMask(i, j, k) = 0; fgCount++; }
        else                  { fgMask(i, j, k) = 0; bgMask(i, j, k) = 1; bgCount++; }
    }
    STORAGE_LOOP_END

    if (fgCount > 0 && bgCount > 0)
    {
        // Inside phase: EDT & Local Thickness
        auto edtFg = ComputeExactEDT(fgMask, G, BC);
        auto thick = ComputeLocalThickness(edtFg, G, BC);
        std::vector<double> thickVals;
        thickVals.reserve(fgCount);
        STORAGE_LOOP_BEGIN(i, j, k, thick, 0)
        {
            if (fgMask(i, j, k) && thick(i, j, k) > 0.0) thickVals.push_back(thick(i, j, k));
        }
        STORAGE_LOOP_END
        stats.LocalThicknessStats = MicrostructureUtils::ComputeStats(thickVals);
        if (!thickVals.empty())
            stats.ThicknessHistogram = MicrostructureUtils::BuildHistogram1D(thickVals, numBins);

        // Matrix -> phase: Spherical Contact Distribution H_s(r)
        auto edtBg = ComputeExactEDT(bgMask, G, BC);
        std::vector<double> contactVals;
        contactVals.reserve(bgCount);
        STORAGE_LOOP_BEGIN(i, j, k, edtBg, 0)
        {
            if (bgMask(i, j, k)) contactVals.push_back(edtBg(i, j, k));
        }
        STORAGE_LOOP_END
        stats.SphericalContactStats = MicrostructureUtils::ComputeStats(contactVals);
        if (!contactVals.empty())
            stats.SphericalContactCDF = MicrostructureUtils::BuildHistogram1D(contactVals, numBins);
    }

    // Nearest-Neighbor Distance (NND), Edge-to-Edge Spacing, and Clark-Evans Index
    if (morphology)
    {
        std::vector<const GrainMorphologyRecord*> phaseGrains;
        for (const auto& gr : morphology->Grains)
        {
            if (gr.PhaseIndex == phaseIdx) phaseGrains.push_back(&gr);
        }

        const size_t nG = phaseGrains.size();
        if (nG >= 2)
        {
            std::vector<double> nndVals(nG, 0.0);
            std::vector<double> edgeVals(nG, 0.0);

            for (size_t a = 0; a < nG; ++a)
            {
                double minDist = std::numeric_limits<double>::max();
                double minEdge = std::numeric_limits<double>::max();
                for (size_t b = 0; b < nG; ++b)
                {
                    if (a == b) continue;
                    dVector3 dv = MicrostructureUtils::PeriodicVector(
                        phaseGrains[a]->Centroid, phaseGrains[b]->Centroid, G, BC);
                    double dist = dv.abs();
                    if (dist < minDist) minDist = dist;
                    double edge = std::max(0.0, dist - (phaseGrains[a]->EquivRadius + phaseGrains[b]->EquivRadius));
                    if (edge < minEdge) minEdge = edge;
                }
                nndVals[a]  = minDist;
                edgeVals[a] = minEdge;
            }

            stats.NearestNeighborStats   = MicrostructureUtils::ComputeStats(nndVals);
            stats.EdgeToEdgeSpacingStats = MicrostructureUtils::ComputeStats(edgeVals);

            // Clark-Evans spatial randomness index: R_CE = <r_NN> / <r_Poisson>
            const double rho = static_cast<double>(nG) / std::max(1.0e-30, G.TotalVolume());
            double rPoisson = 0.0;
            if (dim == 2)      rPoisson = 0.5 / std::sqrt(rho);
            else if (dim == 3) rPoisson = 0.553960278 / std::cbrt(rho); // Gamma(4/3) * (3/(4*pi))^(1/3)
            else               rPoisson = 0.5 / rho;

            if (rPoisson > 1.0e-30) stats.ClarkEvansIndex = stats.NearestNeighborStats.Mean / rPoisson;
        }
    }

    return stats;
}

RadialDistributionData SpatialStatisticsAnalyzer::ComputeCentroidRDF(const MorphologySummary& morphology,
                                                                     const GridParameters& G,
                                                                     const BoundaryConditions* BC,
                                                                     int numBins)
{
    RadialDistributionData rdf;
    const size_t nG = morphology.Grains.size();
    if (nG < 2) return rdf;

    const int dim = G.Active();
    double rMax = std::numeric_limits<double>::max();
    if (G.dNx) rMax = std::min(rMax, 0.5 * G.TotalNx * G.dx);
    if (G.dNy) rMax = std::min(rMax, 0.5 * G.TotalNy * G.dx);
    if (G.dNz) rMax = std::min(rMax, 0.5 * G.TotalNz * G.dx);
    if (rMax <= 0.0 || rMax == std::numeric_limits<double>::max()) return rdf;

    if (numBins < 4) numBins = 20;
    const double dr = rMax / static_cast<double>(numBins);
    std::vector<double> counts(numBins, 0.0);

    for (size_t a = 0; a < nG; ++a)
    for (size_t b = a + 1; b < nG; ++b)
    {
        dVector3 dv = MicrostructureUtils::PeriodicVector(
            morphology.Grains[a].Centroid, morphology.Grains[b].Centroid, G, BC);
        double r = dv.abs();
        if (r < rMax)
        {
            int bin = static_cast<int>(r / dr);
            if (bin >= 0 && bin < numBins) counts[bin] += 2.0; // both (a,b) and (b,a)
        }
    }

    const double rho = static_cast<double>(nG) / std::max(1.0e-30, G.TotalVolume());
    rdf.Radius.resize(numBins);
    rdf.g_r.resize(numBins, 0.0);

    for (int b = 0; b < numBins; ++b)
    {
        double r0 = b * dr;
        double r1 = (b + 1) * dr;
        double rc = 0.5 * (r0 + r1);
        rdf.Radius[b] = rc;

        double shellVol = 0.0;
        if (dim == 3)      shellVol = (4.0 / 3.0) * Pi * (r1*r1*r1 - r0*r0*r0);
        else if (dim == 2) shellVol = Pi * (r1*r1 - r0*r0);
        else               shellVol = 2.0 * dr;

        double expected = static_cast<double>(nG) * rho * shellVol;
        rdf.g_r[b] = (expected > 1.0e-30) ? (counts[b] / expected) : 0.0;
        if (rdf.g_r[b] > rdf.FirstPeakHeight)
        {
            rdf.FirstPeakHeight = rdf.g_r[b];
            rdf.FirstPeakRadius = rc;
        }
    }

    return rdf;
}

RVEHomogeneityData SpatialStatisticsAnalyzer::ComputeRVEHomogeneity(const PhaseField& Phase,
                                                                    size_t phaseIdx)
{
    RVEHomogeneityData rve;
    rve.PhaseIndex = phaseIdx;
    const auto& G = Phase.Grid;
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;

    // Build 3D prefix sum (integral image) of phase fraction in O(N)
    const size_t sx = static_cast<size_t>(Nx + 1);
    const size_t sy = static_cast<size_t>(Ny + 1);
    const size_t sz = static_cast<size_t>(Nz + 1);
    std::vector<double> ps(sx * sy * sz, 0.0);

    auto P = [&](int i, int j, int k) -> double&
    {
        return ps[(static_cast<size_t>(i) * sy + static_cast<size_t>(j)) * sz + static_cast<size_t>(k)];
    };

    for (int i = 1; i <= Nx; ++i)
    for (int j = 1; j <= Ny; ++j)
    for (int k = 1; k <= Nz; ++k)
    {
        double val = 0.0;
        for (auto it = Phase.Fields(i - 1, j - 1, k - 1).cbegin();
                  it != Phase.Fields(i - 1, j - 1, k - 1).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == phaseIdx)
            {
                val += it->value;
            }
        }
        P(i, j, k) = val
                   + P(i - 1, j, k) + P(i, j - 1, k) + P(i, j, k - 1)
                   - P(i - 1, j - 1, k) - P(i - 1, j, k - 1) - P(i, j - 1, k - 1)
                   + P(i - 1, j - 1, k - 1);
    }

    int minDim = std::numeric_limits<int>::max();
    if (G.dNx) minDim = std::min(minDim, Nx);
    if (G.dNy) minDim = std::min(minDim, Ny);
    if (G.dNz) minDim = std::min(minDim, Nz);
    if (minDim < 4 || minDim == std::numeric_limits<int>::max()) return rve;

    // Evaluate at sub-window scales: 1/8, 1/4, 3/8, 1/2 of minDim
    const std::vector<double> fracs = {0.125, 0.25, 0.375, 0.5};
    for (double fr : fracs)
    {
        int w = std::max(2, static_cast<int>(std::round(minDim * fr)));
        int wx = G.dNx ? std::min(w, Nx) : 1;
        int wy = G.dNy ? std::min(w, Ny) : 1;
        int wz = G.dNz ? std::min(w, Nz) : 1;
        int stride = std::max(1, w / 2);

        std::vector<double> samples;
        const double winCells = static_cast<double>(wx) * static_cast<double>(wy) * static_cast<double>(wz);
        for (int i = 0; i + wx <= Nx; i += stride)
        for (int j = 0; j + wy <= Ny; j += stride)
        for (int k = 0; k + wz <= Nz; k += stride)
        {
            double s = P(i + wx, j + wy, k + wz)
                     - P(i, j + wy, k + wz) - P(i + wx, j, k + wz) - P(i + wx, j + wy, k)
                     + P(i, j, k + wz) + P(i, j + wy, k) + P(i + wx, j, k)
                     - P(i, j, k);
            samples.push_back(s / winCells);
        }
        if (samples.size() < 2) continue;

        auto st = MicrostructureUtils::ComputeStats(samples);
        double relErr = (st.Mean > 1.0e-12) ? (1.96 * st.StdDev / st.Mean) : 0.0;
        rve.WindowSizes.push_back(w * G.dx);
        rve.MeanFraction.push_back(st.Mean);
        rve.StdFraction.push_back(st.StdDev);
        rve.RelError95.push_back(relErr);
    }

    if (!rve.RelError95.empty())
    {
        rve.IsRepresentative = (rve.RelError95.back() < 0.05);
    }
    return rve;
}

SpatialStatisticsSummary SpatialStatisticsAnalyzer::Analyze(const PhaseField& Phase,
                                                            const BoundaryConditions* BC,
                                                            const MorphologySummary* morphology,
                                                            const MicrostructureConfig& cfg)
{
    SpatialStatisticsSummary summary;
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);

    // For multiphase systems, compute S2, S(k), chords, EDT/thickness, RVE for each phase
    // (For single-phase polycrystals, phase fraction is identically 1, so only Centroid RDF is meaningful
    //  unless multiple phases exist.)
    if (nPhases >= 2)
    {
        for (size_t p = 0; p < nPhases; ++p)
        {
            summary.Correlations.push_back(ComputeTwoPointCorrelation(Phase, p, p));
            summary.StructureFactors.push_back(ComputeStructureFactor(Phase, p));
            summary.ChordLengths.push_back(ComputeChordLengthAndLinealPath(Phase, p, BC, cfg.InterfaceThreshold, cfg.HistogramBins));
            summary.DistanceStats.push_back(ComputeDistanceStats(Phase, p, BC, morphology, cfg.InterfaceThreshold, cfg.HistogramBins));
            summary.RVEAnalysis.push_back(ComputeRVEHomogeneity(Phase, p));
        }
        // Cross-correlation for (0, 1) when 2+ phases exist
        summary.Correlations.push_back(ComputeTwoPointCorrelation(Phase, 0, 1));
    }
    else if (morphology)
    {
        // Still compute grain centroid NND / Clark-Evans for single-phase polycrystals
        summary.DistanceStats.push_back(ComputeDistanceStats(Phase, 0, BC, morphology, cfg.InterfaceThreshold, cfg.HistogramBins));
    }

    if (morphology && morphology->Grains.size() >= 2)
    {
        summary.CentroidRDF = ComputeCentroidRDF(*morphology, Phase.Grid, BC, cfg.HistogramBins);
    }

    if (cfg.EnableMedialAxis && nPhases >= 2)
    {
        for (size_t p = 0; p < nPhases; ++p)
        {
            summary.MedialAxes.push_back(ComputeMedialAxis(Phase, p, BC, cfg.InterfaceThreshold));
        }
    }

    return summary;
}

namespace
{
// Exact 2D (8,4) simple-point criterion (Yokoi connectivity number C8 == 1, non-endpoint)
inline bool IsSimplePoint2D(const uint8_t ring[8])
{
    int fg = 0;
    for (int m = 0; m < 8; ++m) fg += ring[m];
    if (fg <= 1 || fg == 8) return false;
    // Must have at least one 4-neighbor background (indices 0, 2, 4, 6)
    if (ring[0] && ring[2] && ring[4] && ring[6]) return false;

    int c8 = 0;
    for (int k = 0; k < 4; ++k)
    {
        int i0 = 2 * k;
        int i1 = (2 * k + 1) & 7;
        int i2 = (2 * k + 2) & 7;
        if (!ring[i0] && (ring[i1] || ring[i2])) c8++;
    }
    return (c8 == 1);
}

// Exact 3D (26,6) Bertrand-Malandain (1994) simple-point criterion:
//   1. fg26Count > 1 (preserve 1D medial endpoints and isolated points)
//   2. bg6Count >= 1 (must be a 6-border point)
//   3. T_26(p) == 1 (foreground in N_26(p)\{p} is a single 26-connected component)
//   4. T_6(p) == 1  (background 6-neighbors of p lie in a single 6-connected component in N_18(p)\{p})
inline bool IsSimplePoint3D(const uint8_t nb[27])
{
    int fgCount = 0;
    int firstFg = -1;
    for (int idx = 0; idx < 27; ++idx)
    {
        if (idx == 13) continue;
        if (nb[idx]) { fgCount++; if (firstFg < 0) firstFg = idx; }
    }
    if (fgCount <= 1) return false; // endpoint or isolated voxel

    static const int nb6[6] = {4, 10, 12, 14, 16, 22}; // (0,0,-1),(0,-1,0),(-1,0,0),(+1,0,0),(0,+1,0),(0,0,+1)
    int bg6Count = 0;
    int firstBg6 = -1;
    for (int m = 0; m < 6; ++m)
    {
        if (!nb[nb6[m]]) { bg6Count++; if (firstBg6 < 0) firstBg6 = nb6[m]; }
    }
    if (bg6Count == 0) return false; // interior point

    // Check T_26 == 1 via small stack BFS over N_26 \ {13}
    uint8_t visFg[27] = {0};
    int stack[27];
    int top = 0;
    stack[top++] = firstFg;
    visFg[firstFg] = 1;
    int visitedFg = 0;
    while (top > 0)
    {
        int cur = stack[--top];
        visitedFg++;
        int cx = cur % 3;
        int cy = (cur / 3) % 3;
        int cz = cur / 9;
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            int nx = cx + dx, ny = cy + dy, nz = cz + dz;
            if (nx < 0 || nx > 2 || ny < 0 || ny > 2 || nz < 0 || nz > 2) continue;
            int nidx = nz * 9 + ny * 3 + nx;
            if (nidx != 13 && nb[nidx] && !visFg[nidx])
            {
                visFg[nidx] = 1;
                stack[top++] = nidx;
            }
        }
    }
    if (visitedFg != fgCount) return false;

    // Check T_6 == 1 via BFS over background voxels in N_18 \ {13}
    uint8_t visBg[27] = {0};
    top = 0;
    stack[top++] = firstBg6;
    visBg[firstBg6] = 1;
    int visitedBg6 = 0;
    while (top > 0)
    {
        int cur = stack[--top];
        int cx = cur % 3;
        int cy = (cur / 3) % 3;
        int cz = cur / 9;
        int manhattanToCenter = std::abs(cx - 1) + std::abs(cy - 1) + std::abs(cz - 1);
        if (manhattanToCenter == 1) visitedBg6++;

        static const int d6[6][3] = {{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
        for (int m = 0; m < 6; ++m)
        {
            int nx = cx + d6[m][0], ny = cy + d6[m][1], nz = cz + d6[m][2];
            if (nx < 0 || nx > 2 || ny < 0 || ny > 2 || nz < 0 || nz > 2) continue;
            int nidx = nz * 9 + ny * 3 + nx;
            if (nidx == 13) continue;
            int nm = std::abs(nx - 1) + std::abs(ny - 1) + std::abs(nz - 1);
            if (nm <= 2 && !nb[nidx] && !visBg[nidx])
            {
                visBg[nidx] = 1;
                stack[top++] = nidx;
            }
        }
    }
    return (visitedBg6 == bg6Count);
}
} // anonymous namespace

MedialAxisSummary SpatialStatisticsAnalyzer::ComputeMedialAxisFromMask(
    const Storage3D<int, 0>& mask,
    const Storage3D<double, 0>& edtField,
    const GridParameters& G,
    const BoundaryConditions* BC,
    size_t phaseIdx)
{
    MedialAxisSummary out;
    out.PhaseIndex = phaseIdx;

    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const int dim = G.Active();
    if (dim < 2 || Nx <= 0 || Ny <= 0 || Nz <= 0) return out;

    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx && Nx > 1;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy && Ny > 1;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz && Nz > 1;

    const size_t total = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
    auto lin = [&](int i, int j, int k) -> size_t
    {
        return (static_cast<size_t>(k) * static_cast<size_t>(Ny) + static_cast<size_t>(j))
               * static_cast<size_t>(Nx) + static_cast<size_t>(i);
    };
    auto unlin = [&](size_t id, int& i, int& j, int& k)
    {
        i = static_cast<int>(id % static_cast<size_t>(Nx));
        size_t rem = id / static_cast<size_t>(Nx);
        j = static_cast<int>(rem % static_cast<size_t>(Ny));
        k = static_cast<int>(rem / static_cast<size_t>(Ny));
    };

    auto wrapCoord = [](int c, int N, bool per, bool active) -> int
    {
        if (!active || N <= 1) return (c == 0) ? 0 : -1;
        if (c >= 0 && c < N) return c;
        if (per) return (c % N + N) % N;
        return -1;
    };

    std::vector<uint8_t> skel(total, 0);
    std::vector<double>  edt(total, 0.0);
    size_t fgInit = 0;
    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        if (mask(i, j, k) != 0)
        {
            size_t id = lin(i, j, k);
            skel[id] = 1;
            edt[id]  = edtField(i, j, k);
            fgInit++;
        }
    }
    if (fgInit == 0) return out;

    auto sampleSkel = [&](int i, int j, int k) -> uint8_t
    {
        int wi = wrapCoord(i, Nx, perX, G.dNx);
        int wj = wrapCoord(j, Ny, perY, G.dNy);
        int wk = wrapCoord(k, Nz, perZ, G.dNz);
        if (wi < 0 || wj < 0 || wk < 0) return 0;
        return skel[lin(wi, wj, wk)];
    };

    // Identify active 2D axes if dim == 2
    int ax0 = G.dNx ? 0 : 1;
    int ax1 = (ax0 == 0) ? (G.dNy ? 1 : 2) : 2;

    auto isSimple = [&](int i, int j, int k) -> bool
    {
        if (dim == 3)
        {
            uint8_t nb[27];
            for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
                nb[(dz + 1) * 9 + (dy + 1) * 3 + (dx + 1)] = sampleSkel(i + dx, j + dy, k + dz);
            }
            return IsSimplePoint3D(nb);
        }
        else
        {
            // Clockwise 8-ring in active 2D plane: E, NE, N, NW, W, SW, S, SE
            static const int d2[8][2] = {{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}};
            uint8_t ring[8];
            int base[3] = {i, j, k};
            for (int m = 0; m < 8; ++m)
            {
                int c[3] = {base[0], base[1], base[2]};
                c[ax0] += d2[m][0];
                c[ax1] += d2[m][1];
                ring[m] = sampleSkel(c[0], c[1], c[2]);
            }
            return IsSimplePoint2D(ring);
        }
    };

    // Distance-ordered homotopic thinning: peel smallest-EDT simple border voxels first
    // so the resulting 1-voxel medial skeleton stays geometrically centered.
    using QEntry = std::pair<double, size_t>;
    std::priority_queue<QEntry, std::vector<QEntry>, std::greater<QEntry>> pq;
    std::vector<uint8_t> inQueue(total, 0);

    for (int k = 0; k < Nz; ++k)
    for (int j = 0; j < Ny; ++j)
    for (int i = 0; i < Nx; ++i)
    {
        size_t id = lin(i, j, k);
        if (!skel[id]) continue;
        if (isSimple(i, j, k))
        {
            pq.push({edt[id], id});
            inQueue[id] = 1;
        }
    }

    while (!pq.empty())
    {
        size_t id = pq.top().second;
        pq.pop();
        inQueue[id] = 0;
        if (!skel[id]) continue;

        int i, j, k;
        unlin(id, i, j, k);
        if (!isSimple(i, j, k)) continue;

        skel[id] = 0;

        // Re-check 26-connected (3D) or 8-connected (2D) foreground neighbors
        const int dzMin = (dim == 3) ? -1 : 0, dzMax = (dim == 3) ? 1 : 0;
        const int dyMin = (G.dNy && Ny > 1) ? -1 : 0, dyMax = (G.dNy && Ny > 1) ? 1 : 0;
        const int dxMin = (G.dNx && Nx > 1) ? -1 : 0, dxMax = (G.dNx && Nx > 1) ? 1 : 0;
        for (int dz = dzMin; dz <= dzMax; ++dz)
        for (int dy = dyMin; dy <= dyMax; ++dy)
        for (int dx = dxMin; dx <= dxMax; ++dx)
        {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            int wi = wrapCoord(i + dx, Nx, perX, G.dNx);
            int wj = wrapCoord(j + dy, Ny, perY, G.dNy);
            int wk = wrapCoord(k + dz, Nz, perZ, G.dNz);
            if (wi < 0 || wj < 0 || wk < 0) continue;
            size_t nid = lin(wi, wj, wk);
            if (skel[nid] && !inQueue[nid])
            {
                pq.push({edt[nid], nid});
                inQueue[nid] = 1;
            }
        }
    }

    // Collect surviving skeleton voxels and build adjacency
    std::vector<size_t> skelVoxels;
    std::map<size_t, size_t> voxelToIdx;
    for (size_t id = 0; id < total; ++id)
    {
        if (skel[id])
        {
            voxelToIdx[id] = skelVoxels.size();
            skelVoxels.push_back(id);
        }
    }

    out.NumSkeletonVoxels = skelVoxels.size();
    if (skelVoxels.empty()) return out;
    out.Available = true;

    const size_t nSk = skelVoxels.size();
    std::vector<std::vector<size_t>> adj(nSk);
    const int dzMin = (G.dNz && Nz > 1) ? -1 : 0, dzMax = (G.dNz && Nz > 1) ? 1 : 0;
    const int dyMin = (G.dNy && Ny > 1) ? -1 : 0, dyMax = (G.dNy && Ny > 1) ? 1 : 0;
    const int dxMin = (G.dNx && Nx > 1) ? -1 : 0, dxMax = (G.dNx && Nx > 1) ? 1 : 0;

    for (size_t u = 0; u < nSk; ++u)
    {
        int i, j, k;
        unlin(skelVoxels[u], i, j, k);
        for (int dz = dzMin; dz <= dzMax; ++dz)
        for (int dy = dyMin; dy <= dyMax; ++dy)
        for (int dx = dxMin; dx <= dxMax; ++dx)
        {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            int wi = wrapCoord(i + dx, Nx, perX, G.dNx);
            int wj = wrapCoord(j + dy, Ny, perY, G.dNy);
            int wk = wrapCoord(k + dz, Nz, perZ, G.dNz);
            if (wi < 0 || wj < 0 || wk < 0) continue;
            auto it = voxelToIdx.find(lin(wi, wj, wk));
            if (it != voxelToIdx.end() && it->second != u)
            {
                adj[u].push_back(it->second);
            }
        }
    }

    auto voxelPos = [&](size_t skIdx) -> dVector3
    {
        int i, j, k;
        unlin(skelVoxels[skIdx], i, j, k);
        return {(i + G.OffsetX + 0.5) * G.dx,
                (j + G.OffsetY + 0.5) * G.dx,
                (k + G.OffsetZ + 0.5) * G.dx};
    };

    // Assign node IDs: cluster adjacent junction voxels (deg >= 3); each endpoint (deg <= 1) is a node.
    // Pure closed loops (all voxels deg == 2) get one synthetic node to trace the loop cleanly.
    std::vector<int> voxelNode(nSk, -1);
    for (size_t u = 0; u < nSk; ++u)
    {
        if (voxelNode[u] >= 0) continue;
        const size_t deg = adj[u].size();
        if (deg <= 1)
        {
            int nid = static_cast<int>(out.Nodes.size());
            voxelNode[u] = nid;
            SkeletonNode node;
            node.NodeID   = static_cast<size_t>(nid);
            node.Position = voxelPos(u);
            node.Radius   = edt[skelVoxels[u]];
            node.Degree   = static_cast<int>(deg);
            out.Nodes.push_back(node);
            out.NumEndpoints++;
        }
        else if (deg >= 3)
        {
            // BFS cluster of touching junction voxels
            int nid = static_cast<int>(out.Nodes.size());
            std::queue<size_t> q;
            q.push(u);
            voxelNode[u] = nid;
            size_t bestV = u;
            double bestR = edt[skelVoxels[u]];
            while (!q.empty())
            {
                size_t cur = q.front();
                q.pop();
                if (edt[skelVoxels[cur]] > bestR)
                {
                    bestR = edt[skelVoxels[cur]];
                    bestV = cur;
                }
                for (size_t nb : adj[cur])
                {
                    if (adj[nb].size() >= 3 && voxelNode[nb] < 0)
                    {
                        voxelNode[nb] = nid;
                        q.push(nb);
                    }
                }
            }
            SkeletonNode node;
            node.NodeID   = static_cast<size_t>(nid);
            node.Position = voxelPos(bestV);
            node.Radius   = bestR;
            node.Degree   = 0; // updated from traced edges below
            out.Nodes.push_back(node);
            out.NumJunctions++;
        }
    }

    // Handle pure closed-ring components (every voxel deg == 2 -> seed one node per ring)
    std::vector<uint8_t> ringVis(nSk, 0);
    for (size_t u = 0; u < nSk; ++u)
    {
        if (voxelNode[u] >= 0 || ringVis[u]) continue;
        bool touchesNode = false;
        std::queue<size_t> q;
        q.push(u);
        ringVis[u] = 1;
        size_t bestV = u;
        double bestR = edt[skelVoxels[u]];
        while (!q.empty())
        {
            size_t cur = q.front(); q.pop();
            if (edt[skelVoxels[cur]] > bestR) { bestR = edt[skelVoxels[cur]]; bestV = cur; }
            for (size_t nb : adj[cur])
            {
                if (voxelNode[nb] >= 0) { touchesNode = true; continue; }
                if (!ringVis[nb]) { ringVis[nb] = 1; q.push(nb); }
            }
        }
        if (!touchesNode)
        {
            int nid = static_cast<int>(out.Nodes.size());
            voxelNode[bestV] = nid;
            SkeletonNode node;
            node.NodeID   = static_cast<size_t>(nid);
            node.Position = voxelPos(bestV);
            node.Radius   = bestR;
            node.Degree   = 2;
            out.Nodes.push_back(node);
        }
    }

    // Trace all edges between nodes
    std::set<std::pair<size_t, size_t>> visitedSteps;
    std::vector<double> bodyRadii, throatRadii, edgeLengths, edgeTorts;

    for (size_t u = 0; u < nSk; ++u)
    {
        if (voxelNode[u] < 0) continue;
        const size_t nodeA = static_cast<size_t>(voxelNode[u]);

        for (size_t nb : adj[u])
        {
            if (voxelNode[nb] == static_cast<int>(nodeA)) continue; // internal junction edge
            auto stepKey = (u < nb) ? std::make_pair(u, nb) : std::make_pair(nb, u);
            if (visitedSteps.count(stepKey)) continue;

            SkeletonEdge edge;
            edge.EdgeID = out.Edges.size();
            edge.NodeA  = nodeA;

            std::vector<size_t> chain;
            chain.push_back(u);
            visitedSteps.insert(stepKey);

            size_t prev = u;
            size_t cur  = nb;
            while (voxelNode[cur] < 0)
            {
                chain.push_back(cur);
                size_t nextV = cur;
                for (size_t cand : adj[cur])
                {
                    if (cand == prev) continue;
                    nextV = cand;
                    break;
                }
                if (nextV == cur) break;
                auto sk = (cur < nextV) ? std::make_pair(cur, nextV) : std::make_pair(nextV, cur);
                if (visitedSteps.count(sk)) { chain.push_back(nextV); cur = nextV; break; }
                visitedSteps.insert(sk);
                prev = cur;
                cur  = nextV;
            }
            chain.push_back(cur);
            edge.NodeB = (voxelNode[cur] >= 0) ? static_cast<size_t>(voxelNode[cur]) : nodeA;

            // Measure physical path length, tortuosity, throat/body radii
            double pathLen = 0.0;
            double rMin = std::numeric_limits<double>::max();
            double rMax = 0.0;
            double rSum = 0.0;
            edge.PathPoints.reserve(chain.size());
            for (size_t m = 0; m < chain.size(); ++m)
            {
                dVector3 pos = voxelPos(chain[m]);
                edge.PathPoints.push_back(pos);
                double r = edt[skelVoxels[chain[m]]];
                if (r < rMin) rMin = r;
                if (r > rMax) rMax = r;
                rSum += r;
                if (m > 0)
                {
                    dVector3 d = MicrostructureUtils::PeriodicVector(
                        edge.PathPoints[m - 1], pos, G, BC);
                    pathLen += d.abs();
                }
            }
            dVector3 endVec = MicrostructureUtils::PeriodicVector(
                edge.PathPoints.front(), edge.PathPoints.back(), G, BC);
            double euclid = endVec.abs();

            edge.Length     = pathLen;
            edge.Tortuosity = (euclid > 1.0e-15) ? std::max(1.0, pathLen / euclid) : 1.0;
            edge.MinRadius  = (rMin < std::numeric_limits<double>::max()) ? rMin : 0.0;
            edge.MaxRadius  = rMax;
            edge.MeanRadius = chain.empty() ? 0.0 : (rSum / static_cast<double>(chain.size()));

            out.TotalSkeletonLength += pathLen;
            throatRadii.push_back(edge.MinRadius);
            edgeLengths.push_back(edge.Length);
            edgeTorts.push_back(edge.Tortuosity);

            out.Edges.push_back(std::move(edge));
        }
    }

    // Update node degrees from traced edges and compute Strahler branch orders
    std::vector<std::vector<size_t>> nodeEdges(out.Nodes.size());
    for (size_t e = 0; e < out.Edges.size(); ++e)
    {
        nodeEdges[out.Edges[e].NodeA].push_back(e);
        if (out.Edges[e].NodeB != out.Edges[e].NodeA)
            nodeEdges[out.Edges[e].NodeB].push_back(e);
    }

    double sumDeg = 0.0;
    for (size_t n = 0; n < out.Nodes.size(); ++n)
    {
        out.Nodes[n].Degree = static_cast<int>(nodeEdges[n].size());
        sumDeg += static_cast<double>(out.Nodes[n].Degree);
        bodyRadii.push_back(out.Nodes[n].Radius);
    }

    // Simple Strahler branch ordering starting from endpoints (degree == 1 -> order 1)
    std::vector<int> edgeOrder(out.Edges.size(), 0);
    std::queue<size_t> bq;
    for (size_t n = 0; n < out.Nodes.size(); ++n)
    {
        if (out.Nodes[n].Degree == 1 && !nodeEdges[n].empty())
        {
            size_t e = nodeEdges[n][0];
            edgeOrder[e] = 1;
            bq.push(out.Edges[e].NodeA == n ? out.Edges[e].NodeB : out.Edges[e].NodeA);
        }
    }
    while (!bq.empty())
    {
        size_t n = bq.front(); bq.pop();
        int maxOrd = 0, countMax = 0, unlabelled = 0;
        size_t lastUnlabelled = 0;
        for (size_t e : nodeEdges[n])
        {
            if (edgeOrder[e] == 0) { unlabelled++; lastUnlabelled = e; }
            else if (edgeOrder[e] > maxOrd) { maxOrd = edgeOrder[e]; countMax = 1; }
            else if (edgeOrder[e] == maxOrd) { countMax++; }
        }
        if (unlabelled == 1 && maxOrd > 0)
        {
            edgeOrder[lastUnlabelled] = (countMax >= 2) ? (maxOrd + 1) : maxOrd;
            size_t nextN = (out.Edges[lastUnlabelled].NodeA == n)
                         ? out.Edges[lastUnlabelled].NodeB : out.Edges[lastUnlabelled].NodeA;
            bq.push(nextN);
        }
    }
    for (size_t e = 0; e < out.Edges.size(); ++e)
    {
        out.Edges[e].BranchOrder = (edgeOrder[e] > 0) ? edgeOrder[e] : 1;
    }

    out.NumEdges = out.Edges.size();
    const double domVol = G.TotalVolume();
    out.SpecificSkeletonLength = (domVol > 0.0) ? (out.TotalSkeletonLength / domVol) : 0.0;
    out.MeanCoordination = out.Nodes.empty() ? 0.0 : (sumDeg / static_cast<double>(out.Nodes.size()));

    if (!bodyRadii.empty())   out.BodyRadiusStats     = MicrostructureUtils::ComputeStats(bodyRadii);
    if (!throatRadii.empty()) out.ThroatRadiusStats   = MicrostructureUtils::ComputeStats(throatRadii);
    if (!edgeLengths.empty()) out.EdgeLengthStats     = MicrostructureUtils::ComputeStats(edgeLengths);
    if (!edgeTorts.empty())   out.EdgeTortuosityStats = MicrostructureUtils::ComputeStats(edgeTorts);

    return out;
}

MedialAxisSummary SpatialStatisticsAnalyzer::ComputeMedialAxis(const PhaseField& Phase,
                                                               size_t phaseIdx,
                                                               const BoundaryConditions* BC,
                                                               double threshold)
{
    const auto& G = Phase.Grid;
    Storage3D<int, 0> mask;
    mask.Allocate(G, 0);
    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        double val = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == phaseIdx)
            {
                val += it->value;
            }
        }
        mask(i, j, k) = (val >= threshold) ? 1 : 0;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    Storage3D<double, 0> edt = ComputeExactEDT(mask, G, BC);
    return ComputeMedialAxisFromMask(mask, edt, G, BC, phaseIdx);
}

} // namespace openphase
