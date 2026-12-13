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

#include "Tools/Microstructure/HomogenizationAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <fftw3.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace openphase
{

namespace
{

inline double FreqWaveNumber(int idx, int N)
{
    if (N <= 1) return 0.0;
    const int k = (idx <= N / 2) ? idx : (idx - N);
    return (2.0 * Pi * static_cast<double>(k)) / static_cast<double>(N);
}

// Local-slab FFTW3 helpers (with MPI distributed support when MPI_PARALLEL is active)
struct FFT3DContext
{
    int TotalNx = 1;
    int TotalNy = 1;
    int TotalNz = 1;
    int LocalNx = 1;
    int OffsetX = 0;
    size_t LocalRealSize = 1;
    size_t LocalCplxSize = 1;
    double InvTotalN     = 1.0;

    double*       rBuf = nullptr;
    fftw_complex* cBuf = nullptr;
    fftw_plan     pFwd = nullptr;
    fftw_plan     pInv = nullptr;
    bool          UseMPI = false;

    void Init(const GridParameters& G)
    {
        TotalNx = std::max(1, G.TotalNx);
        TotalNy = std::max(1, G.TotalNy);
        TotalNz = std::max(1, G.TotalNz);
        LocalNx = std::max(1, G.Nx);
        OffsetX = G.OffsetX;
        InvTotalN = 1.0 / (static_cast<double>(TotalNx)
                         * static_cast<double>(TotalNy)
                         * static_cast<double>(TotalNz));

#ifdef MPI_PARALLEL
        if (MPI_SIZE > 1 && !MPI_3D_DECOMPOSITION && G.Ny == G.TotalNy && G.Nz == G.TotalNz)
        {
            op_fftw_mpi_init();
            ptrdiff_t local_n0 = 0, local_0_start = 0;
            ptrdiff_t allocLocal = op_fftw_mpi_local_size_3d(
                TotalNx, TotalNy, TotalNz / 2 + 1,
                OP_MPI_COMM_WORLD, &local_n0, &local_0_start);
            if (static_cast<int>(local_n0) == LocalNx && static_cast<int>(local_0_start) == OffsetX)
            {
                UseMPI = true;
                LocalCplxSize = static_cast<size_t>(std::max<ptrdiff_t>(1, allocLocal));
                LocalRealSize = 2 * LocalCplxSize;
                rBuf = fftw_alloc_real(LocalRealSize);
                cBuf = fftw_alloc_complex(LocalCplxSize);
                pFwd = op_fftw_mpi_plan_dft_r2c_3d(TotalNx, TotalNy, TotalNz, rBuf, cBuf,
                                                   OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
                pInv = op_fftw_mpi_plan_dft_c2r_3d(TotalNx, TotalNy, TotalNz, cBuf, rBuf,
                                                   OP_MPI_COMM_WORLD, FFTW_ESTIMATE);
                return;
            }
        }
#endif
        UseMPI = false;
        LocalNx = std::max(1, G.Nx);
        TotalNx = LocalNx;
        TotalNy = std::max(1, G.Ny);
        TotalNz = std::max(1, G.Nz);
        OffsetX = 0;
        InvTotalN = 1.0 / (static_cast<double>(TotalNx)
                         * static_cast<double>(TotalNy)
                         * static_cast<double>(TotalNz));
        LocalRealSize = static_cast<size_t>(TotalNx) * TotalNy * TotalNz;
        LocalCplxSize = static_cast<size_t>(TotalNx) * TotalNy * (TotalNz / 2 + 1);
        rBuf = fftw_alloc_real(LocalRealSize);
        cBuf = fftw_alloc_complex(LocalCplxSize);
        pFwd = nullptr;
        pInv = nullptr;
    }

    inline void ExecFwd()
    {
        if (UseMPI && pFwd) fftw_execute(pFwd);
        else MicrostructureUtils::ExecuteCachedFFT3D_R2C(TotalNx, TotalNy, TotalNz, rBuf, cBuf);
    }

    inline void ExecInv()
    {
        if (UseMPI && pInv) fftw_execute(pInv);
        else MicrostructureUtils::ExecuteCachedFFT3D_C2R(TotalNx, TotalNy, TotalNz, cBuf, rBuf);
    }

    inline size_t RealIndex(int i, int j, int k) const
    {
        if (UseMPI)
        {
            const size_t padZ = static_cast<size_t>(2 * (TotalNz / 2 + 1));
            return (static_cast<size_t>(i) * TotalNy + j) * padZ + k;
        }
        return (static_cast<size_t>(i) * TotalNy + j) * TotalNz + k;
    }

    inline size_t CplxIndex(int i, int j, int k) const
    {
        const size_t nkz = static_cast<size_t>(TotalNz / 2 + 1);
        return (static_cast<size_t>(i) * TotalNy + j) * nkz + k;
    }

    void Destroy()
    {
        if (pFwd) fftw_destroy_plan(pFwd);
        if (pInv) fftw_destroy_plan(pInv);
        if (rBuf) fftw_free(rBuf);
        if (cBuf) fftw_free(cBuf);
        pFwd = pInv = nullptr;
        rBuf = nullptr;
        cBuf = nullptr;
    }

    ~FFT3DContext() { Destroy(); }
};

} // anonymous namespace

EffectiveConductivityResult HomogenizationAnalyzer::ComputeEffectiveConductivity(
    const PhaseField& Phase,
    const std::vector<double>& phaseConductivities,
    int maxIter,
    double tol)
{
    EffectiveConductivityResult res;
    const auto& G = Phase.Grid;
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    if (phaseConductivities.empty()) return res;

    // Build local scalar conductivity field k(x) = sum_p phi_p(x) * k_p
    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const size_t nLocal = static_cast<size_t>(Nx) * Ny * Nz;
    if (nLocal == 0) return res;

    std::vector<double> kField(nLocal, 0.0);
    std::vector<double> phaseVolFrac(nPhases, 0.0);
    double kMin = std::numeric_limits<double>::max();
    double kMax = 0.0;
    double arithSum = 0.0;
    double harmSum  = 0.0;

    auto flatIdx = [&](int i, int j, int k) -> size_t
    {
        return (static_cast<size_t>(i) * Ny + j) * Nz + k;
    };

    #pragma omp parallel for collapse(3) reduction(+:arithSum, harmSum) reduction(min:kMin) reduction(max:kMax)
    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        double kv = 0.0;
        double wsum = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size())
            {
                size_t p = Phase.FieldsProperties[it->index].Phase;
                double kp = (p < phaseConductivities.size()) ? phaseConductivities[p] : phaseConductivities.back();
                kv   += it->value * kp;
                wsum += it->value;
            }
        }
        if (wsum > 1.0e-12) kv /= wsum;
        else kv = phaseConductivities[0];
        kv = std::max(kv, 1.0e-15);

        kField[flatIdx(i, j, k)] = kv;
        if (kv < kMin) kMin = kv;
        if (kv > kMax) kMax = kv;
        arithSum += kv;
        harmSum  += 1.0 / kv;
    }

    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size())
            {
                size_t p = Phase.FieldsProperties[it->index].Phase;
                if (p < nPhases) phaseVolFrac[p] += it->value;
            }
        }
    }

    double totalCells = static_cast<double>(nLocal);
    totalCells = MicrostructureUtils::MPIAllReduceSum(totalCells);
    arithSum   = MicrostructureUtils::MPIAllReduceSum(arithSum);
    harmSum    = MicrostructureUtils::MPIAllReduceSum(harmSum);
    kMin       = MicrostructureUtils::MPIAllReduceMin(kMin);
    kMax       = MicrostructureUtils::MPIAllReduceMax(kMax);
    MicrostructureUtils::MPIAllReduceSumVector(phaseVolFrac);
    for (double& f : phaseVolFrac) f /= std::max(1.0, totalCells);

    res.WienerUpper = arithSum / std::max(1.0, totalCells);
    res.WienerLower = std::max(1.0, totalCells) / std::max(1.0e-30, harmSum);

    // Hashin-Shtrikman bounds for d-dimensional multiphase composite
    const double d = static_cast<double>(std::max(1, G.Active()));
    auto hsBound = [&](double kRef) -> double
    {
        double denomSum = 0.0;
        for (size_t p = 0; p < nPhases; ++p)
        {
            if (phaseVolFrac[p] <= 0.0) continue;
            double kp = (p < phaseConductivities.size()) ? phaseConductivities[p] : phaseConductivities.back();
            denomSum += phaseVolFrac[p] / (kp + (d - 1.0) * kRef);
        }
        if (denomSum <= 1.0e-30) return kRef;
        return (1.0 / denomSum) - (d - 1.0) * kRef;
    };
    res.HashinShtrikmanLower = hsBound(kMin);
    res.HashinShtrikmanUpper = hsBound(kMax);

    FFT3DContext fft;
    fft.Init(G);
    const int nkz = fft.TotalNz / 2 + 1;

    // Exact Fourier curl-free orthogonal projector P:
    //   P(v)_hat(xi) = xi * (xi . v_hat(xi)) / |xi|^2   for xi != 0,  and 0 for xi == 0.
    std::vector<std::array<double, 2>> vHat[3];
    for (int c = 0; c < 3; ++c) vHat[c].resize(fft.LocalCplxSize);

    auto applyProjector = [&](const std::vector<double> in[3], std::vector<double> out[3])
    {
        // Forward FFT of each active component
        for (int c = 0; c < 3; ++c)
        {
            std::fill(fft.rBuf, fft.rBuf + fft.LocalRealSize, 0.0);
            #pragma omp parallel for collapse(3)
            for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j)
            for (int k = 0; k < Nz; ++k)
            {
                fft.rBuf[fft.RealIndex(i, j, k)] = in[c][flatIdx(i, j, k)];
            }
            fft.ExecFwd();
            std::memcpy(vHat[c].data(), fft.cBuf, fft.LocalCplxSize * sizeof(fftw_complex));
        }

        // Project in Fourier space
        #pragma omp parallel for collapse(3)
        for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j)
        for (int k = 0; k < nkz; ++k)
        {
            const int gx = i + fft.OffsetX;
            const double kx = G.dNx ? FreqWaveNumber(gx, fft.TotalNx) : 0.0;
            const double ky = G.dNy ? FreqWaveNumber(j,  fft.TotalNy) : 0.0;
            const double kz = G.dNz ? FreqWaveNumber(k,  fft.TotalNz) : 0.0;
            const double k2 = kx * kx + ky * ky + kz * kz;
            const size_t cid = fft.CplxIndex(i, j, k);

            if (k2 <= 1.0e-30)
            {
                for (int c = 0; c < 3; ++c) { vHat[c][cid][0] = 0.0; vHat[c][cid][1] = 0.0; }
                continue;
            }

            const double dotRe = kx * vHat[0][cid][0] + ky * vHat[1][cid][0] + kz * vHat[2][cid][0];
            const double dotIm = kx * vHat[0][cid][1] + ky * vHat[1][cid][1] + kz * vHat[2][cid][1];
            const double invK2 = 1.0 / k2;

            vHat[0][cid][0] = kx * dotRe * invK2; vHat[0][cid][1] = kx * dotIm * invK2;
            vHat[1][cid][0] = ky * dotRe * invK2; vHat[1][cid][1] = ky * dotIm * invK2;
            vHat[2][cid][0] = kz * dotRe * invK2; vHat[2][cid][1] = kz * dotIm * invK2;
        }

        // Inverse FFT back to real space
        for (int c = 0; c < 3; ++c)
        {
            std::memcpy(fft.cBuf, vHat[c].data(), fft.LocalCplxSize * sizeof(fftw_complex));
            fft.ExecInv();
            #pragma omp parallel for collapse(3)
            for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j)
            for (int k = 0; k < Nz; ++k)
            {
                out[c][flatIdx(i, j, k)] = fft.rBuf[fft.RealIndex(i, j, k)] * fft.InvTotalN;
            }
        }
    };

    auto dotVec = [&](const std::vector<double> a[3], const std::vector<double> b[3]) -> double
    {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s)
        for (size_t idx = 0; idx < nLocal; ++idx)
        {
            s += a[0][idx] * b[0][idx] + a[1][idx] * b[1][idx] + a[2][idx] * b[2][idx];
        }
        return MicrostructureUtils::MPIAllReduceSum(s);
    };

    const bool activeAxis[3] = {G.dNx != 0, G.dNy != 0, G.dNz != 0};
    int totalIters = 0;
    double worstRes = 0.0;

    std::vector<double> eTilde[3], r[3], p[3], q[3], tmp[3];
    for (int c = 0; c < 3; ++c)
    {
        eTilde[c].resize(nLocal);
        r[c].resize(nLocal);
        p[c].resize(nLocal);
        q[c].resize(nLocal);
        tmp[c].resize(nLocal);
    }

    for (int dir = 0; dir < 3; ++dir)
    {
        if (!activeAxis[dir])
        {
            // Inactive axis in 2D/1D: parallel arithmetic conductivity
            res.EffectiveTensor(dir, dir) = res.WienerUpper;
            continue;
        }

        // RHS: b = -P(k * e_bar)
        for (int c = 0; c < 3; ++c)
        {
            std::fill(eTilde[c].begin(), eTilde[c].end(), 0.0);
            if (c == dir)
            {
                #pragma omp parallel for
                for (size_t idx = 0; idx < nLocal; ++idx) tmp[c][idx] = -kField[idx];
            }
            else
            {
                std::fill(tmp[c].begin(), tmp[c].end(), 0.0);
            }
        }
        applyProjector(tmp, r);
        for (int c = 0; c < 3; ++c) p[c] = r[c];

        double rho0 = dotVec(r, r);
        double rho  = rho0;
        double relRes = 0.0;
        int iter = 0;

        if (rho0 > 1.0e-30)
        {
            const double normB = std::sqrt(rho0);
            for (iter = 1; iter <= maxIter; ++iter)
            {
                for (int c = 0; c < 3; ++c)
                {
                    #pragma omp parallel for
                    for (size_t idx = 0; idx < nLocal; ++idx) tmp[c][idx] = kField[idx] * p[c][idx];
                }
                applyProjector(tmp, q);

                double pq = dotVec(p, q);
                if (pq <= 1.0e-30) break;
                double alpha = rho / pq;

                for (int c = 0; c < 3; ++c)
                {
                    #pragma omp parallel for
                    for (size_t idx = 0; idx < nLocal; ++idx)
                    {
                        eTilde[c][idx] += alpha * p[c][idx];
                        r[c][idx]      -= alpha * q[c][idx];
                    }
                }
                double rhoNew = dotVec(r, r);
                relRes = std::sqrt(std::max(0.0, rhoNew)) / normB;
                if (relRes < tol) break;

                double beta = rhoNew / std::max(1.0e-30, rho);
                for (int c = 0; c < 3; ++c)
                {
                    #pragma omp parallel for
                    for (size_t idx = 0; idx < nLocal; ++idx)
                    {
                        p[c][idx] = r[c][idx] + beta * p[c][idx];
                    }
                }
                rho = rhoNew;
            }
        }

        totalIters = std::max(totalIters, iter);
        worstRes   = std::max(worstRes, relRes);

        // Effective flux <k * (e_bar + e_tilde)>
        for (int c = 0; c < 3; ++c)
        {
            double qSum = 0.0;
            const double eBarC = (c == dir) ? 1.0 : 0.0;
            #pragma omp parallel for reduction(+:qSum)
            for (size_t idx = 0; idx < nLocal; ++idx)
            {
                qSum += kField[idx] * (eBarC + eTilde[c][idx]);
            }
            qSum = MicrostructureUtils::MPIAllReduceSum(qSum);
            res.EffectiveTensor(c, dir) = qSum / std::max(1.0, totalCells);
        }
    }

    // Symmetrize effective tensor
    dMatrix3x3 Ksym = (res.EffectiveTensor + res.EffectiveTensor.transposed()) * 0.5;
    res.EffectiveTensor = Ksym;

    double traceActive = 0.0;
    int nActive = 0;
    for (int a = 0; a < 3; ++a)
    {
        if (activeAxis[a]) { traceActive += Ksym(a, a); nActive++; }
    }
    res.IsotropicAverage = (nActive > 0) ? (traceActive / static_cast<double>(nActive)) : res.WienerUpper;

    dVector3 eigVals;
    dMatrix3x3 eigVecs;
    MicrostructureUtils::SymmetricEigen3x3(Ksym, eigVals, eigVecs);
    const double eigMin = (nActive == 3) ? eigVals[2] : (nActive == 2 ? eigVals[1] : eigVals[0]);
    res.AnisotropyRatio = (eigMin > 1.0e-15) ? (eigVals[0] / eigMin) : 1.0;

    res.Iterations      = totalIters;
    res.FinalResidual   = worstRes;
    const double epsB   = 1.0e-4 * std::max(1.0, res.WienerUpper);
    res.BoundsSatisfied = (res.IsotropicAverage >= res.WienerLower - epsB &&
                           res.IsotropicAverage <= res.WienerUpper + epsB);
    res.Available       = true;
    return res;
}

EffectiveElasticityResult HomogenizationAnalyzer::ComputeEffectiveElasticity(
    const PhaseField& Phase,
    const std::vector<double>& phaseBulkModuli,
    const std::vector<double>& phaseShearModuli,
    int maxIter,
    double tol)
{
    EffectiveElasticityResult res;
    const auto& G = Phase.Grid;
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    if (phaseBulkModuli.empty() || phaseShearModuli.empty()) return res;

    const int Nx = G.Nx, Ny = G.Ny, Nz = G.Nz;
    const size_t nLocal = static_cast<size_t>(Nx) * Ny * Nz;
    if (nLocal == 0) return res;

    std::vector<double> lamField(nLocal, 0.0);
    std::vector<double> muField (nLocal, 0.0);
    std::vector<double> phaseVolFrac(nPhases, 0.0);

    double Kmin = std::numeric_limits<double>::max(), Kmax = 0.0;
    double Gmin = std::numeric_limits<double>::max(), Gmax = 0.0;
    double vK = 0.0, rK = 0.0, vG = 0.0, rG = 0.0;

    auto flatIdx = [&](int i, int j, int k) -> size_t
    {
        return (static_cast<size_t>(i) * Ny + j) * Nz + k;
    };

    #pragma omp parallel for collapse(3) reduction(+:vK, rK, vG, rG) reduction(min:Kmin, Gmin) reduction(max:Kmax, Gmax)
    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        double Kv = 0.0, Gv = 0.0, wsum = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size())
            {
                size_t p = Phase.FieldsProperties[it->index].Phase;
                double Kp = (p < phaseBulkModuli.size())  ? phaseBulkModuli[p]  : phaseBulkModuli.back();
                double Gp = (p < phaseShearModuli.size()) ? phaseShearModuli[p] : phaseShearModuli.back();
                Kv   += it->value * Kp;
                Gv   += it->value * Gp;
                wsum += it->value;
            }
        }
        if (wsum > 1.0e-12) { Kv /= wsum; Gv /= wsum; }
        else { Kv = phaseBulkModuli[0]; Gv = phaseShearModuli[0]; }
        Kv = std::max(Kv, 1.0);
        Gv = std::max(Gv, 1.0);

        size_t id = flatIdx(i, j, k);
        lamField[id] = Kv - (2.0 / 3.0) * Gv;
        muField[id]  = Gv;

        if (Kv < Kmin) Kmin = Kv;
        if (Kv > Kmax) Kmax = Kv;
        if (Gv < Gmin) Gmin = Gv;
        if (Gv > Gmax) Gmax = Gv;
        vK += Kv; rK += 1.0 / Kv;
        vG += Gv; rG += 1.0 / Gv;
    }

    for (int i = 0; i < Nx; ++i)
    for (int j = 0; j < Ny; ++j)
    for (int k = 0; k < Nz; ++k)
    {
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size())
            {
                size_t p = Phase.FieldsProperties[it->index].Phase;
                if (p < nPhases) phaseVolFrac[p] += it->value;
            }
        }
    }

    double totalCells = MicrostructureUtils::MPIAllReduceSum(static_cast<double>(nLocal));
    vK   = MicrostructureUtils::MPIAllReduceSum(vK);
    rK   = MicrostructureUtils::MPIAllReduceSum(rK);
    vG   = MicrostructureUtils::MPIAllReduceSum(vG);
    rG   = MicrostructureUtils::MPIAllReduceSum(rG);
    Kmin = MicrostructureUtils::MPIAllReduceMin(Kmin);
    Kmax = MicrostructureUtils::MPIAllReduceMax(Kmax);
    Gmin = MicrostructureUtils::MPIAllReduceMin(Gmin);
    Gmax = MicrostructureUtils::MPIAllReduceMax(Gmax);
    MicrostructureUtils::MPIAllReduceSumVector(phaseVolFrac);
    for (double& f : phaseVolFrac) f /= std::max(1.0, totalCells);

    res.VoigtBulk  = vK / std::max(1.0, totalCells);
    res.ReussBulk  = std::max(1.0, totalCells) / std::max(1.0e-30, rK);
    res.VoigtShear = vG / std::max(1.0, totalCells);
    res.ReussShear = std::max(1.0, totalCells) / std::max(1.0e-30, rG);

    // 3D Hashin-Shtrikman multiphase bounds for Bulk & Shear moduli
    auto hsBulk = [&](double Gref) -> double
    {
        double a = (4.0 / 3.0) * Gref;
        double s = 0.0;
        for (size_t p = 0; p < nPhases; ++p)
        {
            if (phaseVolFrac[p] <= 0.0) continue;
            double Kp = (p < phaseBulkModuli.size()) ? phaseBulkModuli[p] : phaseBulkModuli.back();
            s += phaseVolFrac[p] / (Kp + a);
        }
        return (s > 1.0e-30) ? (1.0 / s - a) : res.ReussBulk;
    };
    auto hsShear = [&](double Kref, double Gref) -> double
    {
        double zeta = (Gref / 6.0) * (9.0 * Kref + 8.0 * Gref) / std::max(1.0, Kref + 2.0 * Gref);
        double s = 0.0;
        for (size_t p = 0; p < nPhases; ++p)
        {
            if (phaseVolFrac[p] <= 0.0) continue;
            double Gp = (p < phaseShearModuli.size()) ? phaseShearModuli[p] : phaseShearModuli.back();
            s += phaseVolFrac[p] / (Gp + zeta);
        }
        return (s > 1.0e-30) ? (1.0 / s - zeta) : res.ReussShear;
    };
    res.HSBulkLower  = hsBulk(Gmin);
    res.HSBulkUpper  = hsBulk(Gmax);
    res.HSShearLower = hsShear(Kmin, Gmin);
    res.HSShearUpper = hsShear(Kmax, Gmax);

    // Mandel 6-component stress-strain representation:
    //   [0]=11, [1]=22, [2]=33, [3]=sqrt(2)*23, [4]=sqrt(2)*13, [5]=sqrt(2)*12
    const double SQ2 = std::sqrt(2.0);
    const double INV_SQ2 = 1.0 / SQ2;

    FFT3DContext fft;
    fft.Init(G);
    const int nkz = fft.TotalNz / 2 + 1;

    std::vector<std::array<double, 2>> tHat[6];
    for (int c = 0; c < 6; ++c) tHat[c].resize(fft.LocalCplxSize);

    // Apply local isotropic elasticity C(x) : eps -> sig (in Mandel notation)
    auto applyC = [&](const std::vector<double> eps[6], std::vector<double> sig[6])
    {
        #pragma omp parallel for
        for (size_t id = 0; id < nLocal; ++id)
        {
            const double lam = lamField[id];
            const double twoMu = 2.0 * muField[id];
            const double tr  = eps[0][id] + eps[1][id] + eps[2][id];
            sig[0][id] = lam * tr + twoMu * eps[0][id];
            sig[1][id] = lam * tr + twoMu * eps[1][id];
            sig[2][id] = lam * tr + twoMu * eps[2][id];
            sig[3][id] = twoMu * eps[3][id];
            sig[4][id] = twoMu * eps[4][id];
            sig[5][id] = twoMu * eps[5][id];
        }
    };

    // Exact orthogonal Euclidean projector P_compat onto compatible zero-mean symmetric strains:
    //   In Fourier space (xi != 0, n = xi/|xi|):
    //     f_i = tau_ij n_j
    //     u_i = 2*f_i - (f.n)*n_i
    //     P(tau)_ij = 0.5*(u_i n_j + u_j n_i)
    auto applyCompatProjector = [&](const std::vector<double> in[6], std::vector<double> out[6])
    {
        for (int c = 0; c < 6; ++c)
        {
            std::fill(fft.rBuf, fft.rBuf + fft.LocalRealSize, 0.0);
            #pragma omp parallel for collapse(3)
            for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j)
            for (int k = 0; k < Nz; ++k)
            {
                fft.rBuf[fft.RealIndex(i, j, k)] = in[c][flatIdx(i, j, k)];
            }
            fft.ExecFwd();
            std::memcpy(tHat[c].data(), fft.cBuf, fft.LocalCplxSize * sizeof(fftw_complex));
        }

        #pragma omp parallel for collapse(3)
        for (int i = 0; i < Nx; ++i)
        for (int j = 0; j < Ny; ++j)
        for (int k = 0; k < nkz; ++k)
        {
            const int gx = i + fft.OffsetX;
            const double kx = G.dNx ? FreqWaveNumber(gx, fft.TotalNx) : 0.0;
            const double ky = G.dNy ? FreqWaveNumber(j,  fft.TotalNy) : 0.0;
            const double kz = G.dNz ? FreqWaveNumber(k,  fft.TotalNz) : 0.0;
            const double k2 = kx * kx + ky * ky + kz * kz;
            const size_t cid = fft.CplxIndex(i, j, k);

            if (k2 <= 1.0e-30)
            {
                for (int c = 0; c < 6; ++c) { tHat[c][cid][0] = 0.0; tHat[c][cid][1] = 0.0; }
                continue;
            }
            const double invK = 1.0 / std::sqrt(k2);
            const double nx = kx * invK, ny = ky * invK, nz = kz * invK;

            for (int part = 0; part < 2; ++part) // 0=Re, 1=Im
            {
                const double t00 = tHat[0][cid][part];
                const double t11 = tHat[1][cid][part];
                const double t22 = tHat[2][cid][part];
                const double t12 = tHat[3][cid][part] * INV_SQ2; // 23
                const double t02 = tHat[4][cid][part] * INV_SQ2; // 13
                const double t01 = tHat[5][cid][part] * INV_SQ2; // 12

                const double fx = t00 * nx + t01 * ny + t02 * nz;
                const double fy = t01 * nx + t11 * ny + t12 * nz;
                const double fz = t02 * nx + t12 * ny + t22 * nz;
                const double fn = fx * nx + fy * ny + fz * nz;

                const double ux = 2.0 * fx - fn * nx;
                const double uy = 2.0 * fy - fn * ny;
                const double uz = 2.0 * fz - fn * nz;

                tHat[0][cid][part] = ux * nx;
                tHat[1][cid][part] = uy * ny;
                tHat[2][cid][part] = uz * nz;
                tHat[3][cid][part] = 0.5 * (uy * nz + uz * ny) * SQ2;
                tHat[4][cid][part] = 0.5 * (ux * nz + uz * nx) * SQ2;
                tHat[5][cid][part] = 0.5 * (ux * ny + uy * nx) * SQ2;
            }
        }

        for (int c = 0; c < 6; ++c)
        {
            std::memcpy(fft.cBuf, tHat[c].data(), fft.LocalCplxSize * sizeof(fftw_complex));
            fft.ExecInv();
            #pragma omp parallel for collapse(3)
            for (int i = 0; i < Nx; ++i)
            for (int j = 0; j < Ny; ++j)
            for (int k = 0; k < Nz; ++k)
            {
                out[c][flatIdx(i, j, k)] = fft.rBuf[fft.RealIndex(i, j, k)] * fft.InvTotalN;
            }
        }
    };

    auto dot6 = [&](const std::vector<double> a[6], const std::vector<double> b[6]) -> double
    {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s)
        for (size_t id = 0; id < nLocal; ++id)
        {
            s += a[0][id]*b[0][id] + a[1][id]*b[1][id] + a[2][id]*b[2][id]
               + a[3][id]*b[3][id] + a[4][id]*b[4][id] + a[5][id]*b[5][id];
        }
        return MicrostructureUtils::MPIAllReduceSum(s);
    };

    std::vector<double> eTilde[6], r[6], p[6], q[6], tmp[6], eTot[6];
    for (int c = 0; c < 6; ++c)
    {
        eTilde[c].resize(nLocal); r[c].resize(nLocal); p[c].resize(nLocal);
        q[c].resize(nLocal);      tmp[c].resize(nLocal); eTot[c].resize(nLocal);
    }

    double CMandel[6][6] = {{0.0}};
    int totalIters = 0;
    double worstRes = 0.0;

    for (int mode = 0; mode < 6; ++mode)
    {
        // Unit macroscopic Mandel strain E_bar = e_mode
        for (int c = 0; c < 6; ++c)
        {
            std::fill(eTilde[c].begin(), eTilde[c].end(), 0.0);
            std::fill(eTot[c].begin(),   eTot[c].end(),   (c == mode) ? -1.0 : 0.0);
        }
        // RHS: r0 = P_compat(C : (-E_bar))
        applyC(eTot, tmp);
        applyCompatProjector(tmp, r);
        for (int c = 0; c < 6; ++c) p[c] = r[c];

        double rho0 = dot6(r, r);
        double rho  = rho0;
        double relRes = 0.0;
        int iter = 0;

        if (rho0 > 1.0e-30)
        {
            const double normB = std::sqrt(rho0);
            for (iter = 1; iter <= maxIter; ++iter)
            {
                applyC(p, tmp);
                applyCompatProjector(tmp, q);
                double pq = dot6(p, q);
                if (pq <= 1.0e-30) break;
                double alpha = rho / pq;

                for (int c = 0; c < 6; ++c)
                {
                    #pragma omp parallel for
                    for (size_t id = 0; id < nLocal; ++id)
                    {
                        eTilde[c][id] += alpha * p[c][id];
                        r[c][id]      -= alpha * q[c][id];
                    }
                }
                double rhoNew = dot6(r, r);
                relRes = std::sqrt(std::max(0.0, rhoNew)) / normB;
                if (relRes < tol) break;

                double beta = rhoNew / std::max(1.0e-30, rho);
                for (int c = 0; c < 6; ++c)
                {
                    #pragma omp parallel for
                    for (size_t id = 0; id < nLocal; ++id)
                    {
                        p[c][id] = r[c][id] + beta * p[c][id];
                    }
                }
                rho = rhoNew;
            }
        }

        totalIters = std::max(totalIters, iter);
        worstRes   = std::max(worstRes, relRes);

        // Compute macroscopic stress <C : (E_bar + e_tilde)>
        for (int c = 0; c < 6; ++c)
        {
            const double eBar = (c == mode) ? 1.0 : 0.0;
            #pragma omp parallel for
            for (size_t id = 0; id < nLocal; ++id) eTot[c][id] = eBar + eTilde[c][id];
        }
        applyC(eTot, tmp);

        for (int c = 0; c < 6; ++c)
        {
            double s = 0.0;
            #pragma omp parallel for reduction(+:s)
            for (size_t id = 0; id < nLocal; ++id) s += tmp[c][id];
            s = MicrostructureUtils::MPIAllReduceSum(s);
            CMandel[c][mode] = s / std::max(1.0, totalCells);
        }
    }

    // Symmetrize and convert Mandel -> standard Voigt 6x6
    const double scale[6] = {1.0, 1.0, 1.0, SQ2, SQ2, SQ2};
    for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b)
    {
        double symVal = 0.5 * (CMandel[a][b] + CMandel[b][a]);
        res.EffectiveStiffness[a][b] = symVal / (scale[a] * scale[b]);
    }

    const auto& C = res.EffectiveStiffness;
    // Voigt-projected isotropic effective Bulk and Shear moduli of C_eff
    res.BulkModulus  = (C[0][0] + C[1][1] + C[2][2]
                       + 2.0 * (C[0][1] + C[0][2] + C[1][2])) / 9.0;
    res.ShearModulus = ((C[0][0] + C[1][1] + C[2][2])
                       - (C[0][1] + C[0][2] + C[1][2])
                       + 3.0 * (C[3][3] + C[4][4] + C[5][5])) / 15.0;
    const double denomE = 3.0 * res.BulkModulus + res.ShearModulus;
    if (denomE > 1.0e-12)
    {
        res.YoungsModulus = (9.0 * res.BulkModulus * res.ShearModulus) / denomE;
        res.PoissonsRatio = (3.0 * res.BulkModulus - 2.0 * res.ShearModulus) / (2.0 * denomE);
    }
    const double c11m12 = C[0][0] - C[0][1];
    res.ZenerAnisotropy = (std::fabs(c11m12) > 1.0e-12) ? (2.0 * C[3][3] / c11m12) : 1.0;

    res.Iterations    = totalIters;
    res.FinalResidual = worstRes;
    const double epsK = 1.0e-3 * std::max(1.0, res.VoigtBulk);
    const double epsG = 1.0e-3 * std::max(1.0, res.VoigtShear);
    res.BoundsSatisfied = (res.BulkModulus  >= res.ReussBulk  - epsK &&
                           res.BulkModulus  <= res.VoigtBulk  + epsK &&
                           res.ShearModulus >= res.ReussShear - epsG &&
                           res.ShearModulus <= res.VoigtShear + epsG);
    res.Available = true;
    return res;
}

HomogenizationSummary HomogenizationAnalyzer::Analyze(const PhaseField& Phase,
                                                      const MicrostructureConfig& cfg)
{
    HomogenizationSummary out;
    if (!cfg.PhaseConductivities.empty())
    {
        out.Conductivity = ComputeEffectiveConductivity(
            Phase, cfg.PhaseConductivities, cfg.HomogenizationMaxIter, cfg.HomogenizationTol);
        out.HasConductivity = out.Conductivity.Available;
    }
    if (!cfg.PhaseBulkModuli.empty() && !cfg.PhaseShearModuli.empty())
    {
        out.Elasticity = ComputeEffectiveElasticity(
            Phase, cfg.PhaseBulkModuli, cfg.PhaseShearModuli,
            cfg.HomogenizationMaxIter, cfg.HomogenizationTol);
        out.HasElasticity = out.Elasticity.Available;
    }
    return out;
}

} // namespace openphase
