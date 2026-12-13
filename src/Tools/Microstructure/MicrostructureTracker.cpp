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

#include "Tools/Microstructure/MicrostructureTracker.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace openphase
{

namespace
{
// 1D FFT dominant wavelength extractor along a real profile (returns wavelength in physical units)
double DominantWavelength1D(const std::vector<double>& signal, double dx)
{
    const int n = static_cast<int>(signal.size());
    if (n < 8) return 0.0;

    double mean = std::accumulate(signal.begin(), signal.end(), 0.0) / static_cast<double>(n);
    double var = 0.0;
    for (double v : signal) var += (v - mean) * (v - mean);
    if (var < 1.0e-12) return 0.0;

    const int nHalf = n / 2 + 1;
    double* in = fftw_alloc_real(n);
    fftw_complex* out = fftw_alloc_complex(nHalf);
    for (int i = 0; i < n; ++i) in[i] = signal[i] - mean;

    fftw_plan plan = fftw_plan_dft_r2c_1d(n, in, out, FFTW_ESTIMATE);
    fftw_execute(plan);
    fftw_destroy_plan(plan);
    fftw_free(in);

    int bestK = 0;
    double bestP = 0.0;
    for (int k = 1; k < nHalf; ++k)
    {
        double p = out[k][0] * out[k][0] + out[k][1] * out[k][1];
        if (p > bestP) { bestP = p; bestK = k; }
    }
    fftw_free(out);

    if (bestK <= 0) return 0.0;
    return (static_cast<double>(n) * dx) / static_cast<double>(bestK);
}
} // anonymous namespace

void MicrostructureTracker::Reset()
{
    Initialized  = false;
    PrevTimeStep = 0;
    PrevTime     = 0.0;
    PrevTipPos   = -1.0;
    PrevGrains.clear();
    TimeHistory.clear();
    MeanRadiusHistory.clear();
    NormRadiusStdHistory.clear();
    TransformFracHistory.clear();
    State = TrackingSummary();
}

DendriteKinetics MicrostructureTracker::AnalyzeDendrite(const PhaseField& Phase,
                                                        size_t solidPhase,
                                                        int growthAxis,
                                                        double prevTipPos,
                                                        double dt)
{
    DendriteKinetics dk;
    dk.GrowthAxis = growthAxis;
    const auto& G = Phase.Grid;

    if ((growthAxis == 0 && !G.dNx) || (growthAxis == 1 && !G.dNy) || (growthAxis == 2 && !G.dNz))
    {
        return dk;
    }

    // Build scalar solid fraction field
    Storage3D<double, 0> solid;
    solid.Allocate(G, 0);
    bool hasSolid = false;
    bool hasLiquid = false;

    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        double s = 0.0;
        for (auto it = Phase.Fields(i, j, k).cbegin(); it != Phase.Fields(i, j, k).cend(); ++it)
        {
            if (it->index < Phase.FieldsProperties.size() &&
                Phase.FieldsProperties[it->index].Phase == solidPhase)
            {
                s += it->value;
            }
        }
        solid(i, j, k) = s;
        if (s >= 0.5) hasSolid = true;
        else          hasLiquid = true;
    }
    STORAGE_LOOP_END

    if (!hasSolid || !hasLiquid) return dk;
    dk.Available = true;

    // 1. Locate leading tip position with sub-grid interpolation along growthAxis
    int tipI = 0, tipJ = 0, tipK = 0;
    double maxCoord = -1.0;

    auto getCoord = [&](int i, int j, int k) -> int
    {
        return (growthAxis == 0) ? i : ((growthAxis == 1) ? j : k);
    };

    STORAGE_LOOP_BEGIN(i, j, k, solid, 0)
    {
        if (solid(i, j, k) >= 0.5)
        {
            double c = static_cast<double>(getCoord(i, j, k));
            // Sub-grid linear interpolation to 0.5 isosurface with next cell along growthAxis
            int ni = i + (growthAxis == 0 ? 1 : 0);
            int nj = j + (growthAxis == 1 ? 1 : 0);
            int nk = k + (growthAxis == 2 ? 1 : 0);
            if (ni < G.Nx && nj < G.Ny && nk < G.Nz && solid(ni, nj, nk) < 0.5)
            {
                double denom = solid(i, j, k) - solid(ni, nj, nk);
                if (denom > 1.0e-12) c += (solid(i, j, k) - 0.5) / denom;
            }
            if (c > maxCoord)
            {
                maxCoord = c;
                tipI = i; tipJ = j; tipK = k;
            }
        }
    }
    STORAGE_LOOP_END

    const int offset = (growthAxis == 0) ? G.OffsetX : ((growthAxis == 1) ? G.OffsetY : G.OffsetZ);
    dk.TipPosition = (maxCoord + offset) * G.dx;
    if (prevTipPos >= 0.0 && dt > 0.0)
    {
        dk.TipVelocity = (dk.TipPosition - prevTipPos) / dt;
    }

    // 2. Estimate parabolic tip radius rho_tip from local front height profile z(r) = z_tip - r^2 / (2*rho)
    std::vector<double> r2Vals, dzVals;
    const int win = 4;
    for (int d1 = -win; d1 <= win; ++d1)
    for (int d2 = -win; d2 <= win; ++d2)
    {
        if (d1 == 0 && d2 == 0) continue;
        int ti = tipI, tj = tipJ, tk = tipK;
        if (growthAxis == 2)      { if (!G.dNx && d1 != 0) continue; if (!G.dNy && d2 != 0) continue; ti += d1; tj += d2; }
        else if (growthAxis == 1) { if (!G.dNx && d1 != 0) continue; if (!G.dNz && d2 != 0) continue; ti += d1; tk += d2; }
        else                      { if (!G.dNy && d1 != 0) continue; if (!G.dNz && d2 != 0) continue; tj += d1; tk += d2; }

        if (ti < 0 || ti >= G.Nx || tj < 0 || tj >= G.Ny || tk < 0 || tk >= G.Nz) continue;

        // Scan downward from tip to find local front height
        int maxLen = (growthAxis == 0) ? G.Nx : ((growthAxis == 1) ? G.Ny : G.Nz);
        int startC = getCoord(tipI, tipJ, tipK);
        for (int c = std::min(maxLen - 2, startC); c >= std::max(0, startC - 2 * win); --c)
        {
            int ci = (growthAxis == 0) ? c : ti;
            int cj = (growthAxis == 1) ? c : tj;
            int ck = (growthAxis == 2) ? c : tk;
            int ni = ci + (growthAxis == 0 ? 1 : 0);
            int nj = cj + (growthAxis == 1 ? 1 : 0);
            int nk = ck + (growthAxis == 2 ? 1 : 0);
            if (solid(ci, cj, ck) >= 0.5 && solid(ni, nj, nk) < 0.5)
            {
                double denom = solid(ci, cj, ck) - solid(ni, nj, nk);
                double pos = static_cast<double>(c) + ((denom > 1.0e-12) ? (solid(ci, cj, ck) - 0.5) / denom : 0.0);
                double dz = (maxCoord - pos) * G.dx;
                if (dz > 0.0)
                {
                    double r2 = static_cast<double>(d1*d1 + d2*d2) * G.dx * G.dx;
                    r2Vals.push_back(r2);
                    dzVals.push_back(dz);
                }
                break;
            }
        }
    }
    auto tipFit = MicrostructureUtils::LinearRegression(r2Vals, dzVals);
    if (tipFit.Valid && tipFit.Slope > 1.0e-15)
    {
        dk.TipRadius = 0.5 / tipFit.Slope; // dz = r^2 / (2 * rho)
    }

    // 3. PDAS: transverse 1D FFT at mid-height of solid zone (perpendicular to growthAxis)
    const int midC = std::max(0, static_cast<int>(0.5 * maxCoord));
    std::vector<double> transProfile;
    if (growthAxis == 2 && G.dNx)
    {
        transProfile.assign(G.Nx, 0.0);
        for (int i = 0; i < G.Nx; ++i)
        {
            double s = 0.0;
            for (int j = 0; j < G.Ny; ++j) s += solid(i, j, midC);
            transProfile[i] = s / std::max(1, G.Ny);
        }
    }
    else if (growthAxis == 1 && G.dNx)
    {
        transProfile.assign(G.Nx, 0.0);
        for (int i = 0; i < G.Nx; ++i)
        {
            double s = 0.0;
            for (int k = 0; k < G.Nz; ++k) s += solid(i, midC, k);
            transProfile[i] = s / std::max(1, G.Nz);
        }
    }
    else if (growthAxis == 0 && G.dNy)
    {
        transProfile.assign(G.Ny, 0.0);
        for (int j = 0; j < G.Ny; ++j)
        {
            double s = 0.0;
            for (int k = 0; k < G.Nz; ++k) s += solid(midC, j, k);
            transProfile[j] = s / std::max(1, G.Nz);
        }
    }
    dk.PDAS = DominantWavelength1D(transProfile, G.dx);

    // 4. SDAS: longitudinal 1D FFT along growthAxis offset by ~2 cells from primary trunk
    const int trunkLen = std::max(0, static_cast<int>(maxCoord));
    if (trunkLen >= 8)
    {
        std::vector<double> longProfile(trunkLen, 0.0);
        for (int c = 0; c < trunkLen; ++c)
        {
            int si = (growthAxis == 0) ? c : std::min(G.Nx - 1, tipI + (G.dNx ? 2 : 0));
            int sj = (growthAxis == 1) ? c : std::min(G.Ny - 1, tipJ + (G.dNy ? 2 : 0));
            int sk = (growthAxis == 2) ? c : std::min(G.Nz - 1, tipK + (G.dNz ? 2 : 0));
            longProfile[c] = solid(si, sj, sk);
        }
        dk.SDAS = DominantWavelength1D(longProfile, G.dx);
    }

    return dk;
}

void MicrostructureTracker::FitKinetics(int targetTransformPhase)
{
    auto& kf = State.Kinetics;
    const size_t nT = TimeHistory.size();
    if (nT < 3) return;

    // Filter valid positive-time, positive-radius entries
    std::vector<double> ts, rs;
    for (size_t i = 0; i < nT; ++i)
    {
        if (MeanRadiusHistory[i] > 0.0)
        {
            ts.push_back(TimeHistory[i]);
            rs.push_back(MeanRadiusHistory[i]);
        }
    }
    if (ts.size() < 3) return;

    const double t0 = ts.front();
    const double r0 = rs.front();
    std::vector<double> dtVec(ts.size());
    for (size_t i = 0; i < ts.size(); ++i) dtVec[i] = ts[i] - t0;

    // Fixed n = 2 (parabolic normal grain growth: R^2 - R0^2 = k2 * (t - t0))
    std::vector<double> r2Diff(rs.size()), r3Diff(rs.size());
    for (size_t i = 0; i < rs.size(); ++i)
    {
        r2Diff[i] = rs[i]*rs[i] - r0*r0;
        r3Diff[i] = rs[i]*rs[i]*rs[i] - r0*r0*r0;
    }
    auto fit2 = MicrostructureUtils::LinearRegression(dtVec, r2Diff);
    if (fit2.Valid) { kf.ParabolicRateK2 = fit2.Slope; kf.ParabolicR2 = fit2.R2; }

    auto fit3 = MicrostructureUtils::LinearRegression(dtVec, r3Diff);
    if (fit3.Valid) { kf.CubicRateK3 = fit3.Slope; kf.CubicR2 = fit3.R2; }

    // Free exponent n in [0.5, 6.0]: scale-invariant zero-intercept fit (R/R0)^n - 1 = k_norm * (t - t0)
    auto evalExp = [&](double nExp) -> LinearFitResult
    {
        LinearFitResult res;
        const size_t m = rs.size();
        double num = 0.0, den = 0.0, meanY = 0.0;
        std::vector<double> y(m);
        for (size_t i = 0; i < m; ++i)
        {
            const double u = rs[i] / r0;
            y[i] = std::pow(u, nExp) - 1.0;
            num += dtVec[i] * y[i];
            den += dtVec[i] * dtVec[i];
            meanY += y[i];
        }
        if (den <= 0.0) return res;
        meanY /= static_cast<double>(m);
        double slopeNorm = num / den;
        double ssRes = 0.0, ssTot = 0.0;
        for (size_t i = 0; i < m; ++i)
        {
            double pred = slopeNorm * dtVec[i];
            ssRes += (y[i] - pred) * (y[i] - pred);
            ssTot += (y[i] - meanY) * (y[i] - meanY);
        }
        res.Slope = slopeNorm * std::pow(r0, nExp);
        res.Intercept = 0.0;
        res.R2 = (ssTot > 0.0) ? (1.0 - ssRes / ssTot) : 0.0;
        res.Valid = (ssTot > 0.0);
        return res;
    };

    double bestN = 2.0;
    LinearFitResult bestFit = fit2;
    for (int step = 0; step <= 55; ++step)
    {
        double candN = 0.5 + 0.1 * step;
        auto f = evalExp(candN);
        if (f.Valid && f.Slope > 0.0 && f.R2 > bestFit.R2)
        {
            bestFit = f;
            bestN   = candN;
        }
    }
    // Golden-section local refinement around bestN
    double lo = std::max(0.5, bestN - 0.15);
    double hi = std::min(6.0, bestN + 0.15);
    const double gr = 0.61803398875;
    for (int it = 0; it < 20; ++it)
    {
        double m1 = hi - gr * (hi - lo);
        double m2 = lo + gr * (hi - lo);
        auto f1 = evalExp(m1);
        auto f2 = evalExp(m2);
        double r1 = (f1.Valid && f1.Slope > 0.0) ? f1.R2 : -1.0;
        double r2 = (f2.Valid && f2.Slope > 0.0) ? f2.R2 : -1.0;
        if (r1 > r2) hi = m2;
        else         lo = m1;
    }
    bestN = 0.5 * (lo + hi);
    bestFit = evalExp(bestN);
    if (bestFit.Valid)
    {
        kf.Valid           = true;
        kf.GrowthExponentN = bestN;
        kf.GrowthRateK     = bestFit.Slope;
        kf.GrowthFitR2     = bestFit.R2;
    }

    // Self-similarity check (mean & slope of normalized radius CoV)
    if (!NormRadiusStdHistory.empty())
    {
        auto st = MicrostructureUtils::ComputeStats(NormRadiusStdHistory);
        kf.MeanNormalizedStd = st.Mean;
        auto drift = MicrostructureUtils::LinearRegression(TimeHistory, NormRadiusStdHistory);
        if (drift.Valid) kf.DriftNormalizedStd = drift.Slope;
    }

    // JMAK / Avrami transformation kinetics: ln(-ln(1 - X)) = ln(k) + n * ln(t)
    if (targetTransformPhase >= 0 && TransformFracHistory.size() == nT)
    {
        std::vector<double> lnT, lnLnX;
        for (size_t i = 0; i < nT; ++i)
        {
            double t = TimeHistory[i] - t0;
            double X = TransformFracHistory[i];
            if (t > 1.0e-30 && X > 0.01 && X < 0.99)
            {
                lnT.push_back(std::log(t));
                lnLnX.push_back(std::log(-std::log(1.0 - X)));
            }
        }
        auto avFit = MicrostructureUtils::LinearRegression(lnT, lnLnX);
        if (avFit.Valid && avFit.Slope > 0.0)
        {
            kf.AvramiValid     = true;
            kf.AvramiExponentN = avFit.Slope;
            kf.AvramiRateK     = std::exp(avFit.Intercept);
            kf.AvramiR2        = avFit.R2;
            if (kf.AvramiRateK > 0.0)
            {
                kf.AvramiT50 = std::pow(std::log(2.0) / kf.AvramiRateK, 1.0 / kf.AvramiExponentN);
            }
        }
    }
}

TrackingSummary MicrostructureTracker::Update(int tStep,
                                              double time,
                                              const PhaseField& Phase,
                                              const MorphologySummary& morphology,
                                              const TopologySummary* topology,
                                              const BoundaryConditions* BC,
                                              const MicrostructureConfig& cfg)
{
    (void)BC;
    const double dt = Initialized ? (time - PrevTime) : 0.0;

    std::map<size_t, PrevGrainState> currGrains;
    for (const auto& gr : morphology.Grains)
    {
        PrevGrainState st;
        st.PhaseIndex  = gr.PhaseIndex;
        st.Volume      = gr.Volume;
        st.EquivRadius = gr.EquivRadius;
        st.Centroid    = gr.Centroid;
        if (topology)
        {
            auto it = topology->AdjacencyList.find(gr.GrainID);
            if (it != topology->AdjacencyList.end()) st.Neighbors = it->second;
        }
        currGrains[gr.GrainID] = st;

        // Append trajectory sample
        GrainTimeSample sample;
        sample.TimeStep    = tStep;
        sample.Time        = time;
        sample.Volume      = gr.Volume;
        sample.EquivRadius = gr.EquivRadius;
        sample.SurfaceArea = gr.SurfaceArea;
        sample.Coordination = st.Neighbors.size();

        if (Initialized && dt > 0.0)
        {
            auto pit = PrevGrains.find(gr.GrainID);
            if (pit != PrevGrains.end())
            {
                sample.dV_dt = (gr.Volume      - pit->second.Volume) / dt;
                sample.dR_dt = (gr.EquivRadius - pit->second.EquivRadius) / dt;
            }
        }
        State.Trajectories[gr.GrainID].push_back(sample);
    }

    // Event detection (births & deaths)
    if (Initialized)
    {
        for (const auto& [gid, cur] : currGrains)
        {
            if (PrevGrains.find(gid) == PrevGrains.end())
            {
                GrainEvent ev;
                ev.TimeStep   = tStep;
                ev.Time       = time;
                ev.Type       = GrainEventType::Birth;
                ev.GrainID    = gid;
                ev.PhaseIndex = cur.PhaseIndex;
                ev.LastVolume = cur.Volume;
                ev.Position   = cur.Centroid;
                if (gid < Phase.FieldsProperties.size()) ev.RelatedGrainID = Phase.FieldsProperties[gid].Parent;
                State.Events.push_back(ev);
                State.TotalBirths++;
            }
        }

        for (const auto& [gid, prev] : PrevGrains)
        {
            if (currGrains.find(gid) == currGrains.end())
            {
                GrainEvent ev;
                ev.TimeStep   = tStep;
                ev.Time       = time;
                ev.Type       = GrainEventType::Death;
                ev.GrainID    = gid;
                ev.PhaseIndex = prev.PhaseIndex;
                ev.LastVolume = prev.Volume;
                ev.Position   = prev.Centroid;

                // Identify most likely absorbing neighbor (surviving neighbor with largest volume growth)
                double bestGain = -std::numeric_limits<double>::max();
                for (size_t nb : prev.Neighbors)
                {
                    auto cit = currGrains.find(nb);
                    auto pit = PrevGrains.find(nb);
                    if (cit != currGrains.end() && pit != PrevGrains.end())
                    {
                        double gain = cit->second.Volume - pit->second.Volume;
                        if (gain > bestGain)
                        {
                            bestGain = gain;
                            ev.RelatedGrainID = nb;
                        }
                    }
                }
                State.Events.push_back(ev);
                State.TotalDeaths++;
            }
        }
    }

    // History updates for global kinetics fitting
    TimeHistory.push_back(time);
    double trackedMeanR = 0.5 * morphology.DiameterStats.Mean;
    if (cfg.TargetTransformPhase >= 0)
    {
        double sumR = 0.0;
        size_t cntR = 0;
        for (const auto& gr : morphology.Grains)
        {
            if (gr.PhaseIndex == static_cast<size_t>(cfg.TargetTransformPhase))
            {
                sumR += gr.EquivRadius;
                cntR++;
            }
        }
        if (cntR > 0) trackedMeanR = sumR / static_cast<double>(cntR);
    }
    MeanRadiusHistory.push_back(trackedMeanR);
    NormRadiusStdHistory.push_back(morphology.DiameterStats.CoeffOfVar);
    if (cfg.TargetTransformPhase >= 0 &&
        static_cast<size_t>(cfg.TargetTransformPhase) < morphology.PhaseVolumeFractions.size())
    {
        TransformFracHistory.push_back(morphology.PhaseVolumeFractions[static_cast<size_t>(cfg.TargetTransformPhase)]);
    }
    else
    {
        TransformFracHistory.push_back(0.0);
    }

    FitKinetics(cfg.TargetTransformPhase);

    // Dendrite kinetics if multiphase
    if (Phase.Nphases >= 2)
    {
        State.Dendrite = AnalyzeDendrite(Phase, cfg.SolidPhaseIndex, cfg.DendriteGrowthAxis, PrevTipPos, dt);
        if (State.Dendrite.Available) PrevTipPos = State.Dendrite.TipPosition;
    }

    PrevGrains   = std::move(currGrains);
    PrevTimeStep = tStep;
    PrevTime     = time;
    Initialized  = true;

    return State;
}

bool MicrostructureTracker::WriteCheckpoint(const std::string& filePath) const
{
    if (!MicrostructureUtils::IsRootRank()) return true;
    std::ofstream f(filePath);
    if (!f) return false;
    f << std::setprecision(16);

    f << "OP_TRACKER_CHECKPOINT_V1\n";
    f << (Initialized ? 1 : 0) << " " << PrevTimeStep << " " << PrevTime << " " << PrevTipPos << "\n";
    f << State.TotalBirths << " " << State.TotalDeaths << " "
      << State.TotalMerges << " " << State.TotalSplits << "\n";

    // History arrays
    f << TimeHistory.size() << "\n";
    for (size_t i = 0; i < TimeHistory.size(); ++i)
    {
        f << TimeHistory[i] << " " << MeanRadiusHistory[i] << " "
          << NormRadiusStdHistory[i] << " " << TransformFracHistory[i] << "\n";
    }

    // Previous grains
    f << PrevGrains.size() << "\n";
    for (const auto& [gid, pg] : PrevGrains)
    {
        f << gid << " " << pg.PhaseIndex << " " << pg.Volume << " " << pg.EquivRadius << " "
          << pg.Centroid[0] << " " << pg.Centroid[1] << " " << pg.Centroid[2] << " "
          << pg.Neighbors.size();
        for (size_t nb : pg.Neighbors) f << " " << nb;
        f << "\n";
    }

    // Events
    f << State.Events.size() << "\n";
    for (const auto& ev : State.Events)
    {
        f << ev.TimeStep << " " << ev.Time << " " << static_cast<int>(ev.Type) << " "
          << ev.GrainID << " " << ev.RelatedGrainID << " " << ev.PhaseIndex << " "
          << ev.LastVolume << " " << ev.Position[0] << " " << ev.Position[1] << " " << ev.Position[2] << "\n";
    }

    // Trajectories
    f << State.Trajectories.size() << "\n";
    for (const auto& [gid, samples] : State.Trajectories)
    {
        f << gid << " " << samples.size() << "\n";
        for (const auto& s : samples)
        {
            f << s.TimeStep << " " << s.Time << " " << s.Volume << " " << s.EquivRadius << " "
              << s.SurfaceArea << " " << s.Coordination << " " << s.dR_dt << " " << s.dV_dt << "\n";
        }
    }
    return f.good();
}

bool MicrostructureTracker::ReadCheckpoint(const std::string& filePath)
{
    std::ifstream f(filePath);
    if (!f) return false;

    std::string header;
    if (!std::getline(f, header) || header.find("OP_TRACKER_CHECKPOINT_V1") == std::string::npos)
    {
        return false;
    }

    Reset();
    int initInt = 0;
    if (!(f >> initInt >> PrevTimeStep >> PrevTime >> PrevTipPos)) return false;
    Initialized = (initInt != 0);

    if (!(f >> State.TotalBirths >> State.TotalDeaths >> State.TotalMerges >> State.TotalSplits))
        return false;

    size_t nHist = 0;
    if (!(f >> nHist)) return false;
    TimeHistory.resize(nHist);
    MeanRadiusHistory.resize(nHist);
    NormRadiusStdHistory.resize(nHist);
    TransformFracHistory.resize(nHist);
    for (size_t i = 0; i < nHist; ++i)
    {
        if (!(f >> TimeHistory[i] >> MeanRadiusHistory[i] >> NormRadiusStdHistory[i] >> TransformFracHistory[i]))
            return false;
    }

    size_t nPrev = 0;
    if (!(f >> nPrev)) return false;
    for (size_t i = 0; i < nPrev; ++i)
    {
        size_t gid = 0, nNb = 0;
        PrevGrainState pg;
        if (!(f >> gid >> pg.PhaseIndex >> pg.Volume >> pg.EquivRadius
                >> pg.Centroid[0] >> pg.Centroid[1] >> pg.Centroid[2] >> nNb))
            return false;
        pg.Neighbors.resize(nNb);
        for (size_t m = 0; m < nNb; ++m) f >> pg.Neighbors[m];
        PrevGrains[gid] = std::move(pg);
    }

    size_t nEv = 0;
    if (!(f >> nEv)) return false;
    State.Events.resize(nEv);
    for (size_t i = 0; i < nEv; ++i)
    {
        int tInt = 0;
        auto& ev = State.Events[i];
        if (!(f >> ev.TimeStep >> ev.Time >> tInt >> ev.GrainID >> ev.RelatedGrainID
                >> ev.PhaseIndex >> ev.LastVolume >> ev.Position[0] >> ev.Position[1] >> ev.Position[2]))
            return false;
        ev.Type = static_cast<GrainEventType>(tInt);
    }

    size_t nTraj = 0;
    if (!(f >> nTraj)) return false;
    for (size_t i = 0; i < nTraj; ++i)
    {
        size_t gid = 0, nS = 0;
        if (!(f >> gid >> nS)) return false;
        auto& vec = State.Trajectories[gid];
        vec.resize(nS);
        for (size_t m = 0; m < nS; ++m)
        {
            auto& s = vec[m];
            if (!(f >> s.TimeStep >> s.Time >> s.Volume >> s.EquivRadius
                    >> s.SurfaceArea >> s.Coordination >> s.dR_dt >> s.dV_dt))
                return false;
        }
    }

    FitKinetics(-1);
    return true;
}

} // namespace openphase
