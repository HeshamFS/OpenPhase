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

#include "Tools/Microstructure/CoupledFieldAnalyzer.h"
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
inline double VonMisesFromVoigt(const vStress& s)
{
    // Voigt stress order in OpenPhase: [0]=xx, [1]=yy, [2]=zz, [3]=yz, [4]=xz, [5]=xy
    const double d01 = s[0] - s[1];
    const double d12 = s[1] - s[2];
    const double d20 = s[2] - s[0];
    const double shear2 = s[3]*s[3] + s[4]*s[4] + s[5]*s[5];
    return std::sqrt(std::max(0.0, 0.5 * (d01*d01 + d12*d12 + d20*d20) + 3.0 * shear2));
}

inline double HydrostaticFromVoigt(const vStress& s)
{
    return (s[0] + s[1] + s[2]) / 3.0;
}

inline double EquivStrainFromVoigt(const vStrain& e)
{
    // Voigt engineering shear strains [3]=2*e_yz, [4]=2*e_xz, [5]=2*e_xy
    const double mean = (e[0] + e[1] + e[2]) / 3.0;
    const double d0 = e[0] - mean;
    const double d1 = e[1] - mean;
    const double d2 = e[2] - mean;
    const double dev2 = d0*d0 + d1*d1 + d2*d2 + 0.5 * (e[3]*e[3] + e[4]*e[4] + e[5]*e[5]);
    return std::sqrt(std::max(0.0, (2.0 / 3.0) * dev2));
}
} // anonymous namespace

void CoupledFieldAnalyzer::AnalyzeComposition(const PhaseField& Phase,
                                              const Composition& Cx,
                                              CoupledFieldSummary& out,
                                              const MicrostructureConfig& cfg)
{
    if (Cx.MoleFractionsTotal.size() == 0 || Cx.Ncomp == 0) return;
    out.HasComposition = true;

    const auto& G = Phase.Grid;
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    const size_t nComp   = Cx.Ncomp;
    const size_t nFields = Phase.FieldsProperties.size();
    const double cellVol = G.CellVolume();

    // Per-phase & per-component samples, plus bulk vs interface for Gibbsian GB excess
    std::vector<std::vector<std::vector<double>>> phaseVals(nPhases, std::vector<std::vector<double>>(nComp));
    std::vector<std::vector<double>> bulkVals(nComp), ifaceVals(nComp);
    double totalIfaceArea = 0.0;

    // Per-grain accumulators
    std::vector<std::vector<double>> gSum(nFields, std::vector<double>(nComp, 0.0));
    std::vector<std::vector<double>> gSum2(nFields, std::vector<double>(nComp, 0.0));
    std::vector<std::vector<double>> gMin(nFields, std::vector<double>(nComp, std::numeric_limits<double>::max()));
    std::vector<std::vector<double>> gMax(nFields, std::vector<double>(nComp, std::numeric_limits<double>::lowest()));
    std::vector<size_t> gCnt(nFields, 0);

    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        const NodePF& node = Phase.Fields(i, j, k);
        const int maj = node.majority_index();
        if (maj < 0 || static_cast<size_t>(maj) >= nFields) continue;
        const size_t pIdx = Phase.FieldsProperties[static_cast<size_t>(maj)].Phase;
        const bool isIface = (node.size() > 1 || node.interface());

        gCnt[static_cast<size_t>(maj)]++;
        if (isIface)
        {
            // Approximate local GB area weight per interface cell
            totalIfaceArea += cellVol / std::max(1.0, G.iWidth * G.dx);
        }

        for (size_t c = 0; c < nComp; ++c)
        {
            const double val = Cx.MoleFractionsTotal(i, j, k)({c});
            if (pIdx < nPhases) phaseVals[pIdx][c].push_back(val);

            gSum [static_cast<size_t>(maj)][c] += val;
            gSum2[static_cast<size_t>(maj)][c] += val * val;
            if (val < gMin[static_cast<size_t>(maj)][c]) gMin[static_cast<size_t>(maj)][c] = val;
            if (val > gMax[static_cast<size_t>(maj)][c]) gMax[static_cast<size_t>(maj)][c] = val;

            if (isIface) ifaceVals[c].push_back(val);
            else         bulkVals[c].push_back(val);
        }
    }
    STORAGE_LOOP_END

    // Phase chemistry statistics
    for (size_t p = 0; p < nPhases; ++p)
    for (size_t c = 0; c < nComp; ++c)
    {
        PhaseCompositionStats pcs;
        pcs.PhaseIndex     = p;
        pcs.ComponentIndex = c;
        pcs.ComponentName  = (c < Cx.Component.size()) ? Cx.Component[c].Name : ("Comp_" + std::to_string(c));
        pcs.Stats          = MicrostructureUtils::ComputeStats(phaseVals[p][c]);
        out.PhaseChemistry.push_back(std::move(pcs));
    }

    // Grain chemistry statistics
    for (size_t g = 0; g < nFields; ++g)
    {
        if (gCnt[g] == 0) continue;
        GrainCompositionStats gcs;
        gcs.GrainID    = g;
        gcs.PhaseIndex = Phase.FieldsProperties[g].Phase;
        gcs.MeanMoleFractions.resize(nComp, 0.0);
        gcs.StdMoleFractions.resize(nComp, 0.0);
        gcs.MinMoleFractions.resize(nComp, 0.0);
        gcs.MaxMoleFractions.resize(nComp, 0.0);
        for (size_t c = 0; c < nComp; ++c)
        {
            double mean = gSum[g][c] / static_cast<double>(gCnt[g]);
            double var  = std::max(0.0, gSum2[g][c] / static_cast<double>(gCnt[g]) - mean * mean);
            gcs.MeanMoleFractions[c] = mean;
            gcs.StdMoleFractions[c]  = std::sqrt(var);
            gcs.MinMoleFractions[c]  = gMin[g][c];
            gcs.MaxMoleFractions[c]  = gMax[g][c];
        }
        out.GrainChemistry.push_back(std::move(gcs));
    }

    // Gibbsian GB Segregation Excess & Enrichment Factor
    for (size_t c = 0; c < nComp; ++c)
    {
        GBSegregationStats seg;
        seg.ComponentIndex = c;
        seg.ComponentName  = (c < Cx.Component.size()) ? Cx.Component[c].Name : ("Comp_" + std::to_string(c));
        auto bSt = MicrostructureUtils::ComputeStats(bulkVals[c]);
        auto iSt = MicrostructureUtils::ComputeStats(ifaceVals[c]);
        seg.BulkMean      = bSt.Mean;
        seg.InterfaceMean = iSt.Mean;
        seg.EnrichmentFactor = (std::fabs(bSt.Mean) > 1.0e-15) ? (iSt.Mean / bSt.Mean) : 1.0;

        if (totalIfaceArea > 1.0e-30 && !ifaceVals[c].empty())
        {
            double excessInt = 0.0;
            for (double v : ifaceVals[c]) excessInt += (v - bSt.Mean) * cellVol;
            seg.GibbsExcess = excessInt / totalIfaceArea;
        }
        out.GBSegregation.push_back(std::move(seg));
    }

    // Scheil-Gulliver microsegregation curve & effective partition coefficient k_eff
    if (cfg.SolidPhaseIndex < nPhases)
    {
        for (size_t c = 0; c < nComp; ++c)
        {
            const auto& sVals = phaseVals[cfg.SolidPhaseIndex][c];
            if (sVals.empty()) continue;

            std::vector<double> sorted = sVals;
            std::sort(sorted.begin(), sorted.end());

            ScheilCurve sc;
            sc.ComponentIndex = c;
            const size_t nPts = std::min<size_t>(50, sorted.size());
            sc.SolidFraction.resize(nPts);
            sc.Concentration.resize(nPts);
            for (size_t q = 0; q < nPts; ++q)
            {
                double fs = (nPts > 1) ? (static_cast<double>(q) / static_cast<double>(nPts - 1)) : 0.0;
                size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(fs * (sorted.size() - 1)));
                sc.SolidFraction[q] = fs;
                sc.Concentration[q] = sorted[idx];
            }
            if (cfg.LiquidPhaseIndex < nPhases && !phaseVals[cfg.LiquidPhaseIndex][c].empty())
            {
                double meanS = std::accumulate(sVals.begin(), sVals.end(), 0.0) / static_cast<double>(sVals.size());
                const auto& lVals = phaseVals[cfg.LiquidPhaseIndex][c];
                double meanL = std::accumulate(lVals.begin(), lVals.end(), 0.0) / static_cast<double>(lVals.size());
                if (std::fabs(meanL) > 1.0e-15) sc.EffectivePartitionK = meanS / meanL;
            }
            out.ScheilCurves.push_back(std::move(sc));
        }
    }
}

void CoupledFieldAnalyzer::AnalyzeMechanics(const PhaseField& Phase,
                                            const ElasticProperties& EP,
                                            CoupledFieldSummary& out,
                                            const MicrostructureConfig& cfg)
{
    (void)cfg;
    if (EP.Stresses.size() == 0) return;
    out.HasMechanics = true;

    const auto& G = Phase.Grid;
    const size_t nPhases = std::max<size_t>(Phase.Nphases, 1);
    const size_t nFields = Phase.FieldsProperties.size();
    const double cellVol = G.CellVolume();

    std::vector<std::vector<double>> pVM(nPhases), pHyd(nPhases), pTri(nPhases), pEqE(nPhases);
    std::vector<vStress> pStressSum(nPhases);
    std::vector<vStrain> pStrainSum(nPhases);
    std::vector<double>  pEnergySum(nPhases, 0.0);
    std::vector<size_t>  pCnt(nPhases, 0);
    for (size_t p = 0; p < nPhases; ++p)
    {
        pStressSum[p].set_to_zero();
        pStrainSum[p].set_to_zero();
    }

    std::vector<double> gVMSum(nFields, 0.0), gVMMax(nFields, 0.0), gHydSum(nFields, 0.0), gEqESum(nFields, 0.0), gEnSum(nFields, 0.0);
    std::vector<size_t> gCnt(nFields, 0);

    std::vector<double> allVM;
    double bulkVMSum = 0.0, gbVMSum = 0.0, tjVMSum = 0.0;
    size_t bulkCnt = 0, gbCnt = 0, tjCnt = 0;

    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        const NodePF& node = Phase.Fields(i, j, k);
        const int maj = node.majority_index();
        if (maj < 0 || static_cast<size_t>(maj) >= nFields) continue;
        const size_t gIdx = static_cast<size_t>(maj);
        const size_t pIdx = Phase.FieldsProperties[gIdx].Phase;

        const vStress st = EP.Stresses(i, j, k);
        const vStrain ep = EP.TotalStrains(i, j, k);
        const double vm  = VonMisesFromVoigt(st);
        const double hyd = HydrostaticFromVoigt(st);
        const double tri = (vm > 1.0e-12) ? (hyd / vm) : 0.0;
        const double eqE = EquivStrainFromVoigt(ep);
        const double wEl = EP.EnergyDensity(Phase, i, j, k);

        allVM.push_back(vm);

        if (node.size() >= 3)      { tjVMSum += vm; tjCnt++; }
        else if (node.size() == 2) { gbVMSum += vm; gbCnt++; }
        else                       { bulkVMSum += vm; bulkCnt++; }

        if (pIdx < nPhases)
        {
            pStressSum[pIdx] += st;
            pStrainSum[pIdx] += ep;
            pVM [pIdx].push_back(vm);
            pHyd[pIdx].push_back(hyd);
            pTri[pIdx].push_back(tri);
            pEqE[pIdx].push_back(eqE);
            pEnergySum[pIdx] += wEl;
            pCnt[pIdx]++;
        }

        gVMSum [gIdx] += vm;
        if (vm > gVMMax[gIdx]) gVMMax[gIdx] = vm;
        gHydSum[gIdx] += hyd;
        gEqESum[gIdx] += eqE;
        gEnSum [gIdx] += wEl;
        gCnt   [gIdx]++;
    }
    STORAGE_LOOP_END

    auto globalVM = MicrostructureUtils::ComputeStats(allVM);
    if (globalVM.Count > 0)
    {
        size_t hotCnt = 0;
        for (double v : allVM) if (v >= globalVM.D95) hotCnt++;
        out.StressHotSpotFraction = static_cast<double>(hotCnt) / static_cast<double>(globalVM.Count);
    }

    const double meanBulk = (bulkCnt > 0) ? (bulkVMSum / static_cast<double>(bulkCnt)) : globalVM.Mean;
    if (meanBulk > 1.0e-15)
    {
        if (gbCnt > 0) out.GBStressConcentrationFactor = (gbVMSum / static_cast<double>(gbCnt)) / meanBulk;
        if (tjCnt > 0) out.TJStressConcentrationFactor = (tjVMSum / static_cast<double>(tjCnt)) / meanBulk;
    }

    for (size_t p = 0; p < nPhases; ++p)
    {
        PhaseMechanicalStats pms;
        pms.PhaseIndex = p;
        pms.MeanStress.set_to_zero();
        pms.MeanStrain.set_to_zero();
        if (pCnt[p] > 0)
        {
            pms.MeanStress = pStressSum[p] / static_cast<double>(pCnt[p]);
            pms.MeanStrain = pStrainSum[p] / static_cast<double>(pCnt[p]);
            pms.VonMisesStress    = MicrostructureUtils::ComputeStats(pVM[p]);
            pms.HydrostaticStress = MicrostructureUtils::ComputeStats(pHyd[p]);
            pms.Triaxiality       = MicrostructureUtils::ComputeStats(pTri[p]);
            pms.EquivStrain       = MicrostructureUtils::ComputeStats(pEqE[p]);
            pms.MeanElasticEnergyDensity = pEnergySum[p] / static_cast<double>(pCnt[p]);
            pms.TotalElasticEnergy       = pEnergySum[p] * cellVol;
            if (globalVM.Mean > 1.0e-15) pms.LoadPartitionFactor = pms.VonMisesStress.Mean / globalVM.Mean;
        }
        out.PhaseMechanics.push_back(std::move(pms));
    }

    for (size_t g = 0; g < nFields; ++g)
    {
        if (gCnt[g] == 0) continue;
        GrainMechanicalStats gms;
        gms.GrainID           = g;
        gms.PhaseIndex        = Phase.FieldsProperties[g].Phase;
        gms.MeanVonMisesStress = gVMSum[g]  / static_cast<double>(gCnt[g]);
        gms.MaxVonMisesStress  = gVMMax[g];
        gms.MeanHydrostatic    = gHydSum[g] / static_cast<double>(gCnt[g]);
        gms.MeanEquivStrain    = gEqESum[g] / static_cast<double>(gCnt[g]);
        gms.MeanElasticEnergy  = gEnSum[g]  / static_cast<double>(gCnt[g]);
        out.GrainMechanics.push_back(gms);
    }
}

void CoupledFieldAnalyzer::AnalyzeThermal(const PhaseField& Phase,
                                          const Temperature& Tx,
                                          const BoundaryConditions* BC,
                                          const InterfaceGeometrySummary* geom,
                                          CoupledFieldSummary& out)
{
    if (Tx.Tx.size() == 0) return;
    out.HasTemperature = true;
    auto& th = out.Thermal;
    th.Available = true;

    const auto& G = Phase.Grid;
    const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
    const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
    const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

    auto sampleT = [&](int i, int j, int k) -> double
    {
        if (G.dNx) i = perX ? ((i % G.Nx + G.Nx) % G.Nx) : std::max(0, std::min(G.Nx - 1, i)); else i = 0;
        if (G.dNy) j = perY ? ((j % G.Ny + G.Ny) % G.Ny) : std::max(0, std::min(G.Ny - 1, j)); else j = 0;
        if (G.dNz) k = perZ ? ((k % G.Nz + G.Nz) % G.Nz) : std::max(0, std::min(G.Nz - 1, k)); else k = 0;
        return Tx(i, j, k);
    };

    double sumT = 0.0, minT = std::numeric_limits<double>::max(), maxT = std::numeric_limits<double>::lowest();
    double ifTSum = 0.0, ifGradSum = 0.0;
    size_t totCnt = 0, ifCnt = 0;
    const double inv2dx = 0.5 / G.dx;

    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        const double T = Tx(i, j, k);
        sumT += T;
        if (T < minT) minT = T;
        if (T > maxT) maxT = T;
        totCnt++;

        if (Phase.Fields(i, j, k).size() > 1 || Phase.Fields(i, j, k).interface())
        {
            double gx = G.dNx ? (sampleT(i + 1, j, k) - sampleT(i - 1, j, k)) * inv2dx : 0.0;
            double gy = G.dNy ? (sampleT(i, j + 1, k) - sampleT(i, j - 1, k)) * inv2dx : 0.0;
            double gz = G.dNz ? (sampleT(i, j, k + 1) - sampleT(i, j, k - 1)) * inv2dx : 0.0;
            ifTSum    += T;
            ifGradSum += std::sqrt(gx*gx + gy*gy + gz*gz);
            ifCnt++;
        }
    }
    STORAGE_LOOP_END

    if (totCnt > 0)
    {
        th.MeanTemperature = sumT / static_cast<double>(totCnt);
        th.MinTemperature  = minT;
        th.MaxTemperature  = maxT;
    }
    if (ifCnt > 0)
    {
        th.MeanInterfaceTemp = ifTSum / static_cast<double>(ifCnt);
        th.MeanThermalGradG  = ifGradSum / static_cast<double>(ifCnt);
    }

    if (geom && geom->Dynamics.Available)
    {
        const double R = std::fabs(geom->Dynamics.NormalVelocityStats.Mean);
        if (R > 1.0e-15) th.GOverR = th.MeanThermalGradG / R;
        th.GTimesR = th.MeanThermalGradG * R;
    }
}

void CoupledFieldAnalyzer::AnalyzeSintering(const PhaseField& Phase,
                                            const MassDensity* MD,
                                            const BoundaryConditions* BC,
                                            CoupledFieldSummary& out,
                                            const MicrostructureConfig& cfg)
{
    // Detect gas/pore phase automatically from AggregateStates::Gas or explicit config
    size_t gasPhase = cfg.GasPhaseIndex;
    bool foundGas = cfg.HasGasPhase;
    if (!foundGas)
    {
        for (size_t p = 0; p < Phase.PhaseAggregateStates.size(); ++p)
        {
            if (Phase.PhaseAggregateStates[p] == AggregateStates::Gas)
            {
                gasPhase = p;
                foundGas = true;
                break;
            }
        }
    }
    if (!foundGas || gasPhase >= Phase.Nphases) return;

    out.HasSintering = true;
    auto& s = out.Sintering;
    s.Available = true;

    const auto& G = Phase.Grid;
    const double cellVol = G.CellVolume();
    const double totalVol = G.TotalVolume();

    auto poreCCL = GrainMorphologyAnalyzer::LabelConnectedComponents(Phase, gasPhase, BC, cfg.InterfaceThreshold, (G.Active() == 3 ? 6 : 4));
    s.NumPores = poreCCL.NumComponents;

    double openVol = 0.0, closedVol = 0.0;
    for (const auto& comp : poreCCL.Components)
    {
        if (comp.TouchesBoundary || comp.SpansX || comp.SpansY || comp.SpansZ)
            openVol += comp.Volume;
        else
            closedVol += comp.Volume;
    }
    if (totalVol > 0.0)
    {
        s.OpenPorosity    = openVol / totalVol;
        s.ClosedPorosity  = closedVol / totalVol;
        s.TotalPorosity   = (openVol + closedVol) / totalVol;
        s.RelativeDensity = std::max(0.0, 1.0 - s.TotalPorosity);
    }

    // Refine relative density with MassDensity if provided
    if (MD && MD->Total.size() > 0 && Phase.Nphases > 0)
    {
        double sumRho = 0.0;
        size_t cnt = 0;
        STORAGE_LOOP_BEGIN(i, j, k, MD->Total, 0) { sumRho += MD->Total(i, j, k); cnt++; } STORAGE_LOOP_END
        double refRho = 0.0;
        for (size_t p = 0; p < Phase.Nphases; ++p)
        {
            if (p != gasPhase && p < Phase.PhaseEquilibriumDensities.size())
                refRho = std::max(refRho, Phase.PhaseEquilibriumDensities[p]);
        }
        if (cnt > 0 && refRho > 0.0)
        {
            s.RelativeDensity = (sumRho / static_cast<double>(cnt)) / refRho;
        }
    }

    // Count inter-particle solid-solid necks & estimate mean neck radius
    std::map<std::pair<size_t, size_t>, double> neckAreas;
    const size_t nFields = Phase.FieldsProperties.size();
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        const NodePF& node = Phase.Fields(i, j, k);
        if (node.size() < 2) continue;
        for (auto a = node.cbegin(); a != node.cend(); ++a)
        for (auto b = a + 1; b != node.cend(); ++b)
        {
            if (a->index >= nFields || b->index >= nFields) continue;
            if (Phase.FieldsProperties[a->index].Phase != gasPhase &&
                Phase.FieldsProperties[b->index].Phase != gasPhase)
            {
                size_t g1 = std::min(a->index, b->index);
                size_t g2 = std::max(a->index, b->index);
                neckAreas[{g1, g2}] += cellVol / std::max(1.0, G.iWidth * G.dx);
            }
        }
    }
    STORAGE_LOOP_END

    s.NumNecks = neckAreas.size();
    if (!neckAreas.empty())
    {
        double sumR = 0.0;
        const int dim = G.Active();
        for (const auto& [pair, area] : neckAreas)
        {
            // In 3D a neck is a 2D circular disk of area pi * r_neck^2; in 2D it is a 1D segment of length 2 * r_neck
            sumR += (dim == 3) ? std::sqrt(area / Pi) : (0.5 * area);
        }
        s.MeanNeckRadius = sumR / static_cast<double>(neckAreas.size());
    }
}

CoupledFieldSummary CoupledFieldAnalyzer::Analyze(const PhaseField& Phase,
                                                  const Composition* Cx,
                                                  const ElasticProperties* EP,
                                                  const Temperature* Tx,
                                                  const MassDensity* MD,
                                                  const BoundaryConditions* BC,
                                                  const InterfaceGeometrySummary* geom,
                                                  const MicrostructureConfig& cfg)
{
    CoupledFieldSummary out;
    if (Cx) AnalyzeComposition(Phase, *Cx, out, cfg);
    if (EP) AnalyzeMechanics(Phase, *EP, out, cfg);
    if (Tx) AnalyzeThermal(Phase, *Tx, BC, geom, out);
    AnalyzeSintering(Phase, MD, BC, out, cfg);
    return out;
}

} // namespace openphase
