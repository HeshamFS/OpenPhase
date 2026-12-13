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
 *  File created :   2018
 *  Main contributors :   Oleg Shchyglo; Hesham Salama
 *
 */

#include "Tools/MicrostructureAnalysis.h"
#include "PhaseField.h"
#include "SymmetryVariants.h"
#include "Tools.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>

namespace openphase
{
using namespace std;

std::vector<double> MicrostructureAnalysis::ComputeGrainsSurfaceArea(const PhaseField& Phase, const BoundaryConditions* BC)
{
    return GrainMorphologyAnalyzer::ComputeGrainSurfaceAreas(Phase, BC);
}

void MicrostructureAnalysis::GrainsSurfaceArea(const PhaseField& Phase)
{
    auto areas = GrainMorphologyAnalyzer::ComputeGrainSurfaceAreas(Phase, nullptr);
    if (MicrostructureUtils::IsRootRank())
    {
        MicrostructureUtils::EnsureDirectory(DefaultTextDir);
        ofstream out(DefaultTextDir + "GrainsSurfaceArea.dat", ios::out);
        if (out)
        {
            out << "# GrainID\tPhase\tSurfaceArea\n";
            out << setprecision(10);
            for (size_t idx = 0; idx < areas.size(); ++idx)
            {
                if (idx < Phase.FieldsProperties.size() && Phase.FieldsProperties[idx].Exist)
                {
                    out << idx << "\t" << Phase.FieldsProperties[idx].Phase << "\t" << areas[idx] << "\n";
                }
            }
        }
    }
}

void MicrostructureAnalysis::GrainSizeDistribution()
{
    ConsoleOutput::WriteWarning(
        "Use MicrostructureAnalysis::GrainSizeDistribution(Phase, &BC) or MicrostructureAnalyzer for full GSD analysis.",
        "MicrostructureAnalysis", "GrainSizeDistribution()");
}

void MicrostructureAnalysis::GrainTopologyStatistics()
{
    ConsoleOutput::WriteWarning(
        "Use MicrostructureAnalysis::GrainTopologyStatistics(Phase, &BC) or MicrostructureAnalyzer for full topology analysis.",
        "MicrostructureAnalysis", "GrainTopologyStatistics()");
}

MorphologySummary MicrostructureAnalysis::GrainSizeDistribution(const PhaseField& Phase,
                                                                const BoundaryConditions* BC,
                                                                const MicrostructureConfig& cfg)
{
    return GrainMorphologyAnalyzer::Analyze(Phase, BC, cfg);
}

TopologySummary MicrostructureAnalysis::GrainTopologyStatistics(const PhaseField& Phase,
                                                                const BoundaryConditions* BC,
                                                                const MicrostructureConfig& cfg)
{
    return GrainTopologyAnalyzer::Analyze(Phase, BC, nullptr, cfg);
}

MicrostructureSnapshot MicrostructureAnalysis::AnalyzeFull(const PhaseField& Phase,
                                                           const BoundaryConditions* BC,
                                                           int tStep,
                                                           double time,
                                                           const Crystallography* CR,
                                                           const SymmetryVariants* SV,
                                                           const Orientations* OR,
                                                           const Composition* Cx,
                                                           const ElasticProperties* EP,
                                                           const Temperature* Tx,
                                                           const MassDensity* MD,
                                                           const MicrostructureConfig& cfg)
{
    MicrostructureAnalyzer analyzer;
    analyzer.Config = cfg;
    analyzer.Config.ExportCSV            = false;
    analyzer.Config.ExportJSON           = false;
    analyzer.Config.ExportVTK            = false;
    analyzer.Config.ExportEBSD_MTEX      = false;
    analyzer.Config.ExportEBSD_ANG       = false;
    analyzer.Config.ExportEBSD_CTF       = false;
    analyzer.Config.ExportGraphML        = false;
    analyzer.Config.ExportSurfaceMeshVTP = false;
    analyzer.Config.ExportSurfaceMeshSTL = false;
    return analyzer.Analyze(Phase, BC, tStep, time, CR, SV, OR, Cx, EP, Tx, MD);
}

double MicrostructureAnalysis::GrainBoundaryStatistics(PhaseField& Phase, std::vector<dVector3> Facets, double DegreeTolerance)
{
    size_t totalInterface = 0;
    size_t totalFacet = 0;
    for (size_t n = 0; n < Facets.size(); ++n)
    {
        if (Facets[n].abs() > 1.0e-15) Facets[n].normalize();
    }

    const double cosTol = std::cos(DegreeTolerance * Pi / 180.0);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, reduction(+:totalInterface,totalFacet))
    {
        if (Phase.Fields(i, j, k).interface())
        {
            NodeAB<dVector3, dVector3> locNormals = Phase.Normals(i, j, k);
            if (locNormals.size() == 1)
            {
                for (auto alpha = locNormals.begin(); alpha != locNormals.end(); ++alpha)
                {
                    dVector3 abNorm = alpha->value1;
                    double nLen = abNorm.abs();
                    if (nLen < 1.0e-12) continue;
                    abNorm /= nLen;
                    totalInterface++;

                    bool matched = false;
                    for (size_t n = 0; n < Facets.size(); ++n)
                    {
                        double cosTheta = std::max(-1.0, std::min(1.0, Facets[n] * abNorm));
                        if (cosTheta >= cosTol)
                        {
                            matched = true;
                            break; // avoid double-counting when tolerances overlap
                        }
                    }
                    if (matched) totalFacet++;
                }
            }
        }
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    totalInterface = MicrostructureUtils::MPIAllReduceSum(totalInterface);
    totalFacet     = MicrostructureUtils::MPIAllReduceSum(totalFacet);

    if (totalInterface > 0)
    {
        if (MicrostructureUtils::IsRootRank())
        {
            cout << " (" << totalFacet << "/" << totalInterface << ") = ";
        }
        return static_cast<double>(totalFacet) / static_cast<double>(totalInterface);
    }
    return 0.0;
}

void MicrostructureAnalysis::WriteEBSDDataQuaternions(const PhaseField& Phase, const int tStep, double scale)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultRawDataDir);
    string FileName = FileInterface::MakeFileName(DefaultRawDataDir, "EBSD_", tStep, ".dat");

    stringstream outbuffer;
    outbuffer << "Index\tPhase\tX\tY\tZ\tQuat_real\tQuat_i\tQuat_j\tQuat_k\n";

    size_t index = 1;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        int maj = Phase.Fields(i, j, k).majority_index();
        size_t gIdx = (maj >= 0) ? static_cast<size_t>(maj) : 0;
        size_t pIndex = (gIdx < Phase.FieldsProperties.size()) ? Phase.FieldsProperties[gIdx].Phase : 0;
        Quaternion tempQuat = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, gIdx, nullptr);

        outbuffer << index++ << "\t"
                  << pIndex + 1 << "\t"
                  << i * scale << "\t" << j * scale << "\t" << k * scale << "\t"
                  << tempQuat[0] << "\t" << tempQuat[1] << "\t" << tempQuat[2] << "\t" << tempQuat[3] << "\n";
    }
    STORAGE_LOOP_END

    ofstream ebsd_file(FileName.c_str());
    ebsd_file << outbuffer.rdbuf();
    ebsd_file.close();
}

void MicrostructureAnalysis::WriteEBSDDataQuaternionsSlice(const PhaseField& Phase, const int tStep,
                                                           const char Axis, const int Position, double scale)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultRawDataDir);

    stringstream outbuffer;
    outbuffer << "Index\tPhase\t";
    if (Axis != 'X') outbuffer << "X\t";
    if (Axis != 'Y') outbuffer << "Y\t";
    if (Axis != 'Z') outbuffer << "Z\t";
    outbuffer << "Quat_real\tQuat_i\tQuat_j\tQuat_k\n";

    size_t index = 1;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        if ((Axis == 'X' && i == Position) ||
            (Axis == 'Y' && j == Position) ||
            (Axis == 'Z' && k == Position))
        {
            int maj = Phase.Fields(i, j, k).majority_index();
            size_t gIdx = (maj >= 0) ? static_cast<size_t>(maj) : 0;
            size_t pIndex = (gIdx < Phase.FieldsProperties.size()) ? Phase.FieldsProperties[gIdx].Phase : 0;
            Quaternion tempQuat = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, gIdx, nullptr);

            outbuffer << index++ << "\t" << pIndex + 1 << "\t";
            if (Axis != 'X') outbuffer << i * scale << "\t";
            if (Axis != 'Y') outbuffer << j * scale << "\t";
            if (Axis != 'Z') outbuffer << k * scale << "\t";
            outbuffer << tempQuat[0] << "\t" << tempQuat[1] << "\t" << tempQuat[2] << "\t" << tempQuat[3] << "\n";
        }
    }
    STORAGE_LOOP_END

    stringstream sliceInd;
    sliceInd << Axis << "-" << Position << "_";
    string FileName = FileInterface::MakeFileName(DefaultRawDataDir, "EBSD_" + sliceInd.str(), tStep, ".dat");

    ofstream ebsd_file(FileName.c_str());
    ebsd_file << outbuffer.rdbuf();
    ebsd_file.close();
}

void MicrostructureAnalysis::WriteEBSDDataQuaternions(const PhaseField& Phase, const SymmetryVariants& SV, const int tStep, double scale)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultRawDataDir);
    string FileName = FileInterface::MakeFileName(DefaultRawDataDir, "EBSD_", tStep, ".dat");

    stringstream outbuffer;
    outbuffer << "Index\tPhase\tX\tY\tZ\tQuat_real\tQuat_i\tQuat_j\tQuat_k\n";

    size_t index = 1;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        int maj = Phase.Fields(i, j, k).majority_index();
        size_t gIdx = (maj >= 0) ? static_cast<size_t>(maj) : 0;
        size_t pIndex = (gIdx < Phase.FieldsProperties.size()) ? Phase.FieldsProperties[gIdx].Phase : 0;
        // Uses exact quaternion multiplication q_grain * q_variant (fixes legacy '+' bug!)
        Quaternion tempQuat = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, gIdx, &SV);

        outbuffer << index++ << "\t"
                  << pIndex + 1 << "\t"
                  << i * scale << "\t" << j * scale << "\t" << k * scale << "\t"
                  << tempQuat[0] << "\t" << tempQuat[1] << "\t" << tempQuat[2] << "\t" << tempQuat[3] << "\n";
    }
    STORAGE_LOOP_END

    ofstream ebsd_file(FileName.c_str());
    ebsd_file << outbuffer.rdbuf();
    ebsd_file.close();
}

void MicrostructureAnalysis::WriteEBSDDataQuaternionsSlice(const PhaseField& Phase, const SymmetryVariants& SV, const int tStep,
                                                           const char Axis, const int Position, double scale)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultRawDataDir);

    stringstream outbuffer;
    outbuffer << "Index\tPhase\t";
    if (Axis != 'X') outbuffer << "X\t";
    if (Axis != 'Y') outbuffer << "Y\t";
    if (Axis != 'Z') outbuffer << "Z\t";
    outbuffer << "Quat_real\tQuat_i\tQuat_j\tQuat_k\n";

    size_t index = 1;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        if ((Axis == 'X' && i == Position) ||
            (Axis == 'Y' && j == Position) ||
            (Axis == 'Z' && k == Position))
        {
            int maj = Phase.Fields(i, j, k).majority_index();
            size_t gIdx = (maj >= 0) ? static_cast<size_t>(maj) : 0;
            size_t pIndex = (gIdx < Phase.FieldsProperties.size()) ? Phase.FieldsProperties[gIdx].Phase : 0;
            Quaternion tempQuat = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, gIdx, &SV);

            outbuffer << index++ << "\t" << pIndex + 1 << "\t";
            if (Axis != 'X') outbuffer << i * scale << "\t";
            if (Axis != 'Y') outbuffer << j * scale << "\t";
            if (Axis != 'Z') outbuffer << k * scale << "\t";
            outbuffer << tempQuat[0] << "\t" << tempQuat[1] << "\t" << tempQuat[2] << "\t" << tempQuat[3] << "\n";
        }
    }
    STORAGE_LOOP_END

    stringstream sliceInd;
    sliceInd << Axis << "-" << Position << "_";
    string FileName = FileInterface::MakeFileName(DefaultRawDataDir, "EBSD_" + sliceInd.str(), tStep, ".dat");

    ofstream ebsd_file(FileName.c_str());
    ebsd_file << outbuffer.rdbuf();
    ebsd_file.close();
}

void MicrostructureAnalysis::WriteEBSDVTK(PhaseField& Phase, Crystallography& CR, const Settings& locSettings,
                                          EulerConventions locConvention, const int sd, const int tStep)
{
    (void)locConvention;
    dVector3 refDir = {0, 0, 1};
    if (sd == 1)      refDir = {1, 0, 0};
    else if (sd == 2) refDir = {0, 1, 0};
    else if (sd == 3) refDir = {0, 0, 1};

    Storage3D<dVector3, 0> tempRGB;
    tempRGB.Allocate(Phase.Grid, 1);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        int maj = Phase.Fields(i, j, k).majority_index();
        size_t locPF = (maj >= 0) ? static_cast<size_t>(maj) : 0;
        Quaternion q = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, locPF, nullptr);
        tempRGB(i, j, k) = CrystallographyAnalyzer::ComputeIPFColor(q, refDir, CR.CrystalSym);
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    WriteVTKRGB(tempRGB, locSettings, "sRGB" + std::to_string(sd), tStep);
}

dVector3 MicrostructureAnalysis::IPFColor(size_t sd, EulerAngles& tempEuler, Crystallography& CR)
{
    if (CR.nsym == 0) return dVector3::ZeroVector();

    dVector3 refDir = {0, 0, 1};
    if (sd == 1)      refDir = {1, 0, 0};
    else if (sd == 2) refDir = {0, 1, 0};
    else if (sd == 3) refDir = {0, 0, 1};

    const double phi1 = tempEuler.Q[0];
    const double PHI  = tempEuler.Q[1];
    const double phi2 = tempEuler.Q[2];
    if (phi1 < -2.0 * Pi || phi1 > 2.0 * Pi || PHI < 0.0 || PHI > Pi || phi2 < -2.0 * Pi || phi2 > 2.0 * Pi)
    {
        return dVector3::ZeroVector();
    }

    Quaternion q = CrystallographyAnalyzer::BungeEulerToQuaternion(phi1, PHI, phi2);
    return CrystallographyAnalyzer::ComputeIPFColor(q, refDir, CR.CrystalSym);
}

void MicrostructureAnalysis::WriteSymmetryVariantsStatistics(size_t pIndex, const PhaseField& Phase, const SymmetryVariants& SV, const int tStep)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultTextDir);
    string FileName = DefaultTextDir + "SymmetryVariantsStatistics.dat";

    if (tStep == 0)
    {
        stringstream header;
        header << std::left << std::setw(12) << "tStep";
        for (size_t n = 0; n < SV.Nvariants(pIndex); ++n)
        {
            stringstream variantN;
            variantN << "V" << n;
            header << std::right << std::setw(8) << variantN.str();
        }
        header << std::right << std::setw(10) << "Total" << "\n";

        ofstream out_file(FileName.c_str(), ios::out);
        out_file << header.rdbuf();
    }

    vector<int> Npfs(SV.Nvariants(pIndex), 0);
    vector<double> Volumes(SV.Nvariants(pIndex), 0.0);

    for (size_t n = 0; n < Phase.FieldsProperties.size(); ++n)
    {
        if (Phase.FieldsProperties[n].Exist && Phase.FieldsProperties[n].Phase == pIndex)
        {
            size_t variant = Phase.FieldsProperties[n].Variant;
            if (variant < Npfs.size())
            {
                Npfs[variant] += 1;
                Volumes[variant] += Phase.FieldsProperties[n].Volume;
            }
        }
    }

    stringstream outbuffer;
    outbuffer << std::left << std::setw(12) << tStep;
    int counter = 0;
    for (size_t n = 0; n < Npfs.size(); ++n)
    {
        counter += Npfs[n];
        outbuffer << std::right << std::setw(8) << Npfs[n];
    }
    outbuffer << std::right << std::setw(10) << counter << "\n";

    ofstream out_file(FileName.c_str(), ios::app);
    out_file << outbuffer.rdbuf();
}

void MicrostructureAnalysis::WriteGrainsStatistics(const PhaseField& Phase, const int tStep)
{
    // Bug-fixed, OpenMP/MPI-parallel replacement:
    // - Uses proper 0..N-1 indexing (STORAGE_LOOP_BEGIN) instead of 1..N+1
    // - Uses double accumulation for volumes (no integer truncation!)
    // - Captures all neighbor pairs including triple/higher junctions
    const size_t nPFs = Phase.FieldsProperties.size();

    int nThreads = 1;
#ifdef _OPENMP
    nThreads = omp_get_max_threads();
#endif

    vector<vector<double>> tVols(nThreads, vector<double>(nPFs, 0.0));
    vector<set<pair<size_t, size_t>>> tPairs(nThreads);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const NodePF& node = Phase.Fields(i, j, k);
        for (auto it = node.cbegin(); it != node.cend(); ++it)
        {
            if (it->index < nPFs) tVols[tid][it->index] += it->value;
        }
        if (node.size() >= 2)
        {
            for (auto a = node.cbegin(); a != node.cend(); ++a)
            for (auto b = a + 1; b != node.cend(); ++b)
            {
                if (a->index < nPFs && b->index < nPFs && a->value > 1.0e-4 && b->value > 1.0e-4)
                {
                    size_t g1 = min(a->index, b->index);
                    size_t g2 = max(a->index, b->index);
                    tPairs[tid].insert({g1, g2});
                }
            }
        }
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    vector<double> grainVols(nPFs, 0.0);
    set<pair<size_t, size_t>> allPairs;
    for (int t = 0; t < nThreads; ++t)
    {
        for (size_t idx = 0; idx < nPFs; ++idx) grainVols[idx] += tVols[t][idx];
        allPairs.insert(tPairs[t].begin(), tPairs[t].end());
    }
    MicrostructureUtils::MPIAllReduceSumVector(grainVols);

    vector<size_t> sumpairs(nPFs, 0);
    for (const auto& p : allPairs)
    {
        sumpairs[p.first]++;
        sumpairs[p.second]++;
    }

    size_t activeGrains = 0;
    for (size_t idx = 0; idx < nPFs; ++idx)
    {
        if (grainVols[idx] > 1.0e-6) activeGrains++;
    }

    const double AveSize = (activeGrains > 0)
                         ? (static_cast<double>(Phase.Grid.TotalNumberOfCells()) / static_cast<double>(activeGrains))
                         : 0.0;

    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(DefaultTextDir);

    ios::openmode mode = (tStep == 0) ? ios::out : ios::app;
    ofstream Fl1(DefaultTextDir + "SizeAveInfo.dat", mode);
    ofstream Fl2(DefaultTextDir + "SizeDetails.dat", mode);
    ofstream Fl3(DefaultTextDir + "NeighboInfo.dat", mode);
    Fl1.precision(10);
    Fl2.precision(10);

    Fl1 << tStep << " " << activeGrains << " " << AveSize << " " << AveSize * Phase.Grid.CellVolume() << "\n";

    Fl2 << tStep << " " << nPFs << " ";
    for (size_t i = 0; i < nPFs; ++i) Fl2 << grainVols[i] << " ";
    Fl2 << "\n";

    Fl3 << tStep << " " << nPFs << " ";
    for (size_t i = 0; i < nPFs; ++i) Fl3 << sumpairs[i] << " ";
    Fl3 << "\n";
}

dVector3 MicrostructureAnalysis::FindValuePosition(const PhaseField& Phi, size_t index, double value,
                                                   dVector3 start_position, dVector3 direction, double tolerance)
{
    if (direction.abs() < 1.0e-15) return start_position;
    direction.normalize();
    dVector3 current_position = start_position;
    double current_value = Phi.Fields.at(start_position[0], start_position[1], start_position[2]).get_value(index);
    double step = 1.0;

    double local_difference = 1.0;
    int maxIters = 10000;

    while (maxIters-- > 0 &&
           current_position[0] >= 0 && current_position[0] < Phi.Grid.Nx &&
           current_position[1] >= 0 && current_position[1] < Phi.Grid.Ny &&
           current_position[2] >= 0 && current_position[2] < Phi.Grid.Nz &&
           local_difference > tolerance)
    {
        double local_value = current_value;
        current_position += direction * step;
        if (current_position[0] < 0 || current_position[0] >= Phi.Grid.Nx ||
            current_position[1] < 0 || current_position[1] >= Phi.Grid.Ny ||
            current_position[2] < 0 || current_position[2] >= Phi.Grid.Nz)
        {
            break;
        }
        current_value = Phi.Fields.at(current_position[0], current_position[1], current_position[2]).get_value(index);
        if ((current_value < value && local_value > value) ||
            (current_value > value && local_value < value))
        {
            current_position -= direction * step;
            step *= 0.5;
            local_difference = fabs(local_value - current_value);
            current_value = local_value;
        }
    }
    return current_position;
}

} // namespace openphase
