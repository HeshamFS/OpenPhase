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

#ifndef MICROSTRUCTURE_IO_H
#define MICROSTRUCTURE_IO_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "Crystallography.h"
#include "SymmetryVariants.h"
#include "Orientations.h"
#include "Settings.h"

#include <string>

namespace openphase
{

class OP_EXPORTS MicrostructureIO
{
 public:
    /// Exports all configured tabular CSV files (Grains, Boundaries, TripleJunctions, GSD, MAD, ISD, S2, Sk, Chords, PoleFigures, Lineage, Summary).
    static void WriteAllCSV(const MicrostructureSnapshot& snap, const std::string& outDir);

    /// Appends a single time-step row to MicrostructureSummary.csv (writes header on first call / tStep == 0).
    static void AppendSummaryCSV(const MicrostructureSnapshot& snap, const std::string& filePath, bool writeHeader);

    /// Writes a comprehensive JSON report of the snapshot.
    static void WriteJSONReport(const MicrostructureSnapshot& snap, const std::string& filePath);

    /// Writes the grain boundary Region Adjacency Graph in GraphML format (NetworkX / Gephi / PyG ready).
    static void WriteGraphML(const MicrostructureSnapshot& snap, const std::string& filePath);

    /// Writes TSL/EDAX .ang EBSD file (2D slice along sliceAxis='X'|'Y'|'Z' at slicePos, or full 2D domain).
    static void WriteEBSD_ANG(const PhaseField& Phase,
                              const std::string& filePath,
                              const Crystallography* CR = nullptr,
                              const SymmetryVariants* SV = nullptr,
                              const Orientations* OR = nullptr,
                              char sliceAxis = 'Z',
                              int slicePos = 0);

    /// Writes Oxford / Channel 5 .ctf EBSD file (2D slice or 2D domain).
    static void WriteEBSD_CTF(const PhaseField& Phase,
                              const std::string& filePath,
                              const Crystallography* CR = nullptr,
                              const SymmetryVariants* SV = nullptr,
                              const Orientations* OR = nullptr,
                              char sliceAxis = 'Z',
                              int slicePos = 0);

    /// Writes MTEX-ready quaternion + Bunge Euler .dat file (full 3D or 2D slice).
    static void WriteEBSD_MTEX(const PhaseField& Phase,
                               const std::string& filePath,
                               const SymmetryVariants* SV = nullptr,
                               const Orientations* OR = nullptr,
                               bool sliceOnly = false,
                               char sliceAxis = 'Z',
                               int slicePos = 0,
                               double scale = 1.0);

    /// Writes rich multi-field VTK .vts (GrainID, PhaseID, IPF_X/Y/Z, EquivDiameter, AspectRatio,
    /// Sphericity, Coordination, SchmidFactor, JunctionOrder, and optional KAM/GROD/GND).
    static void WriteMultiFieldVTK(const PhaseField& Phase,
                                   const Settings& locSettings,
                                   const MicrostructureSnapshot& snap,
                                   const Crystallography* CR = nullptr,
                                   const SymmetryVariants* SV = nullptr,
                                   const Orientations* OR = nullptr,
                                   const std::string& prefix = "MicrostructureAnalysis_");

    /// Extracts watertight triangle isosurface mesh of a phase (phi_p = isoValue) via Marching Tetrahedra.
    static TriangleMesh ExtractPhaseSurfaceMesh(const PhaseField& Phase,
                                                size_t phaseIdx,
                                                double isoValue = 0.5);

    /// Exports a TriangleMesh to VTK XML PolyData (.vtp).
    static void WriteSurfaceMeshVTP(const TriangleMesh& mesh, const std::string& filePath);

    /// Exports a parallel multi-piece VTK XML PolyData (.pvtp + per-rank .vtp pieces under MPI,
    /// or single .vtp when running on 1 rank).
    static void WriteParallelSurfaceMeshPVTP(const TriangleMesh& localMesh, const std::string& basePath);

    /// Exports a TriangleMesh to ASCII STL (.stl).
    static void WriteSurfaceMeshSTL(const TriangleMesh& mesh,
                                    const std::string& filePath,
                                    const std::string& solidName = "OpenPhaseInterface");

    /// Exports a 3D/2D MedialAxisSummary skeleton (nodes, polyline edges, local radii, branch orders)
    /// to VTK XML PolyData (.vtp) for ParaView visualization.
    static void WriteSkeletonVTP(const MedialAxisSummary& skel, const std::string& filePath);

    /// Creates or appends an entry (timestep, relativeFile) to a ParaView .pvd time-series collection.
    static void UpdatePVDCollection(const std::string& pvdPath,
                                    double time,
                                    const std::string& relativeFile);

    /// Exports XDMF 3.0 (.xdmf + companion binary .bin) containing GrainID, PhaseID, and
    /// InterfaceMask arrays ready for direct loading in ParaView / VisIt.
    static void WriteXDMF(const PhaseField& Phase,
                          const MicrostructureSnapshot& snap,
                          const std::string& xdmfPath);

    /// Exports a DREAM.3D container (.dream3d HDF5 when built with H5OP, or a companion
    /// .dream3d.json + raw binary bundle with FeatureIds, Phases, and Bunge Euler angles).
    static void WriteDREAM3D(const PhaseField& Phase,
                             const MicrostructureSnapshot& snap,
                             const std::string& filePath,
                             const SymmetryVariants* SV = nullptr);
};

} // namespace openphase

#endif // MICROSTRUCTURE_IO_H
