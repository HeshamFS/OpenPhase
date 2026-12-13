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

#ifndef GRAIN_TOPOLOGY_ANALYZER_H
#define GRAIN_TOPOLOGY_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "BoundaryConditions.h"

namespace openphase
{

class OP_EXPORTS GrainTopologyAnalyzer
{
 public:
    /// Full topological analysis: Region Adjacency Graph, boundary segments (area, normal,
    /// planarity, curvature), triple junctions (length density, dihedral angles), quadruple
    /// points, Aboav-Weaire / Lewis / von Neumann-Mullins laws, and phase percolation/tortuosity.
    static TopologySummary Analyze(const PhaseField& Phase,
                                   const BoundaryConditions* BC = nullptr,
                                   const MorphologySummary* morphology = nullptr,
                                   const MicrostructureConfig& cfg = MicrostructureConfig());

    /// Computes geometric tortuosity along axis (0=X, 1=Y, 2=Z) through a binary mask using
    /// 26-connected (3D) / 8-connected (2D) Dijkstra shortest geodesic paths.
    /// Returns -1.0 if the mask does not percolate along that axis.
    static double ComputeGeometricTortuosity(const Storage3D<int, 0>& mask,
                                             const GridParameters& grid,
                                             int axis,
                                             const BoundaryConditions* BC = nullptr);
};

} // namespace openphase

#endif // GRAIN_TOPOLOGY_ANALYZER_H
