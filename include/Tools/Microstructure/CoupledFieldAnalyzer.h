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

#ifndef COUPLED_FIELD_ANALYZER_H
#define COUPLED_FIELD_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "Composition.h"
#include "ElasticProperties.h"
#include "Temperature.h"
#include "MassDensity.h"
#include "BoundaryConditions.h"

namespace openphase
{

class OP_EXPORTS CoupledFieldAnalyzer
{
 public:
    /// Coupled multi-physics microstructure analysis combining PhaseField with any available
    /// Composition, ElasticProperties, Temperature, and MassDensity fields.
    static CoupledFieldSummary Analyze(const PhaseField& Phase,
                                       const Composition* Cx = nullptr,
                                       const ElasticProperties* EP = nullptr,
                                       const Temperature* Tx = nullptr,
                                       const MassDensity* MD = nullptr,
                                       const BoundaryConditions* BC = nullptr,
                                       const InterfaceGeometrySummary* geom = nullptr,
                                       const MicrostructureConfig& cfg = MicrostructureConfig());

    static void AnalyzeComposition(const PhaseField& Phase,
                                   const Composition& Cx,
                                   CoupledFieldSummary& out,
                                   const MicrostructureConfig& cfg);

    static void AnalyzeMechanics(const PhaseField& Phase,
                                 const ElasticProperties& EP,
                                 CoupledFieldSummary& out,
                                 const MicrostructureConfig& cfg);

    static void AnalyzeThermal(const PhaseField& Phase,
                               const Temperature& Tx,
                               const BoundaryConditions* BC,
                               const InterfaceGeometrySummary* geom,
                               CoupledFieldSummary& out);

    static void AnalyzeSintering(const PhaseField& Phase,
                                 const MassDensity* MD,
                                 const BoundaryConditions* BC,
                                 CoupledFieldSummary& out,
                                 const MicrostructureConfig& cfg);
};

} // namespace openphase

#endif // COUPLED_FIELD_ANALYZER_H
