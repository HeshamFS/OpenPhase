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

#ifndef MICROSTRUCTURE_ANALYZER_H
#define MICROSTRUCTURE_ANALYZER_H

#include "OPObject.h"
#include "Settings.h"
#include "Tools/Microstructure/MicrostructureTypes.h"
#include "Tools/Microstructure/MicrostructureUtils.h"
#include "Tools/Microstructure/GrainMorphologyAnalyzer.h"
#include "Tools/Microstructure/GrainTopologyAnalyzer.h"
#include "Tools/Microstructure/CrystallographyAnalyzer.h"
#include "Tools/Microstructure/InterfaceGeometryAnalyzer.h"
#include "Tools/Microstructure/SpatialStatisticsAnalyzer.h"
#include "Tools/Microstructure/MicrostructureTracker.h"
#include "Tools/Microstructure/CoupledFieldAnalyzer.h"
#include "Tools/Microstructure/HomogenizationAnalyzer.h"
#include "Tools/Microstructure/MicrostructureIO.h"

namespace openphase
{

class OP_EXPORTS MicrostructureAnalyzer : public OPObject
{
 public:
    MicrostructureAnalyzer() = default;
    MicrostructureAnalyzer(Settings& locSettings,
                           const std::string InputFileName = DefaultInputFileName)
    {
        Initialize(locSettings);
        ReadInput(InputFileName);
    }

    void Initialize(Settings& locSettings, std::string ObjectNameSuffix = "") override;
    void ReadInput(const std::string InputFileName) override;
    void ReadInput(std::stringstream& inp) override;

    /// Runs all enabled analysis modules, updates temporal tracking, and writes configured outputs.
    MicrostructureSnapshot Analyze(const PhaseField& Phase,
                                   const BoundaryConditions* BC = nullptr,
                                   int tStep = 0,
                                   double time = 0.0,
                                   const Crystallography* CR = nullptr,
                                   const SymmetryVariants* SV = nullptr,
                                   const Orientations* OR = nullptr,
                                   const Composition* Cx = nullptr,
                                   const ElasticProperties* EP = nullptr,
                                   const Temperature* Tx = nullptr,
                                   const MassDensity* MD = nullptr);

    /// Prints a concise executive diagnostic summary of the latest snapshot to stdout.
    void PrintSummary(const MicrostructureSnapshot& snap) const;

    MicrostructureConfig   Config;
    MicrostructureTracker  Tracker;
    MicrostructureSnapshot LastSnapshot;

 private:
    Settings*   SettingsPtr   = nullptr;
    std::string OutputBaseDir = DefaultTextDir;
    bool        SummaryHeaderWritten = false;
};

} // namespace openphase

#endif // MICROSTRUCTURE_ANALYZER_H
