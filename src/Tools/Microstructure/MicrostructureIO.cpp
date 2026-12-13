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

#include "Tools/Microstructure/MicrostructureIO.h"
#include "Tools/Microstructure/CrystallographyAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"
#include "VTK.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>

namespace openphase
{

namespace
{
std::string MakeStepName(const std::string& dir, const std::string& stem, int tStep, const std::string& ext)
{
    std::ostringstream oss;
    oss << dir;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') oss << "/";
    oss << stem << "_" << std::setw(8) << std::setfill('0') << tStep << ext;
    return oss.str();
}

std::string LatticeSymmetryANGName(LatticeSystems sym)
{
    switch (sym)
    {
        case LatticeSystems::Cubic:        return "43";
        case LatticeSystems::Hexagonal:    return "62";
        case LatticeSystems::Tetragonal:   return "42";
        case LatticeSystems::Trigonal:     return "32";
        case LatticeSystems::Orthorhombic: return "22";
        case LatticeSystems::Monoclinic:   return "2";
        case LatticeSystems::Triclinic:
        default:                           return "1";
    }
}

int LatticeSymmetryCTFLaue(LatticeSystems sym)
{
    switch (sym)
    {
        case LatticeSystems::Cubic:        return 11; // m-3m
        case LatticeSystems::Hexagonal:    return 9;  // 6/mmm
        case LatticeSystems::Tetragonal:   return 6;  // 4/mmm
        case LatticeSystems::Trigonal:     return 7;  // -3m
        case LatticeSystems::Orthorhombic: return 3;  // mmm
        case LatticeSystems::Monoclinic:   return 2;  // 2/m
        case LatticeSystems::Triclinic:
        default:                           return 1;  // -1
    }
}

Quaternion VoxelTotalOrientation(const PhaseField& Phase, int i, int j, int k,
                                 const SymmetryVariants* SV, const Orientations* OR,
                                 size_t& outGrainID, size_t& outPhaseID)
{
    int maj = Phase.Fields(i, j, k).majority_index();
    outGrainID = (maj >= 0) ? static_cast<size_t>(maj) : 0;
    outPhaseID = (outGrainID < Phase.FieldsProperties.size()) ? Phase.FieldsProperties[outGrainID].Phase : 0;

    Quaternion q = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, outGrainID, SV);
    if (OR && OR->Quaternions.size() > 0)
    {
        Quaternion qDef = OR->Quaternions(i, j, k);
        if (qDef.length() > 1.0e-12)
        {
            q = (qDef.normalized() * q).normalized();
            q.set_rotation_matrix();
        }
    }
    return q;
}

void WriteHist1DCSV(const Histogram1D& h, const std::string& path, const std::string& xName)
{
    if (h.BinCenters.empty()) return;
    std::ofstream f(path);
    if (!f) return;
    f << std::setprecision(10);
    f << xName << "_min," << xName << "_max," << xName << "_center,count,density,cumulative\n";
    for (size_t i = 0; i < h.BinCenters.size(); ++i)
    {
        f << h.BinEdges[i] << "," << h.BinEdges[i + 1] << "," << h.BinCenters[i] << ","
          << h.Counts[i] << "," << h.Density[i] << "," << h.Cumulative[i] << "\n";
    }
}
} // anonymous namespace

void MicrostructureIO::AppendSummaryCSV(const MicrostructureSnapshot& snap, const std::string& filePath, bool writeHeader)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath, writeHeader ? std::ios::out : std::ios::app);
    if (!f) return;
    f << std::setprecision(10);

    if (writeHeader)
    {
        f << "tStep,time,active_grains,mean_diam,wmean_diam,median_diam,std_diam,max_over_mean,"
          << "mean_aspect,mean_sphericity,total_Sv,MLI_mean,ASTM_G,"
          << "num_boundaries,num_TJs,TJ_density,mean_coord,mean_dihedral_deg,AboavWeaire_a,"
          << "mean_disorientation_deg,LAGB_area_frac,HAGB_area_frac,CSL_area_frac,Sigma3_area_frac,"
          << "texture_index_J,orient_entropy,mean_Schmid,"
          << "fabric_anisotropy,mean_H,growth_exp_n,avrami_n\n";
    }

    const auto& m = snap.Morphology;
    const auto& t = snap.Topology;
    const auto& c = snap.Crystallography;
    const auto& g = snap.InterfaceGeom;
    const auto& k = snap.Tracking.Kinetics;

    f << snap.TimeStep << "," << snap.Time << ","
      << m.TotalActiveGrains << ","
      << m.DiameterStats.Mean << "," << m.DiameterStats.WeightedMean << ","
      << m.DiameterStats.D50 << "," << m.DiameterStats.StdDev << ","
      << m.SizeFit.MaxOverMean << ","
      << m.AspectRatioStats.Mean << "," << m.SphericityStats.Mean << ","
      << m.TotalSpecificSurfaceArea << ","
      << m.Intercepts.MLI_Mean << "," << m.Intercepts.ASTMGrainSizeG << ","
      << t.NumBoundaries << "," << t.NumTripleJunctions << ","
      << t.TripleJunctionLengthDensity << ","
      << t.CoordinationStats.Mean << "," << t.MeanDihedralAngleDeg << ","
      << t.Laws.AboavWeaireA << ","
      << c.MeanDisorientationDeg << ","
      << c.LAGBAreaFrac << "," << c.HAGBAreaFrac << ","
      << c.TotalCSLAreaFrac << "," << c.Sigma3AreaFrac << ","
      << c.ODF.TextureIndexJ << "," << c.ODF.OrientationEntropy << ","
      << c.SchmidStats.Mean << ","
      << g.InterfaceFabric.AnisotropyIndex << ","
      << g.ISD.MeanCurvatureStats.Mean << ","
      << k.GrowthExponentN << "," << k.AvramiExponentN << "\n";
}

void MicrostructureIO::WriteAllCSV(const MicrostructureSnapshot& snap, const std::string& outDir)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    MicrostructureUtils::EnsureDirectory(outDir);

    // 1. Per-grain morphology + orientation + coordination table
    if (snap.HasMorphology)
    {
        std::unordered_map<size_t, const GrainOrientationRecord*> orientMap;
        if (snap.HasCrystallography)
        {
            for (const auto& o : snap.Crystallography.GrainOrientations) orientMap[o.GrainID] = &o;
        }

        std::ofstream fg(MakeStepName(outDir, "Grains", snap.TimeStep, ".csv"));
        if (fg)
        {
            fg << std::setprecision(10);
            fg << "grain_id,phase,variant,parent,touches_boundary,volume_cells,volume,surface_area,surface_area_DO,"
               << "equiv_radius,equiv_diameter,cx,cy,cz,semi_a,semi_b,semi_c,aspect_ac,aspect_ab,aspect_bc,"
               << "elongation,flatness,sphericity,compactness,shape_class,coordination,"
               << "phi1_deg,Phi_deg,phi2_deg,schmid,GOS_deg,mean_KAM_deg\n";

            for (const auto& gr : snap.Morphology.Grains)
            {
                size_t coord = 0;
                if (snap.HasTopology)
                {
                    auto it = snap.Topology.CoordinationNumbers.find(gr.GrainID);
                    if (it != snap.Topology.CoordinationNumbers.end()) coord = it->second;
                }
                dVector3 eul = dVector3::ZeroVector();
                double schmid = 0.0, gos = 0.0, kam = 0.0;
                auto oit = orientMap.find(gr.GrainID);
                if (oit != orientMap.end())
                {
                    eul = oit->second->EulerBungeDeg;
                    schmid = oit->second->SchmidFactor;
                    gos = oit->second->GOSDeg;
                    kam = oit->second->MeanKAMDeg;
                }

                fg << gr.GrainID << "," << gr.PhaseIndex << "," << gr.VariantIndex << "," << gr.ParentID << ","
                   << (gr.TouchesBoundary ? 1 : 0) << ","
                   << gr.VolumeCells << "," << gr.Volume << "," << gr.SurfaceArea << "," << gr.SurfaceAreaDO << ","
                   << gr.EquivRadius << "," << gr.EquivDiameter << ","
                   << gr.Centroid[0] << "," << gr.Centroid[1] << "," << gr.Centroid[2] << ","
                   << gr.SemiAxes[0] << "," << gr.SemiAxes[1] << "," << gr.SemiAxes[2] << ","
                   << gr.AspectRatioAC << "," << gr.AspectRatioAB << "," << gr.AspectRatioBC << ","
                   << gr.Elongation << "," << gr.Flatness << "," << gr.Sphericity << "," << gr.Compactness << ","
                   << ZinggShapeName(gr.ShapeClass) << "," << coord << ","
                   << eul[0] << "," << eul[1] << "," << eul[2] << ","
                   << schmid << "," << gos << "," << kam << "\n";
            }
        }

        WriteHist1DCSV(snap.Morphology.DiameterHistogram, MakeStepName(outDir, "GSD_Diameter", snap.TimeStep, ".csv"), "diameter");
        WriteHist1DCSV(snap.Morphology.NormalizedRadiusHistogram, MakeStepName(outDir, "GSD_NormalizedR", snap.TimeStep, ".csv"), "R_over_meanR");
    }

    // 2. Boundaries & Triple Junctions
    if (snap.HasTopology)
    {
        std::ofstream fb(MakeStepName(outDir, "Boundaries", snap.TimeStep, ".csv"));
        if (fb)
        {
            fb << std::setprecision(10);
            fb << "grain_a,grain_b,phase_a,phase_b,voxels,area,nx,ny,nz,planarity,mean_curvature,"
               << "disorientation_deg,axis_x,axis_y,axis_z,csl_sigma,csl_dev_deg,tilt_deg,type\n";
            for (const auto& b : snap.Topology.Boundaries)
            {
                fb << b.GrainA << "," << b.GrainB << "," << b.PhaseA << "," << b.PhaseB << ","
                   << b.InterfaceVoxels << "," << b.Area << ","
                   << b.MeanNormal[0] << "," << b.MeanNormal[1] << "," << b.MeanNormal[2] << ","
                   << b.NormalCoherence << "," << b.MeanCurvature << ","
                   << b.DisorientationDeg << ","
                   << b.DisorientationAxis[0] << "," << b.DisorientationAxis[1] << "," << b.DisorientationAxis[2] << ","
                   << b.CSLSigma << "," << b.CSLDeviationDeg << "," << b.TiltAngleDeg << ","
                   << static_cast<int>(b.Type) << "\n";
            }
        }

        std::ofstream ft(MakeStepName(outDir, "TripleJunctions", snap.TimeStep, ".csv"));
        if (ft)
        {
            ft << std::setprecision(10);
            ft << "grain_a,grain_b,grain_c,phase_a,phase_b,phase_c,voxels,length,cx,cy,cz,"
               << "dihedral_a_deg,dihedral_b_deg,dihedral_c_deg,special_count\n";
            for (const auto& tj : snap.Topology.TripleJunctions)
            {
                ft << tj.Grains[0] << "," << tj.Grains[1] << "," << tj.Grains[2] << ","
                   << tj.Phases[0] << "," << tj.Phases[1] << "," << tj.Phases[2] << ","
                   << tj.VoxelCount << "," << tj.LineLength << ","
                   << tj.Centroid[0] << "," << tj.Centroid[1] << "," << tj.Centroid[2] << ","
                   << tj.DihedralAnglesDeg[0] << "," << tj.DihedralAnglesDeg[1] << "," << tj.DihedralAnglesDeg[2] << ","
                   << tj.SpecialBoundaryCount << "\n";
            }
        }
    }

    // 3. Crystallography histograms & Pole Figures
    if (snap.HasCrystallography)
    {
        WriteHist1DCSV(snap.Crystallography.DisorientationHistogram, MakeStepName(outDir, "MAD_AreaWeighted", snap.TimeStep, ".csv"), "angle_deg");
        WriteHist1DCSV(snap.Crystallography.TiltTwistHistogram, MakeStepName(outDir, "TiltTwist", snap.TimeStep, ".csv"), "tilt_deg");

        for (const auto& pf : snap.Crystallography.PoleFigures)
        {
            std::string cleanName = pf.FamilyName;
            for (char& ch : cleanName) if (ch == '{' || ch == '}' || ch == '/' || ch == '\\') ch = '_';
            std::ofstream fpf(MakeStepName(outDir, "PoleFigure" + cleanName, snap.TimeStep, ".csv"));
            if (!fpf) continue;
            fpf << std::setprecision(8);
            for (size_t iy = 0; iy < pf.GridSize; ++iy)
            {
                for (size_t ix = 0; ix < pf.GridSize; ++ix)
                {
                    if (ix > 0) fpf << ",";
                    fpf << pf.Intensity[iy * pf.GridSize + ix];
                }
                fpf << "\n";
            }
        }
    }

    // 4. Interface Shape Distribution (ISD)
    if (snap.HasInterfaceGeom && !snap.InterfaceGeom.ISD.Kappa1Kappa2.Counts.empty())
    {
        const auto& h2 = snap.InterfaceGeom.ISD.Kappa1Kappa2;
        std::ofstream fisd(MakeStepName(outDir, "ISD_Kappa1Kappa2", snap.TimeStep, ".csv"));
        if (fisd)
        {
            fisd << std::setprecision(10);
            fisd << "kappa2,kappa1,weight,density\n";
            for (size_t ix = 0; ix < h2.Nx; ++ix)
            for (size_t iy = 0; iy < h2.Ny; ++iy)
            {
                size_t idx = ix * h2.Ny + iy;
                if (h2.Counts[idx] > 0.0)
                    fisd << h2.XCenters[ix] << "," << h2.YCenters[iy] << "," << h2.Counts[idx] << "," << h2.Density[idx] << "\n";
            }
        }
    }

    // 5. Spatial statistics (S2, S(k), Chord lengths, RDF)
    if (snap.HasSpatialStats)
    {
        for (const auto& sc : snap.SpatialStats.Correlations)
        {
            std::string stem = "S2_P" + std::to_string(sc.PhaseA) + "_P" + std::to_string(sc.PhaseB);
            std::ofstream fs2(MakeStepName(outDir, stem, snap.TimeStep, ".csv"));
            if (!fs2) continue;
            fs2 << std::setprecision(10);
            fs2 << "radius,S2_radial,covariance\n";
            for (size_t i = 0; i < sc.Radius.size(); ++i)
                fs2 << sc.Radius[i] << "," << sc.S2_Radial[i] << "," << sc.Covariance[i] << "\n";
        }

        for (const auto& sf : snap.SpatialStats.StructureFactors)
        {
            std::string stem = "StructureFactor_P" + std::to_string(sf.PhaseIndex);
            std::ofstream fsk(MakeStepName(outDir, stem, snap.TimeStep, ".csv"));
            if (!fsk) continue;
            fsk << std::setprecision(10);
            fsk << "k,S_k,k_over_k1,scaled_Sk\n";
            for (size_t i = 0; i < sf.Wavenumber.size(); ++i)
            {
                double sk1 = (i < sf.ScaledK.size()) ? sf.ScaledK[i] : 0.0;
                double ssk = (i < sf.ScaledSk.size()) ? sf.ScaledSk[i] : 0.0;
                fsk << sf.Wavenumber[i] << "," << sf.Sk_Radial[i] << "," << sk1 << "," << ssk << "\n";
            }
        }

        for (const auto& cl : snap.SpatialStats.ChordLengths)
        {
            std::string stem = "LinealPath_P" + std::to_string(cl.PhaseIndex);
            std::ofstream flp(MakeStepName(outDir, stem, snap.TimeStep, ".csv"));
            if (!flp) continue;
            flp << std::setprecision(10);
            flp << "r,L_r\n";
            for (size_t i = 0; i < cl.LinealPathR.size(); ++i)
                flp << cl.LinealPathR[i] << "," << cl.LinealPathL[i] << "\n";
        }

        if (!snap.SpatialStats.CentroidRDF.Radius.empty())
        {
            std::ofstream frdf(MakeStepName(outDir, "CentroidRDF", snap.TimeStep, ".csv"));
            if (frdf)
            {
                frdf << std::setprecision(10);
                frdf << "r,g_r\n";
                for (size_t i = 0; i < snap.SpatialStats.CentroidRDF.Radius.size(); ++i)
                    frdf << snap.SpatialStats.CentroidRDF.Radius[i] << "," << snap.SpatialStats.CentroidRDF.g_r[i] << "\n";
            }
        }
    }

    // 6. Grain Lineage Events
    if (snap.HasTracking && !snap.Tracking.Events.empty())
    {
        std::ofstream fev(outDir + "/GrainLineage.csv");
        if (fev)
        {
            fev << std::setprecision(10);
            fev << "tStep,time,event_type,grain_id,related_grain_id,phase,last_volume,x,y,z\n";
            for (const auto& ev : snap.Tracking.Events)
            {
                const char* tName = (ev.Type == GrainEventType::Birth) ? "Birth"
                                  : (ev.Type == GrainEventType::Death) ? "Death"
                                  : (ev.Type == GrainEventType::Merge) ? "Merge" : "Split";
                fev << ev.TimeStep << "," << ev.Time << "," << tName << ","
                    << ev.GrainID << "," << ev.RelatedGrainID << "," << ev.PhaseIndex << ","
                    << ev.LastVolume << "," << ev.Position[0] << "," << ev.Position[1] << "," << ev.Position[2] << "\n";
            }
        }
    }
}

void MicrostructureIO::WriteJSONReport(const MicrostructureSnapshot& snap, const std::string& filePath)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;
    f << std::setprecision(10);

    f << "{\n";
    f << "  \"time_step\": " << snap.TimeStep << ",\n";
    f << "  \"time\": " << snap.Time << ",\n";
    f << "  \"grid\": { \"Nx\": " << snap.Grid.TotalNx << ", \"Ny\": " << snap.Grid.TotalNy
      << ", \"Nz\": " << snap.Grid.TotalNz << ", \"dx\": " << snap.Grid.dx
      << ", \"active_dim\": " << snap.Grid.Active() << " }";

    if (snap.HasMorphology)
    {
        const auto& m = snap.Morphology;
        f << ",\n  \"morphology\": {\n";
        f << "    \"active_grains\": " << m.TotalActiveGrains << ",\n";
        f << "    \"total_specific_surface_area\": " << m.TotalSpecificSurfaceArea << ",\n";
        f << "    \"diameter\": { \"mean\": " << m.DiameterStats.Mean << ", \"weighted_mean\": " << m.DiameterStats.WeightedMean
          << ", \"median\": " << m.DiameterStats.D50 << ", \"std\": " << m.DiameterStats.StdDev
          << ", \"D10\": " << m.DiameterStats.D10 << ", \"D90\": " << m.DiameterStats.D90
          << ", \"skewness\": " << m.DiameterStats.Skewness << ", \"kurtosis\": " << m.DiameterStats.ExcessKurtosis << " },\n";
        f << "    \"size_fit\": { \"lognormal_mu\": " << m.SizeFit.LogNormalMu << ", \"lognormal_sigma\": " << m.SizeFit.LogNormalSigma
          << ", \"lognormal_ks\": " << m.SizeFit.LogNormalKS << ", \"hillert_ks\": " << m.SizeFit.HillertKS
          << ", \"lsw_ks\": " << m.SizeFit.LSWKS << ", \"max_over_mean\": " << m.SizeFit.MaxOverMean
          << ", \"abnormal_frac\": " << m.SizeFit.AbnormalFraction << " },\n";
        f << "    \"shape\": { \"mean_aspect_ac\": " << m.AspectRatioStats.Mean << ", \"mean_sphericity\": " << m.SphericityStats.Mean
          << ", \"hermans_x\": " << m.HermansOrientationFactorX << ", \"hermans_y\": " << m.HermansOrientationFactorY
          << ", \"hermans_z\": " << m.HermansOrientationFactorZ
          << ", \"zingg\": { \"equiaxed\": " << m.ZinggCounts[0] << ", \"prolate\": " << m.ZinggCounts[1]
          << ", \"oblate\": " << m.ZinggCounts[2] << ", \"bladed\": " << m.ZinggCounts[3] << " } },\n";
        f << "    \"intercepts\": { \"MLI_X\": " << m.Intercepts.MLI_X << ", \"MLI_Y\": " << m.Intercepts.MLI_Y
          << ", \"MLI_Z\": " << m.Intercepts.MLI_Z << ", \"MLI_mean\": " << m.Intercepts.MLI_Mean
          << ", \"anisotropy\": " << m.Intercepts.AnisotropyRatio << ", \"ASTM_G\": " << m.Intercepts.ASTMGrainSizeG << " }\n";
        f << "  }";
    }

    if (snap.HasTopology)
    {
        const auto& t = snap.Topology;
        f << ",\n  \"topology\": {\n";
        f << "    \"num_boundaries\": " << t.NumBoundaries << ",\n";
        f << "    \"num_triple_junctions\": " << t.NumTripleJunctions << ",\n";
        f << "    \"num_quad_points\": " << t.NumQuadPoints << ",\n";
        f << "    \"tj_length_density\": " << t.TripleJunctionLengthDensity << ",\n";
        f << "    \"mean_coordination\": " << t.CoordinationStats.Mean << ",\n";
        f << "    \"mean_dihedral_deg\": " << t.MeanDihedralAngleDeg << ",\n";
        f << "    \"std_dihedral_deg\": " << t.StdDihedralAngleDeg << ",\n";
        f << "    \"aboav_weaire_a\": " << t.Laws.AboavWeaireA << ",\n";
        f << "    \"lewis_slope\": " << t.Laws.LewisSlope << ",\n";
        f << "    \"junction_J\": [" << t.JunctionJCounts[0] << ", " << t.JunctionJCounts[1]
          << ", " << t.JunctionJCounts[2] << ", " << t.JunctionJCounts[3] << "]\n";
        f << "  }";
    }

    if (snap.HasCrystallography)
    {
        const auto& c = snap.Crystallography;
        f << ",\n  \"crystallography\": {\n";
        f << "    \"mean_disorientation_deg\": " << c.MeanDisorientationDeg << ",\n";
        f << "    \"mackenzie_ks\": " << c.MackenzieKS << ",\n";
        f << "    \"lagb_area_frac\": " << c.LAGBAreaFrac << ",\n";
        f << "    \"hagb_area_frac\": " << c.HAGBAreaFrac << ",\n";
        f << "    \"total_csl_area_frac\": " << c.TotalCSLAreaFrac << ",\n";
        f << "    \"sigma3_area_frac\": " << c.Sigma3AreaFrac << ",\n";
        f << "    \"pure_tilt_area_frac\": " << c.PureTiltAreaFrac << ",\n";
        f << "    \"pure_twist_area_frac\": " << c.PureTwistAreaFrac << ",\n";
        f << "    \"texture_index_J\": " << c.ODF.TextureIndexJ << ",\n";
        f << "    \"orientation_entropy\": " << c.ODF.OrientationEntropy << ",\n";
        f << "    \"mean_schmid_factor\": " << c.SchmidStats.Mean << ",\n";
        f << "    \"deformation_available\": " << (c.Deformation.Available ? "true" : "false") << ",\n";
        f << "    \"mean_KAM_deg\": " << c.Deformation.KAMStats.Mean << ",\n";
        f << "    \"mean_GROD_deg\": " << c.Deformation.GRODStats.Mean << ",\n";
        f << "    \"mean_GND_m2\": " << c.Deformation.MeanGNDDensity;
        if (c.GBCD5D.Available)
        {
            f << ",\n    \"gbcd_5d\": { \"non_empty_bins\": " << c.GBCD5D.TotalNonEmptyBins
              << ", \"max_mrd\": " << c.GBCD5D.MaxMRD
              << ", \"anisotropy_index\": " << c.GBCD5D.AnisotropyIndex << " }";
        }
        if (c.HerringInversion.Available)
        {
            f << ",\n    \"herring_inversion\": { \"junctions_used\": " << c.HerringInversion.NumJunctionsUsed
              << ", \"residual_rms\": " << c.HerringInversion.ResidualRMS << ", \"energies\": [";
            for (size_t i = 0; i < c.HerringInversion.RelativeEnergies.size(); ++i)
            {
                const auto& he = c.HerringInversion.RelativeEnergies[i];
                f << "{ \"class\": \"" << MicrostructureUtils::EscapeJSON(he.ClassName)
                  << "\", \"rel_energy\": " << he.RelativeEnergy
                  << ", \"std_err\": " << he.StdError
                  << ", \"samples\": " << he.SampleCount << " }"
                  << (i + 1 < c.HerringInversion.RelativeEnergies.size() ? ", " : "");
            }
            f << "] }";
        }
        f << "\n  }";
    }

    if (snap.HasInterfaceGeom)
    {
        const auto& g = snap.InterfaceGeom;
        f << ",\n  \"interface_geometry\": {\n";
        f << "    \"fabric_anisotropy\": " << g.InterfaceFabric.AnisotropyIndex << ",\n";
        f << "    \"mean_curvature\": " << g.ISD.MeanCurvatureStats.Mean << ",\n";
        f << "    \"gauss_curvature\": " << g.ISD.GaussCurvatureStats.Mean << ",\n";
        f << "    \"isd_fractions\": { \"spherical\": " << g.ISD.SphericalFraction
          << ", \"cylindrical\": " << g.ISD.CylindricalFraction
          << ", \"saddle\": " << g.ISD.SaddleFraction
          << ", \"planar\": " << g.ISD.PlanarFraction << " },\n";
        f << "    \"minkowski\": [\n";
        for (size_t i = 0; i < g.PhaseMinkowski.size(); ++i)
        {
            const auto& mf = g.PhaseMinkowski[i];
            f << "      { \"phase\": " << mf.PhaseIndex << ", \"W0_V\": " << mf.W0_Volume
              << ", \"W1_S\": " << mf.W1_SurfaceArea << ", \"W2_M\": " << mf.W2_IntMeanCurv
              << ", \"W3_chi\": " << mf.W3_EulerChar << ", \"genus\": " << mf.Genus << " }"
              << (i + 1 < g.PhaseMinkowski.size() ? "," : "") << "\n";
        }
        f << "    ]";
        if (g.SmoothedMeshStats.Available)
        {
            const auto& sm = g.SmoothedMeshStats;
            f << ",\n    \"smoothed_mesh\": { \"vertices\": " << sm.NumVertices
              << ", \"triangles\": " << sm.NumTriangles
              << ", \"area\": " << sm.MeshArea
              << ", \"volume\": " << sm.MeshVolume
              << ", \"int_H\": " << sm.MeanCurvatureIntegral
              << ", \"int_K\": " << sm.GaussianCurvatureIntegral
              << ", \"euler_char\": " << sm.EulerCharMesh << " }";
        }
        if (g.MacPhersonSrolovitz.Available)
        {
            const auto& ms = g.MacPhersonSrolovitz;
            f << ",\n    \"macpherson_srolovitz\": { \"num_grains\": " << ms.Grains.size()
              << ", \"mean_width_avg\": " << ms.MeanWidthAverage
              << ", \"effective_reduced_mobility\": " << ms.EffectiveReducedMobility
              << ", \"correlation_R2\": " << ms.CorrelationR2 << " }";
        }
        f << "\n  }";
    }

    if (snap.HasTracking)
    {
        const auto& tr = snap.Tracking;
        f << ",\n  \"tracking\": {\n";
        f << "    \"births\": " << tr.TotalBirths << ", \"deaths\": " << tr.TotalDeaths << ",\n";
        f << "    \"growth_exponent_n\": " << tr.Kinetics.GrowthExponentN
          << ", \"growth_rate_k\": " << tr.Kinetics.GrowthRateK
          << ", \"growth_R2\": " << tr.Kinetics.GrowthFitR2 << ",\n";
        f << "    \"avrami_n\": " << tr.Kinetics.AvramiExponentN
          << ", \"avrami_k\": " << tr.Kinetics.AvramiRateK
          << ", \"avrami_R2\": " << tr.Kinetics.AvramiR2 << "\n";
        f << "  }";
    }

    if (snap.HasSpatialStats && !snap.SpatialStats.MedialAxes.empty())
    {
        f << ",\n  \"medial_axes\": [\n";
        for (size_t i = 0; i < snap.SpatialStats.MedialAxes.size(); ++i)
        {
            const auto& ma = snap.SpatialStats.MedialAxes[i];
            f << "    { \"phase\": " << ma.PhaseIndex
              << ", \"skeleton_voxels\": " << ma.NumSkeletonVoxels
              << ", \"endpoints\": " << ma.NumEndpoints
              << ", \"junctions\": " << ma.NumJunctions
              << ", \"edges\": " << ma.NumEdges
              << ", \"total_length\": " << ma.TotalSkeletonLength
              << ", \"specific_length\": " << ma.SpecificSkeletonLength
              << ", \"mean_coordination\": " << ma.MeanCoordination
              << ", \"mean_body_radius\": " << ma.BodyRadiusStats.Mean
              << ", \"mean_throat_radius\": " << ma.ThroatRadiusStats.Mean
              << ", \"mean_tortuosity\": " << ma.EdgeTortuosityStats.Mean << " }"
              << (i + 1 < snap.SpatialStats.MedialAxes.size() ? "," : "") << "\n";
        }
        f << "  ]";
    }

    if (snap.HasHomogenization)
    {
        const auto& h = snap.Homogenization;
        f << ",\n  \"homogenization\": {\n";
        bool needComma = false;
        if (h.HasConductivity)
        {
            const auto& k = h.Conductivity;
            f << "    \"conductivity\": { \"Kxx\": " << k.EffectiveTensor(0, 0)
              << ", \"Kyy\": " << k.EffectiveTensor(1, 1)
              << ", \"Kzz\": " << k.EffectiveTensor(2, 2)
              << ", \"Kxy\": " << k.EffectiveTensor(0, 1)
              << ", \"Kxz\": " << k.EffectiveTensor(0, 2)
              << ", \"Kyz\": " << k.EffectiveTensor(1, 2)
              << ", \"isotropic_avg\": " << k.IsotropicAverage
              << ", \"anisotropy_ratio\": " << k.AnisotropyRatio
              << ", \"wiener_lower\": " << k.WienerLower
              << ", \"wiener_upper\": " << k.WienerUpper
              << ", \"hs_lower\": " << k.HashinShtrikmanLower
              << ", \"hs_upper\": " << k.HashinShtrikmanUpper
              << ", \"iterations\": " << k.Iterations
              << ", \"residual\": " << k.FinalResidual
              << ", \"bounds_satisfied\": " << (k.BoundsSatisfied ? "true" : "false") << " }";
            needComma = true;
        }
        if (h.HasElasticity)
        {
            const auto& e = h.Elasticity;
            if (needComma) f << ",\n";
            f << "    \"elasticity\": { \"bulk_modulus\": " << e.BulkModulus
              << ", \"shear_modulus\": " << e.ShearModulus
              << ", \"youngs_modulus\": " << e.YoungsModulus
              << ", \"poissons_ratio\": " << e.PoissonsRatio
              << ", \"zener_anisotropy\": " << e.ZenerAnisotropy
              << ", \"voigt_bulk\": " << e.VoigtBulk
              << ", \"reuss_bulk\": " << e.ReussBulk
              << ", \"voigt_shear\": " << e.VoigtShear
              << ", \"reuss_shear\": " << e.ReussShear
              << ", \"hs_bulk_lower\": " << e.HSBulkLower
              << ", \"hs_bulk_upper\": " << e.HSBulkUpper
              << ", \"hs_shear_lower\": " << e.HSShearLower
              << ", \"hs_shear_upper\": " << e.HSShearUpper
              << ", \"iterations\": " << e.Iterations
              << ", \"residual\": " << e.FinalResidual
              << ", \"bounds_satisfied\": " << (e.BoundsSatisfied ? "true" : "false") << " }";
        }
        f << "\n  }";
    }

    f << "\n}\n";
}

void MicrostructureIO::WriteGraphML(const MicrostructureSnapshot& snap, const std::string& filePath)
{
    if (!MicrostructureUtils::IsRootRank() || !snap.HasTopology) return;
    std::ofstream f(filePath);
    if (!f) return;
    f << std::setprecision(8);

    f << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\">\n"
      << "  <key id=\"n_phase\" for=\"node\" attr.name=\"phase\" attr.type=\"int\"/>\n"
      << "  <key id=\"n_vol\"   for=\"node\" attr.name=\"volume\" attr.type=\"double\"/>\n"
      << "  <key id=\"n_diam\"  for=\"node\" attr.name=\"equiv_diameter\" attr.type=\"double\"/>\n"
      << "  <key id=\"n_coord\" for=\"node\" attr.name=\"coordination\" attr.type=\"int\"/>\n"
      << "  <key id=\"e_area\"  for=\"edge\" attr.name=\"area\" attr.type=\"double\"/>\n"
      << "  <key id=\"e_dis\"   for=\"edge\" attr.name=\"disorientation_deg\" attr.type=\"double\"/>\n"
      << "  <key id=\"e_csl\"   for=\"edge\" attr.name=\"csl_sigma\" attr.type=\"int\"/>\n"
      << "  <key id=\"e_tilt\"  for=\"edge\" attr.name=\"tilt_deg\" attr.type=\"double\"/>\n"
      << "  <graph id=\"GrainBoundaryNetwork\" edgedefault=\"undirected\">\n";

    std::unordered_map<size_t, const GrainMorphologyRecord*> gMap;
    if (snap.HasMorphology)
    {
        for (const auto& gr : snap.Morphology.Grains) gMap[gr.GrainID] = &gr;
    }

    for (const auto& [gid, deg] : snap.Topology.CoordinationNumbers)
    {
        size_t phase = 0;
        double vol = 0.0, diam = 0.0;
        auto it = gMap.find(gid);
        if (it != gMap.end()) { phase = it->second->PhaseIndex; vol = it->second->Volume; diam = it->second->EquivDiameter; }
        f << "    <node id=\"g" << gid << "\">\n"
          << "      <data key=\"n_phase\">" << phase << "</data>\n"
          << "      <data key=\"n_vol\">"   << vol   << "</data>\n"
          << "      <data key=\"n_diam\">"  << diam  << "</data>\n"
          << "      <data key=\"n_coord\">" << deg   << "</data>\n"
          << "    </node>\n";
    }

    size_t eId = 0;
    for (const auto& b : snap.Topology.Boundaries)
    {
        f << "    <edge id=\"e" << eId++ << "\" source=\"g" << b.GrainA << "\" target=\"g" << b.GrainB << "\">\n"
          << "      <data key=\"e_area\">" << b.Area << "</data>\n"
          << "      <data key=\"e_dis\">"  << b.DisorientationDeg << "</data>\n"
          << "      <data key=\"e_csl\">"  << b.CSLSigma << "</data>\n"
          << "      <data key=\"e_tilt\">" << b.TiltAngleDeg << "</data>\n"
          << "    </edge>\n";
    }

    f << "  </graph>\n</graphml>\n";
}

void MicrostructureIO::WriteEBSD_ANG(const PhaseField& Phase,
                                     const std::string& filePath,
                                     const Crystallography* CR,
                                     const SymmetryVariants* SV,
                                     const Orientations* OR,
                                     char sliceAxis,
                                     int slicePos)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;

    const auto& G = Phase.Grid;
    const LatticeSystems sym = CR ? CR->CrystalSym : LatticeSystems::Cubic;
    const double stepUm = G.dx * 1.0e6; // standard .ang uses micrometers

    int nCols = G.Nx, nRows = G.Ny;
    if (sliceAxis == 'X') { nCols = G.Ny; nRows = G.Nz; slicePos = std::max(0, std::min(G.Nx - 1, slicePos)); }
    else if (sliceAxis == 'Y') { nCols = G.Nx; nRows = G.Nz; slicePos = std::max(0, std::min(G.Ny - 1, slicePos)); }
    else { nCols = G.Nx; nRows = G.Ny; slicePos = std::max(0, std::min(G.Nz - 1, slicePos)); }

    f << "# TEM_PIXperUM          1.000000\n"
      << "# x-star                0.500000\n"
      << "# y-star                0.500000\n"
      << "# z-star                0.500000\n"
      << "# WorkingDistance       15.000000\n";
    for (size_t p = 0; p < std::max<size_t>(Phase.Nphases, 1); ++p)
    {
        std::string pName = (p < Phase.PhaseNames.size() && !Phase.PhaseNames[p].empty())
                          ? Phase.PhaseNames[p] : ("Phase_" + std::to_string(p + 1));
        f << "# Phase " << (p + 1) << "\n"
          << "# MaterialName  " << pName << "\n"
          << "# Formula       " << pName << "\n"
          << "# Symmetry      " << LatticeSymmetryANGName(sym) << "\n"
          << "# LatticeConstants 3.600 3.600 3.600 90.000 90.000 90.000\n";
    }
    f << "# GRID: SqrGrid\n"
      << "# XSTEP: " << std::fixed << std::setprecision(6) << stepUm << "\n"
      << "# YSTEP: " << stepUm << "\n"
      << "# NCOLS_ODD: " << nCols << "\n"
      << "# NCOLS_EVEN: " << nCols << "\n"
      << "# NROWS: " << nRows << "\n"
      << "# COLUMN_HEADERS: phi1 PHI phi2 x y IQ CI PhaseID SEM_Signal Fit\n";

    for (int r = 0; r < nRows; ++r)
    for (int c = 0; c < nCols; ++c)
    {
        int i = 0, j = 0, k = 0;
        if (sliceAxis == 'X')      { i = slicePos; j = c; k = r; }
        else if (sliceAxis == 'Y') { i = c; j = slicePos; k = r; }
        else                       { i = c; j = r; k = slicePos; }

        size_t gID = 0, pID = 0;
        Quaternion q = VoxelTotalOrientation(Phase, i, j, k, SV, OR, gID, pID);
        dVector3 eul = CrystallographyAnalyzer::QuaternionToBungeEuler(q); // radians (TSL .ang standard!)

        f << std::fixed << std::setprecision(5)
          << std::setw(10) << eul[0] << " "
          << std::setw(10) << eul[1] << " "
          << std::setw(10) << eul[2] << " "
          << std::setw(11) << (c * stepUm) << " "
          << std::setw(11) << (r * stepUm) << " "
          << "  1000.000   1.000 " << std::setw(3) << (pID + 1) << "   1   0.000\n";
    }
}

void MicrostructureIO::WriteEBSD_CTF(const PhaseField& Phase,
                                     const std::string& filePath,
                                     const Crystallography* CR,
                                     const SymmetryVariants* SV,
                                     const Orientations* OR,
                                     char sliceAxis,
                                     int slicePos)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;

    const auto& G = Phase.Grid;
    const LatticeSystems sym = CR ? CR->CrystalSym : LatticeSystems::Cubic;
    const double stepUm = G.dx * 1.0e6;

    int nCols = G.Nx, nRows = G.Ny;
    if (sliceAxis == 'X') { nCols = G.Ny; nRows = G.Nz; slicePos = std::max(0, std::min(G.Nx - 1, slicePos)); }
    else if (sliceAxis == 'Y') { nCols = G.Nx; nRows = G.Nz; slicePos = std::max(0, std::min(G.Ny - 1, slicePos)); }
    else { nCols = G.Nx; nRows = G.Ny; slicePos = std::max(0, std::min(G.Nz - 1, slicePos)); }

    f << "Channel Text File\n"
      << "Prj\tOpenPhase_EBSD\n"
      << "Author\tOpenPhase\n"
      << "JobMode\tGrid\n"
      << "XCells\t" << nCols << "\n"
      << "YCells\t" << nRows << "\n"
      << "XStep\t" << std::fixed << std::setprecision(6) << stepUm << "\n"
      << "YStep\t" << stepUm << "\n"
      << "AcqE1\t0\nAcqE2\t0\nAcqE3\t0\n"
      << "Euler angles refer to Sample Coordinate system (CS0)!\n"
      << "Phases\t" << std::max<size_t>(Phase.Nphases, 1) << "\n";

    for (size_t p = 0; p < std::max<size_t>(Phase.Nphases, 1); ++p)
    {
        std::string pName = (p < Phase.PhaseNames.size() && !Phase.PhaseNames[p].empty())
                          ? Phase.PhaseNames[p] : ("Phase_" + std::to_string(p + 1));
        f << "3.600;3.600;3.600\t90.000;90.000;90.000\t" << pName << "\t"
          << LatticeSymmetryCTFLaue(sym) << "\t0\t\t\tOpenPhase\n";
    }

    f << "Phase\tX\tY\tBands\tError\tEuler1\tEuler2\tEuler3\tMAD\tBC\tBS\n";

    for (int r = 0; r < nRows; ++r)
    for (int c = 0; c < nCols; ++c)
    {
        int i = 0, j = 0, k = 0;
        if (sliceAxis == 'X')      { i = slicePos; j = c; k = r; }
        else if (sliceAxis == 'Y') { i = c; j = slicePos; k = r; }
        else                       { i = c; j = r; k = slicePos; }

        size_t gID = 0, pID = 0;
        Quaternion q = VoxelTotalOrientation(Phase, i, j, k, SV, OR, gID, pID);
        dVector3 eulDeg = CrystallographyAnalyzer::QuaternionToBungeEuler(q) * (180.0 / Pi); // degrees (CTF standard!)

        f << (pID + 1) << "\t"
          << std::fixed << std::setprecision(4) << (c * stepUm) << "\t" << (r * stepUm)
          << "\t8\t0\t"
          << eulDeg[0] << "\t" << eulDeg[1] << "\t" << eulDeg[2]
          << "\t0.0000\t200\t200\n";
    }
}

void MicrostructureIO::WriteEBSD_MTEX(const PhaseField& Phase,
                                      const std::string& filePath,
                                      const SymmetryVariants* SV,
                                      const Orientations* OR,
                                      bool sliceOnly,
                                      char sliceAxis,
                                      int slicePos,
                                      double scale)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;

    f << "Index\tGrainID\tPhase\tX\tY\tZ\tQuat_real\tQuat_i\tQuat_j\tQuat_k\tphi1_deg\tPhi_deg\tphi2_deg\n";
    f << std::setprecision(8);

    size_t idx = 1;
    STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0)
    {
        if (sliceOnly)
        {
            if (sliceAxis == 'X' && i != slicePos) continue;
            if (sliceAxis == 'Y' && j != slicePos) continue;
            if (sliceAxis == 'Z' && k != slicePos) continue;
        }
        size_t gID = 0, pID = 0;
        Quaternion q = VoxelTotalOrientation(Phase, i, j, k, SV, OR, gID, pID);
        dVector3 eulDeg = CrystallographyAnalyzer::QuaternionToBungeEuler(q) * (180.0 / Pi);

        f << idx++ << "\t" << gID << "\t" << (pID + 1) << "\t"
          << i * scale << "\t" << j * scale << "\t" << k * scale << "\t"
          << q[0] << "\t" << q[1] << "\t" << q[2] << "\t" << q[3] << "\t"
          << eulDeg[0] << "\t" << eulDeg[1] << "\t" << eulDeg[2] << "\n";
    }
    STORAGE_LOOP_END
}

void MicrostructureIO::WriteMultiFieldVTK(const PhaseField& Phase,
                                          const Settings& locSettings,
                                          const MicrostructureSnapshot& snap,
                                          const Crystallography* CR,
                                          const SymmetryVariants* SV,
                                          const Orientations* OR,
                                          const std::string& prefix)
{
    const auto& G = Phase.Grid;
    const LatticeSystems sym = CR ? CR->CrystalSym : LatticeSystems::Cubic;

    // Build fast per-grain lookup tables
    std::unordered_map<size_t, double> gDiam, gAspect, gSpher, gSchmid;
    std::unordered_map<size_t, int>    gCoord;
    if (snap.HasMorphology)
    {
        for (const auto& gr : snap.Morphology.Grains)
        {
            gDiam  [gr.GrainID] = gr.EquivDiameter;
            gAspect[gr.GrainID] = gr.AspectRatioAC;
            gSpher [gr.GrainID] = gr.Sphericity;
        }
    }
    if (snap.HasTopology)
    {
        for (const auto& [gid, deg] : snap.Topology.CoordinationNumbers) gCoord[gid] = static_cast<int>(deg);
    }
    if (snap.HasCrystallography)
    {
        for (const auto& o : snap.Crystallography.GrainOrientations) gSchmid[o.GrainID] = o.SchmidFactor;
    }

    Storage3D<int, 0>      grainIDField, phaseIDField, juncField, coordField;
    Storage3D<double, 0>   diamField, aspectField, spherField, schmidField;
    Storage3D<dVector3, 0> ipfZField;

    grainIDField.Allocate(G, 0);
    phaseIDField.Allocate(G, 0);
    juncField.Allocate(G, 0);
    coordField.Allocate(G, 0);
    diamField.Allocate(G, 0);
    aspectField.Allocate(G, 0);
    spherField.Allocate(G, 0);
    schmidField.Allocate(G, 0);
    ipfZField.Allocate(G, 0);

    OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
    {
        size_t gID = 0, pID = 0;
        Quaternion q = VoxelTotalOrientation(Phase, i, j, k, SV, OR, gID, pID);
        grainIDField(i, j, k) = static_cast<int>(gID);
        phaseIDField(i, j, k) = static_cast<int>(pID);
        juncField   (i, j, k) = static_cast<int>(Phase.Fields(i, j, k).size());
        ipfZField   (i, j, k) = CrystallographyAnalyzer::ComputeIPFColor(q, {0, 0, 1}, sym);

        auto ic = gCoord.find(gID);  coordField(i, j, k)  = (ic != gCoord.end())  ? ic->second : 0;
        auto id = gDiam.find(gID);   diamField(i, j, k)   = (id != gDiam.end())   ? id->second : 0.0;
        auto ia = gAspect.find(gID); aspectField(i, j, k) = (ia != gAspect.end()) ? ia->second : 1.0;
        auto is = gSpher.find(gID);  spherField(i, j, k)  = (is != gSpher.end())  ? is->second : 1.0;
        auto im = gSchmid.find(gID); schmidField(i, j, k) = (im != gSchmid.end()) ? im->second : 0.0;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    std::vector<VTK::Field_t> fields;
    fields.push_back({"GrainID",        [&](int i, int j, int k){ return grainIDField(i, j, k); }});
    fields.push_back({"PhaseID",        [&](int i, int j, int k){ return phaseIDField(i, j, k); }});
    fields.push_back({"JunctionOrder",  [&](int i, int j, int k){ return juncField(i, j, k); }});
    fields.push_back({"Coordination",   [&](int i, int j, int k){ return coordField(i, j, k); }});
    fields.push_back({"EquivDiameter",  [&](int i, int j, int k){ return diamField(i, j, k); }});
    fields.push_back({"AspectRatio",    [&](int i, int j, int k){ return aspectField(i, j, k); }});
    fields.push_back({"Sphericity",     [&](int i, int j, int k){ return spherField(i, j, k); }});
    fields.push_back({"SchmidFactor",   [&](int i, int j, int k){ return schmidField(i, j, k); }});
    fields.push_back({"IPF_Z_RGB",      [&](int i, int j, int k){ return ipfZField(i, j, k); }});

    if (snap.HasCrystallography && snap.Crystallography.Deformation.Available &&
        snap.Crystallography.Deformation.KAMField.size() > 0)
    {
        const auto& def = snap.Crystallography.Deformation;
        fields.push_back({"KAM_deg",  [&](int i, int j, int k){ return def.KAMField(i, j, k); }});
        fields.push_back({"GROD_deg", [&](int i, int j, int k){ return def.GRODField(i, j, k); }});
        fields.push_back({"GND_m2",   [&](int i, int j, int k){ return def.GNDField(i, j, k); }});
    }

    MicrostructureUtils::EnsureDirectory(locSettings.VTKDir);
    std::string fname = FileInterface::MakeFileName(locSettings.VTKDir, prefix, snap.TimeStep, ".vts");
    VTK::Write(fname, locSettings, fields, 8);
}

TriangleMesh MicrostructureIO::ExtractPhaseSurfaceMesh(const PhaseField& Phase,
                                                       size_t phaseIdx,
                                                       double isoValue)
{
    // Exact ambiguity-free Marching Tetrahedra (6-tetrahedra Kuhn decomposition per voxel cube)
    TriangleMesh mesh;
    const auto& G = Phase.Grid;
    if (G.Nx < 2 || G.Ny < 2 || G.Nz < 2) return mesh;

    Storage3D<double, 0> phi;
    phi.Allocate(G, 0);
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
        phi(i, j, k) = val;
    }
    OMP_PARALLEL_STORAGE_LOOP_END

    // 8 cube corners (bit0=x, bit1=y, bit2=z)
    static const int cornerOff[8][3] = {
        {0,0,0}, {1,0,0}, {0,1,0}, {1,1,0},
        {0,0,1}, {1,0,1}, {0,1,1}, {1,1,1}
    };
    // 6-tetrahedra Kuhn decomposition sharing main diagonal (0 -> 7)
    static const int tets[6][4] = {
        {0, 1, 3, 7},
        {0, 1, 5, 7},
        {0, 2, 3, 7},
        {0, 2, 6, 7},
        {0, 4, 5, 7},
        {0, 4, 6, 7}
    };

    auto interp = [isoValue](const dVector3& p0, double v0, const dVector3& p1, double v1) -> dVector3
    {
        double denom = v1 - v0;
        double t = (std::fabs(denom) > 1.0e-12) ? ((isoValue - v0) / denom) : 0.5;
        t = std::max(0.0, std::min(1.0, t));
        return p0 * (1.0 - t) + p1 * t;
    };

    auto addTriOriented = [&](const dVector3& a, const dVector3& b, const dVector3& c, const dVector3& outDir)
    {
        size_t base = mesh.Vertices.size();
        dVector3 n = (b - a).cross(c - a);
        mesh.Vertices.push_back(a);
        if (n * outDir >= 0.0)
        {
            mesh.Vertices.push_back(b);
            mesh.Vertices.push_back(c);
        }
        else
        {
            mesh.Vertices.push_back(c);
            mesh.Vertices.push_back(b);
        }
        mesh.Triangles.push_back({base, base + 1, base + 2});
    };

    for (int k = 0; k < G.Nz - 1; ++k)
    for (int j = 0; j < G.Ny - 1; ++j)
    for (int i = 0; i < G.Nx - 1; ++i)
    {
        double cv[8];
        dVector3 cp[8];
        bool anyIn = false, anyOut = false;
        for (int c = 0; c < 8; ++c)
        {
            int ci = i + cornerOff[c][0];
            int cj = j + cornerOff[c][1];
            int ck = k + cornerOff[c][2];
            cv[c] = phi(ci, cj, ck);
            cp[c] = {(ci + G.OffsetX + 0.5) * G.dx,
                     (cj + G.OffsetY + 0.5) * G.dx,
                     (ck + G.OffsetZ + 0.5) * G.dx};
            if (cv[c] >= isoValue) anyIn = true;
            else                   anyOut = true;
        }
        if (!anyIn || !anyOut) continue;

        for (int t = 0; t < 6; ++t)
        {
            int inIdx[4], outIdx[4];
            int nIn = 0, nOut = 0;
            for (int m = 0; m < 4; ++m)
            {
                int c = tets[t][m];
                if (cv[c] >= isoValue) inIdx[nIn++]   = c;
                else                   outIdx[nOut++] = c;
            }
            if (nIn == 0 || nOut == 0) continue;

            // Consistent outward normal direction (pointing from phi >= isoValue toward phi < isoValue)
            dVector3 cIn = dVector3::ZeroVector(), cOut = dVector3::ZeroVector();
            for (int m = 0; m < nIn;  ++m) cIn  += cp[inIdx[m]];
            for (int m = 0; m < nOut; ++m) cOut += cp[outIdx[m]];
            dVector3 outDir = cOut * (1.0 / nOut) - cIn * (1.0 / nIn);

            if (nIn == 1)
            {
                int a = inIdx[0];
                dVector3 p0 = interp(cp[a], cv[a], cp[outIdx[0]], cv[outIdx[0]]);
                dVector3 p1 = interp(cp[a], cv[a], cp[outIdx[1]], cv[outIdx[1]]);
                dVector3 p2 = interp(cp[a], cv[a], cp[outIdx[2]], cv[outIdx[2]]);
                addTriOriented(p0, p1, p2, outDir);
            }
            else if (nIn == 3)
            {
                int a = outIdx[0];
                dVector3 p0 = interp(cp[a], cv[a], cp[inIdx[0]], cv[inIdx[0]]);
                dVector3 p1 = interp(cp[a], cv[a], cp[inIdx[1]], cv[inIdx[1]]);
                dVector3 p2 = interp(cp[a], cv[a], cp[inIdx[2]], cv[inIdx[2]]);
                addTriOriented(p0, p2, p1, outDir);
            }
            else // nIn == 2, nOut == 2 -> quad split into 2 triangles
            {
                int i0 = inIdx[0], i1 = inIdx[1];
                int o0 = outIdx[0], o1 = outIdx[1];
                dVector3 p00 = interp(cp[i0], cv[i0], cp[o0], cv[o0]);
                dVector3 p01 = interp(cp[i0], cv[i0], cp[o1], cv[o1]);
                dVector3 p10 = interp(cp[i1], cv[i1], cp[o0], cv[o0]);
                dVector3 p11 = interp(cp[i1], cv[i1], cp[o1], cv[o1]);
                addTriOriented(p00, p01, p11, outDir);
                addTriOriented(p00, p11, p10, outDir);
            }
        }
    }

    return mesh;
}

void MicrostructureIO::WriteSurfaceMeshVTP(const TriangleMesh& mesh, const std::string& filePath)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;
    f << std::setprecision(8);

    f << "<?xml version=\"1.0\"?>\n"
      << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
      << "  <PolyData>\n"
      << "    <Piece NumberOfPoints=\"" << mesh.Vertices.size()
      << "\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\""
      << mesh.Triangles.size() << "\">\n"
      << "      <Points>\n"
      << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (const auto& v : mesh.Vertices)
        f << "          " << v[0] << " " << v[1] << " " << v[2] << "\n";
    f << "        </DataArray>\n"
      << "      </Points>\n"
      << "      <Polys>\n"
      << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (const auto& tri : mesh.Triangles)
        f << "          " << tri[0] << " " << tri[1] << " " << tri[2] << "\n";
    f << "        </DataArray>\n"
      << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    for (size_t i = 0; i < mesh.Triangles.size(); ++i)
        f << "          " << (3 * (i + 1)) << "\n";
    f << "        </DataArray>\n"
      << "      </Polys>\n"
      << "    </Piece>\n"
      << "  </PolyData>\n"
      << "</VTKFile>\n";
}

void MicrostructureIO::WriteSurfaceMeshSTL(const TriangleMesh& mesh,
                                           const std::string& filePath,
                                           const std::string& solidName)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    std::ofstream f(filePath);
    if (!f) return;
    f << std::scientific << std::setprecision(6);
    f << "solid " << solidName << "\n";
    for (const auto& tri : mesh.Triangles)
    {
        const dVector3& a = mesh.Vertices[tri[0]];
        const dVector3& b = mesh.Vertices[tri[1]];
        const dVector3& c = mesh.Vertices[tri[2]];
        dVector3 n = (b - a).cross(c - a);
        if (n.abs() > 1.0e-18) n.normalize();
        f << "  facet normal " << n[0] << " " << n[1] << " " << n[2] << "\n"
          << "    outer loop\n"
          << "      vertex " << a[0] << " " << a[1] << " " << a[2] << "\n"
          << "      vertex " << b[0] << " " << b[1] << " " << b[2] << "\n"
          << "      vertex " << c[0] << " " << c[1] << " " << c[2] << "\n"
          << "    endloop\n"
          << "  endfacet\n";
    }
    f << "endsolid " << solidName << "\n";
}

void MicrostructureIO::WriteParallelSurfaceMeshPVTP(const TriangleMesh& localMesh,
                                                    const std::string& basePath)
{
    const int nRanks = MicrostructureUtils::MPISize();
    const int myRank = MicrostructureUtils::MPIRank();

    if (nRanks <= 1)
    {
        WriteSurfaceMeshVTP(localMesh, basePath + ".vtp");
        return;
    }

    // Write per-rank piece file directly (each rank writes its own piece)
    const std::string piecePath = basePath + "_r" + std::to_string(myRank) + ".vtp";
    {
        std::ofstream f(piecePath);
        if (f)
        {
            f << std::setprecision(8);
            f << "<?xml version=\"1.0\"?>\n"
              << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
              << "  <PolyData>\n"
              << "    <Piece NumberOfPoints=\"" << localMesh.Vertices.size()
              << "\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\""
              << localMesh.Triangles.size() << "\">\n"
              << "      <Points>\n"
              << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
            for (const auto& v : localMesh.Vertices)
                f << "          " << v[0] << " " << v[1] << " " << v[2] << "\n";
            f << "        </DataArray>\n      </Points>\n      <Polys>\n"
              << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
            for (const auto& tri : localMesh.Triangles)
                f << "          " << tri[0] << " " << tri[1] << " " << tri[2] << "\n";
            f << "        </DataArray>\n        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
            for (size_t i = 0; i < localMesh.Triangles.size(); ++i)
                f << "          " << (3 * (i + 1)) << "\n";
            f << "        </DataArray>\n      </Polys>\n    </Piece>\n  </PolyData>\n</VTKFile>\n";
        }
    }

    if (MicrostructureUtils::IsRootRank())
    {
        // Extract basename for relative Source paths in .pvtp
        std::string baseName = basePath;
        size_t pos = baseName.find_last_of("/\\");
        if (pos != std::string::npos) baseName = baseName.substr(pos + 1);

        std::ofstream pf(basePath + ".pvtp");
        if (pf)
        {
            pf << "<?xml version=\"1.0\"?>\n"
               << "<VTKFile type=\"PPolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
               << "  <PPolyData GhostLevel=\"0\">\n"
               << "    <PPoints>\n"
               << "      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n"
               << "    </PPoints>\n";
            for (int r = 0; r < nRanks; ++r)
            {
                pf << "    <Piece Source=\"" << baseName << "_r" << r << ".vtp\"/>\n";
            }
            pf << "  </PPolyData>\n"
               << "</VTKFile>\n";
        }
    }
}

void MicrostructureIO::WriteSkeletonVTP(const MedialAxisSummary& skel, const std::string& filePath)
{
    if (!MicrostructureUtils::IsRootRank() || !skel.Available) return;
    std::ofstream f(filePath);
    if (!f) return;
    f << std::setprecision(8);

    std::vector<dVector3> pts;
    std::vector<std::vector<size_t>> lines;
    std::vector<int> lineOrders;
    std::vector<double> lineMinR, lineMeanR, lineTort;

    for (const auto& e : skel.Edges)
    {
        if (e.PathPoints.size() < 2) continue;
        std::vector<size_t> conn;
        conn.reserve(e.PathPoints.size());
        for (const auto& p : e.PathPoints)
        {
            conn.push_back(pts.size());
            pts.push_back(p);
        }
        lines.push_back(std::move(conn));
        lineOrders.push_back(e.BranchOrder);
        lineMinR.push_back(e.MinRadius);
        lineMeanR.push_back(e.MeanRadius);
        lineTort.push_back(e.Tortuosity);
    }

    f << "<?xml version=\"1.0\"?>\n"
      << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
      << "  <PolyData>\n"
      << "    <Piece NumberOfPoints=\"" << pts.size()
      << "\" NumberOfVerts=\"0\" NumberOfLines=\"" << lines.size()
      << "\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
      << "      <CellData Scalars=\"ThroatRadius\">\n"
      << "        <DataArray type=\"Float64\" Name=\"ThroatRadius\" format=\"ascii\">\n";
    for (double v : lineMinR) f << "          " << v << "\n";
    f << "        </DataArray>\n"
      << "        <DataArray type=\"Float64\" Name=\"MeanRadius\" format=\"ascii\">\n";
    for (double v : lineMeanR) f << "          " << v << "\n";
    f << "        </DataArray>\n"
      << "        <DataArray type=\"Float64\" Name=\"Tortuosity\" format=\"ascii\">\n";
    for (double v : lineTort) f << "          " << v << "\n";
    f << "        </DataArray>\n"
      << "        <DataArray type=\"Int32\" Name=\"BranchOrder\" format=\"ascii\">\n";
    for (int v : lineOrders) f << "          " << v << "\n";
    f << "        </DataArray>\n"
      << "      </CellData>\n"
      << "      <Points>\n"
      << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (const auto& p : pts) f << "          " << p[0] << " " << p[1] << " " << p[2] << "\n";
    f << "        </DataArray>\n"
      << "      </Points>\n"
      << "      <Lines>\n"
      << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (const auto& l : lines)
    {
        f << "          ";
        for (size_t id : l) f << id << " ";
        f << "\n";
    }
    f << "        </DataArray>\n"
      << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    size_t accOff = 0;
    for (const auto& l : lines)
    {
        accOff += l.size();
        f << "          " << accOff << "\n";
    }
    f << "        </DataArray>\n"
      << "      </Lines>\n"
      << "    </Piece>\n"
      << "  </PolyData>\n"
      << "</VTKFile>\n";
}

void MicrostructureIO::UpdatePVDCollection(const std::string& pvdPath,
                                           double time,
                                           const std::string& relativeFile)
{
    if (!MicrostructureUtils::IsRootRank()) return;

    // Parse existing DataSet lines (avoiding duplicates of relativeFile)
    std::vector<std::string> entries;
    {
        std::ifstream in(pvdPath);
        std::string line;
        while (std::getline(in, line))
        {
            if (line.find("<DataSet ") != std::string::npos &&
                line.find("file=\"" + relativeFile + "\"") == std::string::npos)
            {
                entries.push_back(line);
            }
        }
    }

    std::ostringstream newLine;
    newLine << std::setprecision(10)
            << "    <DataSet timestep=\"" << time
            << "\" group=\"\" part=\"0\" file=\"" << relativeFile << "\"/>";
    entries.push_back(newLine.str());

    std::ofstream out(pvdPath);
    if (!out) return;
    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        << "  <Collection>\n";
    for (const auto& e : entries) out << e << "\n";
    out << "  </Collection>\n"
        << "</VTKFile>\n";
}

void MicrostructureIO::WriteXDMF(const PhaseField& Phase,
                                 const MicrostructureSnapshot& snap,
                                 const std::string& xdmfPath)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    const auto& G = Phase.Grid;
    const size_t N = static_cast<size_t>(G.Nx) * static_cast<size_t>(G.Ny) * static_cast<size_t>(G.Nz);
    if (N == 0) return;

    // Companion raw binary files (Z-Y-X C-order matching XDMF 3DCoRectMesh convention)
    std::string stem = xdmfPath;
    if (stem.size() > 5 && stem.substr(stem.size() - 5) == ".xdmf")
        stem = stem.substr(0, stem.size() - 5);

    std::string gidPath   = stem + "_GrainID.bin";
    std::string pidPath   = stem + "_PhaseID.bin";
    std::string ifcPath   = stem + "_Interface.bin";

    auto baseOf = [](const std::string& p) -> std::string
    {
        size_t pos = p.find_last_of("/\\");
        return (pos == std::string::npos) ? p : p.substr(pos + 1);
    };

    std::vector<int32_t> gidBuf(N, 0);
    std::vector<int32_t> pidBuf(N, 0);
    std::vector<double>  ifcBuf(N, 0.0);

    size_t idx = 0;
    for (int k = 0; k < G.Nz; ++k)
    for (int j = 0; j < G.Ny; ++j)
    for (int i = 0; i < G.Nx; ++i, ++idx)
    {
        int g = Phase.Fields(i, j, k).majority_index();
        gidBuf[idx] = static_cast<int32_t>(g);
        if (g >= 0 && static_cast<size_t>(g) < Phase.FieldsProperties.size())
            pidBuf[idx] = static_cast<int32_t>(Phase.FieldsProperties[g].Phase);
        ifcBuf[idx] = (Phase.Fields(i, j, k).size() >= 2) ? 1.0 : 0.0;
    }

    {
        std::ofstream f(gidPath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(gidBuf.data()), static_cast<std::streamsize>(N * sizeof(int32_t)));
    }
    {
        std::ofstream f(pidPath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pidBuf.data()), static_cast<std::streamsize>(N * sizeof(int32_t)));
    }
    {
        std::ofstream f(ifcPath, std::ios::binary);
        f.write(reinterpret_cast<const char*>(ifcBuf.data()), static_cast<std::streamsize>(N * sizeof(double)));
    }

    std::ofstream xf(xdmfPath);
    if (!xf) return;
    xf << std::setprecision(10);
    xf << "<?xml version=\"1.0\" ?>\n"
       << "<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>\n"
       << "<Xdmf Version=\"3.0\">\n"
       << "  <Domain>\n"
       << "    <Grid Name=\"OpenPhaseMicrostructure\" GridType=\"Uniform\">\n"
       << "      <Time Value=\"" << snap.Time << "\" />\n"
       << "      <Topology TopologyType=\"3DCoRectMesh\" Dimensions=\""
       << (G.Nz + 1) << " " << (G.Ny + 1) << " " << (G.Nx + 1) << "\" />\n"
       << "      <Geometry GeometryType=\"ORIGIN_DXDYDZ\">\n"
       << "        <DataItem Dimensions=\"3\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">\n"
       << "          0.0 0.0 0.0\n"
       << "        </DataItem>\n"
       << "        <DataItem Dimensions=\"3\" NumberType=\"Float\" Precision=\"8\" Format=\"XML\">\n"
       << "          " << G.dx << " " << G.dx << " " << G.dx << "\n"
       << "        </DataItem>\n"
       << "      </Geometry>\n"
       << "      <Attribute Name=\"GrainID\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
       << "        <DataItem Dimensions=\"" << G.Nz << " " << G.Ny << " " << G.Nx
       << "\" NumberType=\"Int\" Precision=\"4\" Format=\"Binary\" Endian=\"Little\">"
       << baseOf(gidPath) << "</DataItem>\n"
       << "      </Attribute>\n"
       << "      <Attribute Name=\"PhaseID\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
       << "        <DataItem Dimensions=\"" << G.Nz << " " << G.Ny << " " << G.Nx
       << "\" NumberType=\"Int\" Precision=\"4\" Format=\"Binary\" Endian=\"Little\">"
       << baseOf(pidPath) << "</DataItem>\n"
       << "      </Attribute>\n"
       << "      <Attribute Name=\"InterfaceMask\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
       << "        <DataItem Dimensions=\"" << G.Nz << " " << G.Ny << " " << G.Nx
       << "\" NumberType=\"Float\" Precision=\"8\" Format=\"Binary\" Endian=\"Little\">"
       << baseOf(ifcPath) << "</DataItem>\n"
       << "      </Attribute>\n"
       << "    </Grid>\n"
       << "  </Domain>\n"
       << "</Xdmf>\n";
}

void MicrostructureIO::WriteDREAM3D(const PhaseField& Phase,
                                    const MicrostructureSnapshot& snap,
                                    const std::string& filePath,
                                    const SymmetryVariants* SV)
{
    if (!MicrostructureUtils::IsRootRank()) return;
    const auto& G = Phase.Grid;
    const size_t N = static_cast<size_t>(G.Nx) * static_cast<size_t>(G.Ny) * static_cast<size_t>(G.Nz);
    if (N == 0) return;

    // Prepare standard DREAM.3D ImageDataContainer arrays:
    //   CellData/FeatureIds (Int32, 1-based), CellData/Phases (Int32, 1-based),
    //   CellData/EulerAngles (Float32[3], Bunge radians)
    std::vector<int32_t> featureIds(N, 0);
    std::vector<int32_t> phases(N, 1);
    std::vector<float>   eulers(3 * N, 0.0f);

    const size_t nFields = Phase.FieldsProperties.size();
    std::vector<dVector3> grainEul(nFields, dVector3::ZeroVector());
    for (size_t idx = 0; idx < nFields; ++idx)
    {
        Quaternion q = CrystallographyAnalyzer::EffectiveGrainOrientation(Phase, idx, SV);
        grainEul[idx] = CrystallographyAnalyzer::QuaternionToBungeEuler(q);
    }

    size_t pos = 0;
    for (int k = 0; k < G.Nz; ++k)
    for (int j = 0; j < G.Ny; ++j)
    for (int i = 0; i < G.Nx; ++i, ++pos)
    {
        int g = Phase.Fields(i, j, k).majority_index();
        if (g >= 0 && static_cast<size_t>(g) < nFields)
        {
            featureIds[pos] = static_cast<int32_t>(g + 1); // DREAM.3D 1-based feature IDs
            phases[pos]     = static_cast<int32_t>(Phase.FieldsProperties[g].Phase + 1);
            eulers[3 * pos + 0] = static_cast<float>(grainEul[g][0]);
            eulers[3 * pos + 1] = static_cast<float>(grainEul[g][1]);
            eulers[3 * pos + 2] = static_cast<float>(grainEul[g][2]);
        }
    }

    // Write companion DREAM.3D schema descriptor + raw binary datasets (convertible 1:1 to HDF5
    // via h5py / OpenPhase Python toolkit, or direct HDF5 when built with H5OP).
    std::string stem = filePath;
    if (stem.size() > 8 && stem.substr(stem.size() - 8) == ".dream3d")
        stem = stem.substr(0, stem.size() - 8);

    std::string featBin  = stem + "_FeatureIds.bin";
    std::string phaseBin = stem + "_Phases.bin";
    std::string eulBin   = stem + "_EulerAngles.bin";
    std::string metaJson = stem + ".dream3d.json";

    {
        std::ofstream f(featBin, std::ios::binary);
        f.write(reinterpret_cast<const char*>(featureIds.data()), static_cast<std::streamsize>(N * sizeof(int32_t)));
    }
    {
        std::ofstream f(phaseBin, std::ios::binary);
        f.write(reinterpret_cast<const char*>(phases.data()), static_cast<std::streamsize>(N * sizeof(int32_t)));
    }
    {
        std::ofstream f(eulBin, std::ios::binary);
        f.write(reinterpret_cast<const char*>(eulers.data()), static_cast<std::streamsize>(3 * N * sizeof(float)));
    }

    auto baseOf = [](const std::string& p) -> std::string
    {
        size_t s = p.find_last_of("/\\");
        return (s == std::string::npos) ? p : p.substr(s + 1);
    };

    std::ofstream jf(metaJson);
    if (jf)
    {
        jf << std::setprecision(10);
        jf << "{\n"
           << "  \"format\": \"OpenPhase_DREAM3D_Bundle_v1\",\n"
           << "  \"DataContainerName\": \"ImageDataContainer\",\n"
           << "  \"TimeStep\": " << snap.TimeStep << ",\n"
           << "  \"Time\": " << snap.Time << ",\n"
           << "  \"Dimensions\": [" << G.Nx << ", " << G.Ny << ", " << G.Nz << "],\n"
           << "  \"Spacing\": [" << G.dx << ", " << G.dx << ", " << G.dx << "],\n"
           << "  \"Origin\": [0.0, 0.0, 0.0],\n"
           << "  \"CellData\": {\n"
           << "    \"FeatureIds\": { \"file\": \"" << baseOf(featBin) << "\", \"dtype\": \"int32\", \"components\": 1 },\n"
           << "    \"Phases\": { \"file\": \"" << baseOf(phaseBin) << "\", \"dtype\": \"int32\", \"components\": 1 },\n"
           << "    \"EulerAngles\": { \"file\": \"" << baseOf(eulBin) << "\", \"dtype\": \"float32\", \"components\": 3, \"units\": \"radians_Bunge_ZXZ\" }\n"
           << "  }\n"
           << "}\n";
    }
}

} // namespace openphase
