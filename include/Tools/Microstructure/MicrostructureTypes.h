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

#ifndef MICROSTRUCTURE_TYPES_H
#define MICROSTRUCTURE_TYPES_H

#include "Includes.h"
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace openphase
{

// ============================================================================
// Common Statistical & Histogram Containers
// ============================================================================

struct Histogram1D
{
    std::vector<double> BinEdges;     ///< Size = N + 1
    std::vector<double> BinCenters;   ///< Size = N
    std::vector<double> Counts;       ///< Raw or weighted counts, size = N
    std::vector<double> Density;      ///< Normalized PDF (integral = 1), size = N
    std::vector<double> Cumulative;   ///< Normalized CDF in [0, 1], size = N
    double TotalWeight = 0.0;
};

struct Histogram2D
{
    std::vector<double> XEdges;       ///< Size = Nx + 1
    std::vector<double> YEdges;       ///< Size = Ny + 1
    std::vector<double> XCenters;     ///< Size = Nx
    std::vector<double> YCenters;     ///< Size = Ny
    std::vector<double> Counts;       ///< Row-major [ix * Ny + iy]
    std::vector<double> Density;      ///< Normalized 2D PDF
    size_t Nx = 0;
    size_t Ny = 0;
    double TotalWeight = 0.0;
};

struct DistributionStats
{
    size_t Count          = 0;
    double Mean           = 0.0;
    double WeightedMean   = 0.0;      ///< Volume- or area-weighted mean
    double GeometricMean  = 0.0;
    double StdDev         = 0.0;
    double Variance       = 0.0;
    double CoeffOfVar     = 0.0;      ///< StdDev / Mean
    double Skewness       = 0.0;
    double ExcessKurtosis = 0.0;
    double Min            = 0.0;
    double Max            = 0.0;
    double D10            = 0.0;
    double D25            = 0.0;
    double D50            = 0.0;      ///< Median
    double D75            = 0.0;
    double D90            = 0.0;
    double D95            = 0.0;
    double D99            = 0.0;
    double Span           = 0.0;      ///< (D90 - D10) / D50
    double IQR            = 0.0;      ///< D75 - D25
};

struct DistributionFit
{
    double LogNormalMu        = 0.0;  ///< Mean of ln(x)
    double LogNormalSigma     = 0.0;  ///< StdDev of ln(x)
    double LogNormalKS        = 0.0;  ///< Kolmogorov-Smirnov distance to log-normal CDF
    double RayleighScale      = 0.0;  ///< Scale parameter sigma
    double RayleighKS         = 0.0;  ///< KS distance to Rayleigh CDF
    double HillertKS          = 0.0;  ///< KS distance to theoretical Hillert (2D/3D) CDF
    double LSWKS              = 0.0;  ///< KS distance to LSW Ostwald ripening CDF
    double MaxOverMean        = 0.0;  ///< R_max / <R> (abnormal grain growth metric)
    double AbnormalFraction   = 0.0;  ///< Number fraction with R > 2.5 <R>
    double AbnormalVolFrac    = 0.0;  ///< Volume fraction with R > 2.5 <R>
};

// ============================================================================
// Module 1: Grain Morphology, Size & Shape
// ============================================================================

enum class ZinggShapeClass : int
{
    Equiaxed = 0,   ///< b/a >= 2/3 and c/b >= 2/3
    Prolate  = 1,   ///< b/a <  2/3 and c/b >= 2/3 (rod / columnar)
    Oblate   = 2,   ///< b/a >= 2/3 and c/b <  2/3 (plate / disk)
    Bladed   = 3    ///< b/a <  2/3 and c/b <  2/3 (lath / blade)
};

inline std::string ZinggShapeName(ZinggShapeClass c)
{
    switch (c)
    {
        case ZinggShapeClass::Equiaxed: return "Equiaxed";
        case ZinggShapeClass::Prolate:  return "Prolate";
        case ZinggShapeClass::Oblate:   return "Oblate";
        case ZinggShapeClass::Bladed:   return "Bladed";
        default:                        return "Unknown";
    }
}

struct GrainMorphologyRecord
{
    size_t GrainID            = 0;
    size_t PhaseIndex         = 0;
    size_t VariantIndex       = 0;
    size_t ParentID           = 0;
    bool   Exists             = false;
    bool   TouchesBoundary    = false; ///< Touches non-periodic domain boundary

    // Volumetric & interfacial metrics (in physical units unless noted)
    double VolumeCells        = 0.0;  ///< Integral of phi_alpha in grid cells
    double MajorityCells      = 0.0;  ///< Number of voxels where alpha is majority
    double Volume             = 0.0;  ///< Physical volume (3D), area (2D), length (1D)
    double SurfaceArea        = 0.0;  ///< Diffuse gradient surface area integral |grad phi| dV
    double SurfaceAreaDO      = 0.0;  ///< Double-obstacle surface area integral
    double EquivRadius        = 0.0;  ///< Equivalent spherical/circular radius
    double EquivDiameter      = 0.0;  ///< 2 * EquivRadius

    // Periodic-aware centroid & gyration / ellipsoid descriptors
    dVector3   Centroid       = dVector3::ZeroVector(); ///< Physical coordinates
    dMatrix3x3 GyrationTensor = dMatrix3x3::ZeroTensor();
    dVector3   SemiAxes       = dVector3::ZeroVector(); ///< Principal semi-axes a >= b >= c
    dVector3   MajorAxis      = {1.0, 0.0, 0.0};
    dVector3   MediumAxis     = {0.0, 1.0, 0.0};
    dVector3   MinorAxis      = {0.0, 0.0, 1.0};

    // Dimensionless shape metrics
    double AspectRatioAC      = 1.0;  ///< a / c (or a / b in 2D)
    double AspectRatioAB      = 1.0;  ///< a / b
    double AspectRatioBC      = 1.0;  ///< b / c
    double Elongation         = 0.0;  ///< 1 - b/a
    double Flatness           = 0.0;  ///< 1 - c/b
    double Sphericity         = 1.0;  ///< 3D Wadell sphericity / 2D circularity
    double Compactness        = 1.0;  ///< Isoperimetric quotient
    double FeretMin           = 0.0;  ///< Minimum bounding-box / axis extent
    double FeretMax           = 0.0;  ///< Maximum bounding-box / axis extent
    dVector3 BoundingBoxSize  = dVector3::ZeroVector();
    ZinggShapeClass ShapeClass = ZinggShapeClass::Equiaxed;
};

struct LinearInterceptStats
{
    double MLI_X              = 0.0;  ///< Mean linear intercept along X (physical)
    double MLI_Y              = 0.0;  ///< Mean linear intercept along Y (physical)
    double MLI_Z              = 0.0;  ///< Mean linear intercept along Z (physical)
    double MLI_Mean           = 0.0;  ///< Harmonic / geometric mean across active axes
    double AnisotropyRatio    = 1.0;  ///< max(MLI) / min(MLI) across active axes
    double ASTMGrainSizeG     = 0.0;  ///< ASTM E112 G = -3.2877 - 6.643856*log10(MLI_mm)
    size_t TotalInterceptsX   = 0;
    size_t TotalInterceptsY   = 0;
    size_t TotalInterceptsZ   = 0;
    Histogram1D ChordHistogram;
};

struct ConnectedComponentRecord
{
    size_t ComponentID        = 0;
    size_t PhaseIndex         = 0;
    size_t VoxelCount         = 0;
    double Volume             = 0.0;
    double EquivDiameter      = 0.0;
    dVector3 Centroid         = dVector3::ZeroVector();
    bool SpansX               = false;
    bool SpansY               = false;
    bool SpansZ               = false;
    bool TouchesBoundary      = false;
};

struct ConnectedComponentResult
{
    size_t NumComponents      = 0;
    std::vector<ConnectedComponentRecord> Components;
    Storage3D<int, 0> Labels;         ///< 0 = background, 1..N = component ID
    bool PercolatesX          = false;
    bool PercolatesY          = false;
    bool PercolatesZ          = false;
    double GiantComponentFrac = 0.0;
};

struct MorphologySummary
{
    int    ActiveDimensions   = 3;
    size_t TotalActiveGrains  = 0;
    std::vector<size_t> GrainsPerPhase;
    std::vector<double> PhaseVolumeFractions;
    std::vector<double> PhaseSpecificSurfaceArea; ///< S_V per phase [1/m]
    double TotalSpecificSurfaceArea = 0.0;        ///< Total grain/phase boundary area / volume

    std::vector<GrainMorphologyRecord> Grains;
    DistributionStats DiameterStats;
    DistributionStats VolumeStats;
    DistributionStats AspectRatioStats;
    DistributionStats SphericityStats;
    DistributionFit   SizeFit;
    Histogram1D       NormalizedRadiusHistogram;  ///< R / <R>
    Histogram1D       DiameterHistogram;

    // Morphological texture (elongation alignment)
    dMatrix3x3 MorphologicalOrientationTensor = dMatrix3x3::ZeroTensor();
    dVector3   PreferredElongationDir         = {0.0, 0.0, 1.0};
    double     HermansOrientationFactorX      = 0.0;
    double     HermansOrientationFactorY      = 0.0;
    double     HermansOrientationFactorZ      = 0.0;
    std::array<size_t, 4> ZinggCounts         = {0, 0, 0, 0};

    LinearInterceptStats Intercepts;
};

// ============================================================================
// Module 2: Grain Boundary Network, Junctions & Topology
// ============================================================================

enum class BoundaryType : int
{
    Unknown    = 0,
    LAGB       = 1,   ///< Same phase, misorientation < 15 deg
    HAGB       = 2,   ///< Same phase, misorientation >= 15 deg
    CSL        = 3,   ///< Same phase, matches CSL Sigma <= maxSigma
    Interphase = 4    ///< Different thermodynamic phases
};

struct BoundarySegment
{
    size_t GrainA             = 0;
    size_t GrainB             = 0;
    size_t PhaseA             = 0;
    size_t PhaseB             = 0;
    size_t InterfaceVoxels    = 0;
    double Area               = 0.0;  ///< Physical area (3D) or length (2D)
    dVector3 MeanNormal       = dVector3::ZeroVector(); ///< Unit normal A -> B
    double NormalCoherence    = 0.0;  ///< |sum(n dS)| / sum(dS) in [0, 1] (planarity)
    double MeanCurvature      = 0.0;  ///< Area-weighted mean curvature H
    double DisorientationDeg  = 0.0;  ///< Populated by CrystallographyAnalyzer
    dVector3 DisorientationAxis = {0.0, 0.0, 1.0};
    int    CSLSigma           = 0;    ///< 0 = general/random, 3,5,7,... = CSL
    double CSLDeviationDeg    = 0.0;
    double TiltAngleDeg       = 0.0;  ///< 90 = pure tilt, 0 = pure twist
    BoundaryType Type         = BoundaryType::Unknown;
};

struct TripleJunctionRecord
{
    std::array<size_t, 3> Grains = {0, 0, 0};
    std::array<size_t, 3> Phases = {0, 0, 0};
    size_t VoxelCount            = 0;
    double LineLength            = 0.0; ///< Approximate physical length (3D) or 1.0 (2D)
    dVector3 Centroid            = dVector3::ZeroVector();
    std::array<double, 3> DihedralAnglesDeg = {120.0, 120.0, 120.0};
    int SpecialBoundaryCount     = 0;   ///< J0, J1, J2, J3 (number of CSL boundaries)
};

struct QuadruplePointRecord
{
    std::vector<size_t> Grains;
    size_t VoxelCount         = 0;
    dVector3 Centroid         = dVector3::ZeroVector();
};

struct TopologicalLaws
{
    double MeanCoordination   = 0.0;  ///< <F> in 3D or <N> in 2D
    double VarCoordination    = 0.0;  ///< mu_2(F)
    double AboavWeaireA       = 0.0;  ///< Fitted 'a' in n*m(n) = (F0 - a)*n + (F0*a + mu_2)
    double AboavWeaireR2      = 0.0;
    double LewisSlope         = 0.0;  ///< Linear fit of V/<V> vs n
    double LewisIntercept     = 0.0;
    double LewisR2            = 0.0;
    double VonNeumannCorr     = 0.0;  ///< Correlation between dA/dt and (n - 6)
    std::map<size_t, double> MeanNeighborFacesByFaces; ///< n -> m(n)
    std::map<size_t, double> MeanVolumeByFaces;        ///< n -> <V(n)>
};

struct PercolationStats
{
    size_t TargetPhase        = 0;
    bool   PercolatesX        = false;
    bool   PercolatesY        = false;
    bool   PercolatesZ        = false;
    size_t NumClusters        = 0;
    double GiantClusterFrac   = 0.0;  ///< Fraction of target phase in largest cluster
    double TortuosityX        = -1.0; ///< Geodesic / Euclidean length (-1 if non-percolating)
    double TortuosityY        = -1.0;
    double TortuosityZ        = -1.0;
};

struct TopologySummary
{
    size_t NumBoundaries      = 0;
    size_t NumTripleJunctions = 0;
    size_t NumQuadPoints      = 0;
    double TripleJunctionLengthDensity = 0.0; ///< L_V [1/m^2] in 3D or N_A [1/m^2] in 2D
    double QuadPointNumberDensity      = 0.0; ///< N_V [1/m^3]
    double MeanDihedralAngleDeg        = 120.0;
    double StdDihedralAngleDeg         = 0.0;
    std::array<size_t, 4> JunctionJCounts = {0, 0, 0, 0}; ///< J0, J1, J2, J3

    std::vector<BoundarySegment>      Boundaries;
    std::vector<TripleJunctionRecord> TripleJunctions;
    std::vector<QuadruplePointRecord> QuadruplePoints;
    std::map<size_t, std::vector<size_t>> AdjacencyList; ///< GrainID -> neighbor GrainIDs
    std::map<size_t, size_t> CoordinationNumbers;        ///< GrainID -> degree
    DistributionStats CoordinationStats;
    Histogram1D       CoordinationHistogram;
    Histogram1D       DihedralAngleHistogram;
    TopologicalLaws   Laws;
    std::vector<PercolationStats> PhasePercolation;
};

// ============================================================================
// Module 3: Crystallography, Texture & GBCD
// ============================================================================

struct CSLMatch
{
    int    Sigma              = 0;    ///< 0 = not CSL
    double DeviationDeg       = 0.0;
    double MaxAllowedDeg      = 0.0;
    dVector3 IdealAxis        = {0.0, 0.0, 1.0};
    double IdealAngleDeg      = 0.0;
    std::string Label;                ///< e.g. "Sigma3", "Sigma13a"
};

struct GrainOrientationRecord
{
    size_t     GrainID        = 0;
    size_t     PhaseIndex     = 0;
    Quaternion MeanOrientation;       ///< Effective orientation (incl. variant)
    dVector3   EulerBungeDeg  = dVector3::ZeroVector(); ///< (phi1, Phi, phi2) in deg
    dVector3   IPFColorX      = dVector3::ZeroVector();
    dVector3   IPFColorY      = dVector3::ZeroVector();
    dVector3   IPFColorZ      = dVector3::ZeroVector();
    double     GOSDeg         = 0.0;  ///< Grain Orientation Spread [deg]
    double     MeanKAMDeg     = 0.0;  ///< Mean Kernel Average Misorientation [deg]
    double     MeanGRODDeg    = 0.0;  ///< Mean Grain Reference Orientation Deviation [deg]
    double     SchmidFactor   = 0.0;  ///< Max Schmid factor for configured load direction
    int        ActiveSlipIdx  = -1;
};

struct TextureComponentFraction
{
    std::string Name;
    double VolumeFraction     = 0.0;
    double ToleranceDeg       = 15.0;
};

struct PoleFigureData
{
    std::string FamilyName;           ///< e.g. "{100}", "{110}", "{111}"
    size_t GridSize           = 36;   ///< GridSize x GridSize equal-area projection in [-1, 1]^2
    std::vector<double> Intensity;    ///< MRD (Multiples of Random Distribution), GridSize^2
    double MaxMRD             = 0.0;
};

struct ODFData
{
    size_t Nphi1              = 18;   ///< [0, 90] or [0, 360] deg
    size_t NPhi               = 18;   ///< [0, 90] or [0, 180] deg
    size_t Nphi2              = 18;   ///< [0, 90] or [0, 360] deg
    double MaxPhi1Deg         = 90.0;
    double MaxPhiDeg          = 90.0;
    double MaxPhi2Deg         = 90.0;
    std::vector<double> Values;       ///< f(g) in MRD, Nphi1 * NPhi * Nphi2
    double TextureIndexJ      = 1.0;  ///< Integral f(g)^2 dg (>= 1; 1 = random)
    double OrientationEntropy = 0.0;  ///< -Integral f(g) ln f(g) dg (<= 0; 0 = random)
    double MaxODF             = 1.0;
};

struct DeformationMisorientationStats
{
    bool Available            = false;
    DistributionStats KAMStats;       ///< Kernel Average Misorientation [deg]
    DistributionStats GRODStats;      ///< Grain Reference Orientation Deviation [deg]
    DistributionStats GOSStats;       ///< Grain Orientation Spread [deg]
    double MeanGNDDensity     = 0.0;  ///< Estimated lower-bound GND density [1/m^2]
    double MaxGNDDensity      = 0.0;
    Storage3D<double, 0> KAMField;
    Storage3D<double, 0> GRODField;
    Storage3D<double, 0> GNDField;
};

struct GBCD5DBin
{
    double Phi1Deg       = 0.0;
    double PhiDeg        = 0.0;
    double Phi2Deg       = 0.0;
    double PolarDeg      = 0.0;
    double AzimuthDeg    = 0.0;
    double AreaFraction  = 0.0;
    double MRD           = 0.0;
};

struct GBCD5DData
{
    bool   Available        = false;
    size_t TotalNonEmptyBins = 0;
    double MaxMRD           = 0.0;
    double AnisotropyIndex  = 0.0;    ///< L2 texture index of 5D GBCD (>= 1)
    std::vector<GBCD5DBin> TopPeaks;  ///< Top MRD peaks in 5-parameter space
};

struct HerringEnergyClass
{
    std::string ClassName;
    double RelativeEnergy = 1.0;      ///< gamma_class / gamma_HAGB
    double StdError       = 0.0;
    size_t SampleCount    = 0;
};

struct HerringInversionResult
{
    bool   Available        = false;
    size_t NumJunctionsUsed = 0;
    double ResidualRMS      = 0.0;
    std::vector<HerringEnergyClass> RelativeEnergies;
};

struct CrystallographySummary
{
    LatticeSystems Symmetry   = LatticeSystems::Cubic;
    double LAGBNumberFrac     = 0.0;
    double HAGBNumberFrac     = 0.0;
    double LAGBAreaFrac       = 0.0;
    double HAGBAreaFrac       = 0.0;
    double TotalCSLAreaFrac   = 0.0;
    double Sigma3AreaFrac     = 0.0;
    double MeanDisorientationDeg = 0.0;
    double MackenzieKS        = 0.0;  ///< KS distance of MAD vs random Mackenzie distribution
    double PureTiltAreaFrac   = 0.0;  ///< Tilt angle > 75 deg
    double PureTwistAreaFrac  = 0.0;  ///< Tilt angle < 15 deg

    std::map<int, double> CSLAreaFractions;   ///< Sigma -> area fraction
    std::map<int, size_t> CSLCounts;          ///< Sigma -> boundary count
    std::map<std::string, double> HabitPlaneAreaFractions; ///< "{100}", "{110}", "{111}", ...
    std::vector<GrainOrientationRecord> GrainOrientations;
    Histogram1D DisorientationHistogram;      ///< Area-weighted MAD
    Histogram1D DisorientationNumberHistogram;
    Histogram1D TiltTwistHistogram;
    Histogram2D GBPlaneStereographic;         ///< Crystal-frame GB plane normal projection

    ODFData ODF;
    std::vector<PoleFigureData> PoleFigures;
    std::vector<TextureComponentFraction> TextureComponents;
    DistributionStats SchmidStats;
    DeformationMisorientationStats Deformation;
    GBCD5DData GBCD5D;
    HerringInversionResult HerringInversion;
};

// ============================================================================
// Module 4: Interface Geometry, Curvature & Minkowski Functionals
// ============================================================================

struct MinkowskiFunctionals
{
    size_t PhaseIndex         = 0;
    double W0_Volume          = 0.0;  ///< Volume V (3D) or Area A (2D)
    double W1_SurfaceArea     = 0.0;  ///< Surface Area S (3D) or Perimeter P (2D)
    double W2_IntMeanCurv     = 0.0;  ///< Integral of H dS (3D)
    double W3_EulerChar       = 0.0;  ///< Euler characteristic chi (exact voxel + integral)
    double EulerCharIntegral  = 0.0;  ///< (1 / 4pi) Integral of K dS
    double SpecificSurfaceArea = 0.0; ///< S / V_total
    double Genus              = 0.0;  ///< g = 1 - chi / 2 (3D closed surface)
    double SpecificGenus      = 0.0;  ///< Genus density per unit volume
};

struct InterfaceShapeDistribution
{
    Histogram2D Kappa1Kappa2;         ///< Area-weighted P(kappa1, kappa2)
    Histogram2D ShapeIndexCurvedness; ///< Area-weighted P(ShapeIndex S, Curvedness C)
    DistributionStats MeanCurvatureStats;
    DistributionStats GaussCurvatureStats;
    DistributionStats CurvednessStats;
    double SphericalFraction  = 0.0;  ///< |S| > 0.75 (caps/cups)
    double CylindricalFraction = 0.0; ///< 0.25 < |S| <= 0.75 (ridges/ruts)
    double SaddleFraction     = 0.0;  ///< |S| <= 0.25 (saddles/necks)
    double PlanarFraction     = 0.0;  ///< C < threshold
};

struct FabricTensor
{
    dMatrix3x3 SecondOrder    = dMatrix3x3::ZeroTensor(); ///< (1/S) int (n x n) dS
    dVector3   EigenValues    = dVector3::ZeroVector();   ///< lambda1 >= lambda2 >= lambda3
    dVector3   PrincipalDir   = {0.0, 0.0, 1.0};
    double     AnisotropyIndex = 0.0; ///< 1 - lambda_min / lambda_max
    double     PlanarityIndex  = 0.0; ///< (lambda2 - lambda3) / lambda1
    double     LinearityIndex  = 0.0; ///< (lambda1 - lambda2) / lambda1
};

struct InterfaceDynamicsStats
{
    bool   Available          = false;
    DistributionStats NormalVelocityStats;
    double EffectiveReducedMobility = 0.0; ///< Slope of v_n vs -H (or H) regression
    double VelocityCurvatureR2      = 0.0;
    double VelocityCurvatureIntercept = 0.0;
};

struct TriangleMesh
{
    std::vector<dVector3> Vertices;
    std::vector<std::array<size_t, 3>> Triangles;
};

struct MeshCurvatureStats
{
    bool   Available               = false;
    size_t NumVertices             = 0;
    size_t NumTriangles            = 0;
    double MeshArea                = 0.0;
    double MeshVolume              = 0.0;
    double MeanCurvatureIntegral   = 0.0; ///< Discrete cotangent integral int H dS
    double GaussianCurvatureIntegral = 0.0; ///< Discrete angle-defect integral int K dS
    double EulerCharMesh           = 0.0; ///< V - E + F
    DistributionStats MeanCurvatureStats;
    DistributionStats GaussCurvatureStats;
};

struct MacPhersonSrolovitzGrainRecord
{
    size_t GrainID            = 0;
    size_t PhaseIndex         = 0;
    double Volume             = 0.0;
    double MeanWidth          = 0.0;  ///< L(D): 3D mean width [m]
    double TripleLineSum      = 0.0;  ///< Sum of triple-line lengths e_i [m]
    double PredictedFactor    = 0.0;  ///< -2*pi*(L(D) - (1/6)*sum(e_i)) [m]
    double ActualDVdt         = 0.0;  ///< Observed dV/dt [m^3/s] when tracked
    size_t NumTripleEdges     = 0;
};

struct MacPhersonSrolovitzStats
{
    bool   Available               = false;
    double MeanWidthAverage        = 0.0;
    double EffectiveReducedMobility = 0.0; ///< Fitted M*gamma from dV/dt vs PredictedFactor
    double CorrelationR2           = 0.0;
    std::vector<MacPhersonSrolovitzGrainRecord> Grains;
};

struct InterfaceGeometrySummary
{
    std::vector<MinkowskiFunctionals> PhaseMinkowski;
    InterfaceShapeDistribution ISD;
    FabricTensor InterfaceFabric;
    InterfaceDynamicsStats Dynamics;
    MeshCurvatureStats SmoothedMeshStats;
    MacPhersonSrolovitzStats MacPhersonSrolovitz;
};

// ============================================================================
// Module 5: Spatial Statistics, Spectral & Morphological Field Analysis
// ============================================================================

struct SpatialCorrelationData
{
    size_t PhaseA             = 0;
    size_t PhaseB             = 0;
    std::vector<double> Radius;       ///< Physical lag distance r
    std::vector<double> S2_Radial;    ///< Radially averaged S2(r)
    std::vector<double> Covariance;   ///< C(r) = S2(r) - fA * fB
    std::vector<double> S2_X;         ///< Directional profile along X
    std::vector<double> S2_Y;         ///< Directional profile along Y
    std::vector<double> S2_Z;         ///< Directional profile along Z
    double CorrelationLength  = 0.0;  ///< Integral correlation length xi
    double FirstMinimumRadius = 0.0;  ///< First minimum / characteristic spacing
};

struct StructureFactorData
{
    size_t PhaseIndex         = 0;
    std::vector<double> Wavenumber;   ///< k [rad/m]
    std::vector<double> Sk_Radial;    ///< S(k)
    std::vector<double> ScaledK;      ///< k / k1
    std::vector<double> ScaledSk;     ///< k1^d * S(k)
    double PeakWavenumber     = 0.0;  ///< k_max
    double FirstMomentK1      = 0.0;  ///< k1 = sum(k S(k)) / sum(S(k))
    double CharacteristicLength = 0.0;///< 2*pi / k1
    double PorodConstant      = 0.0;  ///< High-k plateau of k^(d+1) S(k)
    double PorodSlope         = 0.0;  ///< Fitted log-log tail slope (ideal: -(d+1))
};

struct ChordLengthData
{
    size_t PhaseIndex         = 0;
    double MeanChordX         = 0.0;
    double MeanChordY         = 0.0;
    double MeanChordZ         = 0.0;
    double MeanChordAll       = 0.0;
    Histogram1D ChordHistogram;
    std::vector<double> LinealPathR;
    std::vector<double> LinealPathL;  ///< L(r): probability segment of length r lies inside phase
};

struct DistanceTransformStats
{
    size_t PhaseIndex         = 0;
    DistributionStats LocalThicknessStats;     ///< Maximal inscribed sphere diameter
    DistributionStats SphericalContactStats;   ///< Distance from matrix to phase
    DistributionStats NearestNeighborStats;    ///< Centroid-to-centroid NND
    DistributionStats EdgeToEdgeSpacingStats;  ///< Surface-to-surface spacing
    double ClarkEvansIndex    = 1.0;           ///< R_CE: <1 clustered, 1 random, >1 ordered
    Histogram1D ThicknessHistogram;
    Histogram1D SphericalContactCDF;
};

struct RadialDistributionData
{
    std::vector<double> Radius;
    std::vector<double> g_r;          ///< Pair correlation function g(r)
    double FirstPeakRadius    = 0.0;
    double FirstPeakHeight    = 0.0;
};

struct RVEHomogeneityData
{
    size_t PhaseIndex         = 0;
    std::vector<double> WindowSizes;  ///< Physical sub-window edge length L
    std::vector<double> MeanFraction;
    std::vector<double> StdFraction;
    std::vector<double> RelError95;   ///< 1.96 * std / mean
    bool IsRepresentative     = false;///< True if RelError95 at half-box < 5%
};

struct SkeletonNode
{
    size_t   NodeID   = 0;
    dVector3 Position = dVector3::ZeroVector();
    double   Radius   = 0.0;          ///< Local inscribed sphere radius from EDT [m]
    int      Degree   = 0;            ///< 1=endpoint, 2=continuation, >=3=junction
};

struct SkeletonEdge
{
    size_t   EdgeID      = 0;
    size_t   NodeA       = 0;
    size_t   NodeB       = 0;
    double   Length      = 0.0;       ///< Geodesic length along medial axis [m]
    double   Tortuosity  = 1.0;       ///< Geodesic length / Euclidean endpoint distance
    double   MinRadius   = 0.0;       ///< Throat / neck radius [m]
    double   MeanRadius  = 0.0;       ///< Mean radius along branch [m]
    double   MaxRadius   = 0.0;       ///< Body radius [m]
    int      BranchOrder = 1;         ///< Strahler / topological branch order
    std::vector<dVector3> PathPoints;
};

struct MedialAxisSummary
{
    bool   Available            = false;
    size_t PhaseIndex           = 0;
    size_t NumSkeletonVoxels    = 0;
    size_t NumEndpoints         = 0;
    size_t NumJunctions         = 0;
    size_t NumEdges             = 0;
    double TotalSkeletonLength  = 0.0;
    double SpecificSkeletonLength = 0.0; ///< L_V = total length / domain volume [1/m^2]
    double MeanCoordination     = 0.0;
    DistributionStats BodyRadiusStats;   ///< Node / pore-body radii
    DistributionStats ThroatRadiusStats; ///< Edge minimum (neck/throat) radii
    DistributionStats EdgeLengthStats;
    DistributionStats EdgeTortuosityStats;
    std::vector<SkeletonNode> Nodes;
    std::vector<SkeletonEdge> Edges;
};

struct SpatialStatisticsSummary
{
    std::vector<SpatialCorrelationData> Correlations;
    std::vector<StructureFactorData>    StructureFactors;
    std::vector<ChordLengthData>        ChordLengths;
    std::vector<DistanceTransformStats> DistanceStats;
    RadialDistributionData              CentroidRDF;
    std::vector<RVEHomogeneityData>     RVEAnalysis;
    std::vector<MedialAxisSummary>      MedialAxes;
};

// ============================================================================
// Module 6: Temporal Evolution, Kinetics & Grain Tracking
// ============================================================================

enum class GrainEventType : int
{
    Birth      = 0,   ///< Nucleation / first appearance
    Death      = 1,   ///< Disappearance / consumption
    Merge      = 2,   ///< Coalescence into neighbor
    Split      = 3    ///< Pinch-off into disconnected components
};

struct GrainEvent
{
    int    TimeStep           = 0;
    double Time               = 0.0;
    GrainEventType Type       = GrainEventType::Birth;
    size_t GrainID            = 0;
    size_t RelatedGrainID     = 0;    ///< Absorbing neighbor or parent ID
    size_t PhaseIndex         = 0;
    double LastVolume         = 0.0;
    dVector3 Position         = dVector3::ZeroVector();
};

struct GrainTimeSample
{
    int    TimeStep           = 0;
    double Time               = 0.0;
    double Volume             = 0.0;
    double EquivRadius        = 0.0;
    double SurfaceArea        = 0.0;
    size_t Coordination       = 0;
    double dR_dt              = 0.0;
    double dV_dt              = 0.0;
};

struct KineticsFit
{
    bool   Valid              = false;
    // Grain growth: <R>^n - <R0>^n = k * (t - t0)
    double GrowthExponentN    = 2.0;
    double GrowthRateK        = 0.0;
    double GrowthFitR2        = 0.0;
    double ParabolicRateK2    = 0.0;  ///< Fixed n = 2 fit (<R>^2 vs t)
    double ParabolicR2        = 0.0;
    double CubicRateK3        = 0.0;  ///< Fixed n = 3 LSW fit (<R>^3 vs t)
    double CubicR2            = 0.0;

    // JMAK / Avrami transformation: X(t) = 1 - exp(-k * t^n)
    bool   AvramiValid        = false;
    double AvramiExponentN    = 0.0;
    double AvramiRateK        = 0.0;
    double AvramiT50          = 0.0;
    double AvramiR2           = 0.0;

    // Self-similarity check (CoV of R/<R> drift over time)
    double MeanNormalizedStd  = 0.0;
    double DriftNormalizedStd = 0.0;
};

struct DendriteKinetics
{
    bool   Available          = false;
    int    GrowthAxis         = 2;    ///< 0=X, 1=Y, 2=Z
    double TipPosition        = 0.0;  ///< Physical coordinate of leading front
    double TipVelocity        = 0.0;
    double TipRadius          = 0.0;  ///< Fitted parabolic tip radius
    double PDAS               = 0.0;  ///< Primary dendrite arm spacing
    double SDAS               = 0.0;  ///< Secondary dendrite arm spacing
};

struct TrackingSummary
{
    size_t TotalBirths        = 0;
    size_t TotalDeaths        = 0;
    size_t TotalMerges        = 0;
    size_t TotalSplits        = 0;
    std::vector<GrainEvent> Events;
    std::map<size_t, std::vector<GrainTimeSample>> Trajectories;
    KineticsFit Kinetics;
    DendriteKinetics Dendrite;
};

// ============================================================================
// Module 7: Coupled Multi-Physics Field Analysis
// ============================================================================

struct PhaseCompositionStats
{
    size_t PhaseIndex         = 0;
    size_t ComponentIndex     = 0;
    std::string ComponentName;
    DistributionStats Stats;
};

struct GrainCompositionStats
{
    size_t GrainID            = 0;
    size_t PhaseIndex         = 0;
    std::vector<double> MeanMoleFractions;
    std::vector<double> StdMoleFractions;
    std::vector<double> MinMoleFractions;
    std::vector<double> MaxMoleFractions;
};

struct GBSegregationStats
{
    size_t ComponentIndex     = 0;
    std::string ComponentName;
    double BulkMean           = 0.0;
    double InterfaceMean      = 0.0;
    double EnrichmentFactor   = 1.0;  ///< InterfaceMean / BulkMean
    double GibbsExcess        = 0.0;  ///< Integral (c - c_bulk) dn [atoms/m^2 or mol-frac*m]
};

struct ScheilCurve
{
    size_t ComponentIndex     = 0;
    std::vector<double> SolidFraction;
    std::vector<double> Concentration;
    double EffectivePartitionK = 1.0;
};

struct PhaseMechanicalStats
{
    size_t  PhaseIndex        = 0;
    vStress MeanStress;
    vStrain MeanStrain;
    DistributionStats VonMisesStress;
    DistributionStats HydrostaticStress;
    DistributionStats Triaxiality;
    DistributionStats EquivStrain;
    double MeanElasticEnergyDensity = 0.0;
    double TotalElasticEnergy       = 0.0;
    double LoadPartitionFactor      = 1.0; ///< Phase <sigma_vM> / Global <sigma_vM>
};

struct GrainMechanicalStats
{
    size_t GrainID            = 0;
    size_t PhaseIndex         = 0;
    double MeanVonMisesStress = 0.0;
    double MaxVonMisesStress  = 0.0;
    double MeanHydrostatic    = 0.0;
    double MeanEquivStrain    = 0.0;
    double MeanElasticEnergy  = 0.0;
};

struct ThermalSolidificationStats
{
    bool   Available          = false;
    double MeanTemperature    = 0.0;
    double MinTemperature     = 0.0;
    double MaxTemperature     = 0.0;
    double MeanInterfaceTemp  = 0.0;
    double MeanThermalGradG   = 0.0;  ///< |grad T| at interface [K/m]
    double CoolingRateTdot    = 0.0;  ///< dT/dt [K/s]
    double GOverR             = 0.0;  ///< Morphology parameter G / v_n
    double GTimesR            = 0.0;  ///< Cooling rate proxy G * v_n
};

struct SinteringStats
{
    bool   Available          = false;
    double RelativeDensity    = 0.0;
    double TotalPorosity      = 0.0;
    double OpenPorosity       = 0.0;  ///< Percolating / boundary-connected pore fraction
    double ClosedPorosity     = 0.0;
    size_t NumPores           = 0;
    size_t NumNecks           = 0;
    double MeanNeckRadius     = 0.0;
    double SpecificPoreSurface = 0.0;
};

struct CoupledFieldSummary
{
    bool HasComposition       = false;
    bool HasMechanics         = false;
    bool HasTemperature       = false;
    bool HasSintering         = false;

    std::vector<PhaseCompositionStats> PhaseChemistry;
    std::vector<GrainCompositionStats> GrainChemistry;
    std::vector<GBSegregationStats>    GBSegregation;
    std::vector<ScheilCurve>           ScheilCurves;

    std::vector<PhaseMechanicalStats>  PhaseMechanics;
    std::vector<GrainMechanicalStats>  GrainMechanics;
    double GBStressConcentrationFactor = 1.0; ///< <sigma_vM>_GB / <sigma_vM>_bulk
    double TJStressConcentrationFactor = 1.0; ///< <sigma_vM>_TJ / <sigma_vM>_bulk
    double StressHotSpotFraction       = 0.0; ///< Volume fraction > 95th percentile

    ThermalSolidificationStats Thermal;
    SinteringStats             Sintering;
};

// ============================================================================
// Module 9: FFT-Based Effective Property Homogenization (Structure -> Property)
// ============================================================================

struct EffectiveConductivityResult
{
    bool       Available             = false;
    dMatrix3x3 EffectiveTensor       = dMatrix3x3::ZeroTensor(); ///< 3x3 effective K_eff [W/(m*K) or S/m]
    double     IsotropicAverage      = 0.0;                      ///< trace(K_eff) / dim
    double     AnisotropyRatio       = 1.0;                      ///< max(eig) / min(eig)
    double     WienerLower           = 0.0;                      ///< Harmonic mean (series bound)
    double     WienerUpper           = 0.0;                      ///< Arithmetic mean (parallel bound)
    double     HashinShtrikmanLower  = 0.0;
    double     HashinShtrikmanUpper  = 0.0;
    int        Iterations            = 0;
    double     FinalResidual         = 0.0;
    bool       BoundsSatisfied       = false;
};

struct EffectiveElasticityResult
{
    bool   Available        = false;
    std::array<std::array<double, 6>, 6> EffectiveStiffness{};   ///< 6x6 Voigt C_eff [Pa]
    double BulkModulus      = 0.0;                               ///< Isotropic Hill/Voigt-projected K_eff
    double ShearModulus     = 0.0;                               ///< Effective shear modulus G_eff
    double YoungsModulus    = 0.0;                               ///< E_eff = 9KG / (3K + G)
    double PoissonsRatio    = 0.0;                               ///< nu_eff = (3K - 2G) / (2*(3K + G))
    double ZenerAnisotropy  = 1.0;                               ///< 2*C44 / (C11 - C12)
    double VoigtBulk        = 0.0;
    double ReussBulk        = 0.0;
    double VoigtShear       = 0.0;
    double ReussShear       = 0.0;
    double HSBulkLower      = 0.0;
    double HSBulkUpper      = 0.0;
    double HSShearLower     = 0.0;
    double HSShearUpper     = 0.0;
    int    Iterations       = 0;
    double FinalResidual    = 0.0;
    bool   BoundsSatisfied  = false;
};

struct HomogenizationSummary
{
    bool HasConductivity = false;
    bool HasElasticity   = false;
    EffectiveConductivityResult Conductivity;
    EffectiveElasticityResult   Elasticity;
};

// ============================================================================
// Master Snapshot & Configuration
// ============================================================================

struct MicrostructureConfig
{
    // Module toggles
    bool EnableMorphology         = true;
    bool EnableTopology           = true;
    bool EnableCrystallography    = true;
    bool EnableInterfaceGeom      = true;
    bool EnableSpatialStats       = true;
    bool EnableTracking           = true;
    bool EnableCoupledFields      = true;
    bool EnableHomogenization     = false;

    // Advanced scientific sub-feature toggles
    bool EnableMacPhersonSrolovitz = false;
    bool EnableSubVoxelRefinement  = false;
    int  TaubinSmoothIterations    = 6;
    bool EnableMedialAxis          = false;
    bool Enable5DGBCD              = true;
    bool EnableHerringInversion    = true;

    // HPC / memory controls
    bool LowMemoryMode            = false; ///< Stream/release heavy 3D fields instead of retaining in snapshot

    // Export toggles
    bool ExportCSV                = true;
    bool ExportJSON               = true;
    bool ExportVTK                = true;
    bool ExportPVD                = false;
    bool ExportXDMF               = false;
    bool ExportDREAM3D            = false;
    bool ExportEBSD_MTEX          = false;
    bool ExportEBSD_ANG           = false;
    bool ExportEBSD_CTF           = false;
    bool ExportGraphML            = false;
    bool ExportSurfaceMeshVTP     = false;
    bool ExportSurfaceMeshSTL     = false;
    bool ExportSkeletonVTP        = false;

    // Parameters
    int    AnalysisInterval       = 1;
    int    HistogramBins          = 40;
    int    ISDBins                = 32;
    int    CSLMaxSigma            = 49;
    bool   UsePalumboAust         = false;       ///< false = Brandon (15/sqrt(Sigma)), true = Palumbo-Aust
    double HCP_c_over_a           = 1.63299316;  ///< Ideal HCP c/a = sqrt(8/3) (override for Ti=1.587, Mg=1.624, Zn=1.856)
    std::string SlipSystemMode    = "Auto";      ///< Auto, FCC, BCC, HCP, Tetragonal, Orthorhombic
    double LAGBThresholdDeg       = 15.0;
    double HabitPlaneTolDeg       = 10.0;
    double TextureCompTolDeg      = 15.0;
    double MinGrainVolumeCells    = 1.0;
    double InterfaceThreshold     = 0.5;
    double KAMCutoffDeg           = 5.0;
    int    KAMShell               = 1;           ///< 1st, 2nd, or 3rd neighbor shell
    double BurgersVector          = 2.5e-10;     ///< [m] for GND density estimate
    dVector3 LoadDirection        = {0.0, 0.0, 1.0}; ///< For Schmid factor
    int    DendriteGrowthAxis     = 2;           ///< 0=X, 1=Y, 2=Z
    size_t SolidPhaseIndex        = 0;
    size_t LiquidPhaseIndex       = 1;
    size_t GasPhaseIndex          = 0;           ///< For sintering/porosity analysis
    bool   HasGasPhase            = false;
    int    TargetTransformPhase   = -1;          ///< For JMAK Avrami fit (-1 = disabled)
    char   EBSDSliceAxis          = 'Z';
    int    EBSDSlicePosition      = 0;
    std::string OutputSubDir      = "MicrostructureAnalysis/";
    std::string TrackerCheckpointFile;           ///< Optional path to save/restore MicrostructureTracker state

    // Effective property homogenization phase inputs (per phase index)
    std::vector<double> PhaseConductivities;     ///< Scalar conductivity per phase
    std::vector<double> PhaseBulkModuli;         ///< Bulk modulus K [Pa] per phase
    std::vector<double> PhaseShearModuli;        ///< Shear modulus G [Pa] per phase
    int    HomogenizationMaxIter  = 200;
    double HomogenizationTol      = 1.0e-5;
};

struct MicrostructureSnapshot
{
    int    TimeStep               = 0;
    double Time                   = 0.0;
    GridParameters Grid;

    bool HasMorphology            = false;
    bool HasTopology              = false;
    bool HasCrystallography       = false;
    bool HasInterfaceGeom         = false;
    bool HasSpatialStats          = false;
    bool HasTracking              = false;
    bool HasCoupledFields         = false;
    bool HasHomogenization        = false;

    MorphologySummary        Morphology;
    TopologySummary          Topology;
    CrystallographySummary   Crystallography;
    InterfaceGeometrySummary InterfaceGeom;
    SpatialStatisticsSummary SpatialStats;
    TrackingSummary          Tracking;
    CoupledFieldSummary      CoupledFields;
    HomogenizationSummary    Homogenization;
};

} // namespace openphase

#endif // MICROSTRUCTURE_TYPES_H
