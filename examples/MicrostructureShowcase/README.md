# OpenPhase Microstructure Analysis Suite v2 — Showcase Example

Demonstrates live in-situ microstructure characterization using all modules of `MicrostructureAnalyzer`:

- **Morphology & Shape:** Periodic centroids, gyration ellipsoids, Zingg shape classes, ASTM E112 MLI, Log-Normal / Hillert / LSW distribution fits.
- **Topology & Grain Boundary Network:** Region Adjacency Graph (GraphML), triple junctions, dihedral angles, Aboav–Weaire & Lewis laws, percolation & geodesic tortuosity.
- **Crystallography & Deformation:** Exact symmetry disorientations (Cubic, HCP, Tetragonal, Orthorhombic), CSL & deformation twin classification, Mackenzie CDF, 5-parameter GBCD, Herring triple-junction energy inversion, ODF & Pole Figures, KAM / GROD / GOS / Nye-tensor GND.
- **Interface Geometry:** Minkowski functionals, Goldman (2005) ISD, Taubin mesh smoothing & discrete cotangent curvature, 3D MacPherson–Srolovitz mean-width law.
- **Spatial & Spectral:** FFTW3 (and FFTW3-MPI) $S_2(r)$ and $S(k)$, chord-length & Lineal-Path $L(r)$, exact $O(N)$ EDT local thickness, 3D/2D homotopic medial-axis skeletonization.
- **Temporal Tracking & Checkpointing:** Birth/death/merge/split lineage, growth exponent & JMAK/Avrami fits, restartable checkpointing.
- **Coupled Multi-Physics & FFT Homogenization:** GB solute segregation, elastic/stress partitioning, thermal gradients, sintering porosity, and FFT-CG effective conductivity & elastic stiffness tensors.

## Build & Run

```bash
make
./MicrostructureShowcase
python3 ../../pythonbindings/openphase_microstructure_viz.py TextData/MicrostructureAnalysis
```
