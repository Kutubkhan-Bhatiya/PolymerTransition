# Polymer Chain Simulations

This repository contains Python scripts that set up polymer simulations in LAMMPS and analyse the resulting trajectories. The work is organised around three models: a freely jointed chain, a self-avoiding bead-spring chain, and a temperature-dependent model for studying coil-to-globule behaviour.

The repository is currently focused on simulation and analysis. The machine-learning part considered for the project has not been implemented; there is no trained model or ML result in this codebase.

## What's in the repository

### Freely jointed chain

`FJC Simulation/FJC.py` is the reference model. It generates chains with stiff harmonic bonds and no non-bonded interaction, then runs them in LAMMPS. The main run uses 100 beads per chain and 50 chains. A separate set of runs varies the chain length from 10 to 200 beads.

The analysis reads the LAMMPS dump files and calculates the end-to-end distance and radius of gyration. It also compares the measured averages and chain-length scaling with the ideal freely jointed-chain predictions.

### Self-avoiding chain: Kremer–Grest model

`RealChainSimulation/Real.py` uses FENE bonds and a Weeks–Chandler–Andersen (WCA) pair interaction. The WCA interaction is the repulsive part of the Lennard-Jones potential, truncated at its minimum. The initial configuration is generated as a self-avoiding walk, with checks for overlaps as new beads are placed.

The default main run uses a 50-bead chain. The scaling runs use chain lengths of 10, 20, 30, 50, 75 and 100 beads. The analysis compares the simulated radius of gyration with the ideal-chain reference, measures the swelling factor, and fits `Rg^2` against chain length to estimate the Flory exponent.

### Coil-to-globule model

`CtG Transition/CTGt.py` uses FENE bonds with an attractive Lennard-Jones pair interaction. Its parameter set is intended to examine how chain size changes with temperature. The script analyses the radius of gyration, end-to-end distance, their distributions, and chain-length scaling. It also produces plots of representative chain conformations.

**Current state of this script:** the calls that generate the temperature-sweep and chain-length-scaling trajectories are commented out in the committed version. The analysis expects dump files such as `ctg_T1.0.dump` and `ctg_scale_T1.0_N10.dump` to be present in the `CtG Transition` folder. A fresh clone will not contain those trajectory files, so this analysis will not run until the data is generated or supplied. The `write_data()` and `run_lammps()` functions and the commented calls show the intended simulation workflow.

## Analysis

The scripts parse LAMMPS custom dump files and group beads by molecule ID. For each chain and frame they calculate:

- End-to-end distance squared, `R^2`.
- Radius of gyration squared, `Rg^2`.
- The mean radius of gyration over chains in each frame.

The FJC and Kremer–Grest scripts compare simulation measurements with ideal-chain references. The coil-to-globule script also examines the temperature dependence of chain size and estimates scaling exponents at selected temperatures.

## Files

```text
.
├── FJC Simulation/
│   ├── FJC.py
│   ├── fjc_analysis.png
│   └── fjc_conformations_3d.png
├── RealChainSimulation/
│   ├── Real.py
│   ├── kg_analysis.png
│   └── kg_3d.png
├── CtG Transition/
│   ├── CTGt.py
│   ├── coil_to_globule_professional.png
│   └── coil_to_globule_3d_professional.png
├── phase.py
└── README.md
```

## Requirements

- Python 3
- NumPy
- Matplotlib
- LAMMPS with its Python module available in the same Python environment

The scripts import LAMMPS with `from lammps import lammps`. Installing NumPy and Matplotlib alone is not enough; a working LAMMPS installation and Python interface are also needed.

## Running the simulations

Run these commands from the repository root:

```bash
python "FJC Simulation/FJC.py"
python "RealChainSimulation/Real.py"
```

Both scripts create LAMMPS input and trajectory files, then write analysis plots in their own folders. The default runs include long equilibration and production stages, so they may take some time to finish.

For the coil-to-globule analysis, the required dump files must first be created or copied into `CtG Transition`. To generate them from the script, review and re-enable the `write_data()` and `run_lammps()` calls in the temperature and chain-length loops before running:

```bash
python "CtG Transition/CTGt.py"
```

The dump files are not committed to this repository.

## Notes on reproducibility

The scripts use seeded NumPy random-number generators, and several LAMMPS commands also specify seeds. Re-running the scripts with the same software and settings should therefore give repeatable starting conditions and random streams where those seeds are used. Results can still vary with the LAMMPS build, run length, equilibration, and the degree of correlation between saved trajectory frames.

## Plots

The image files are already stored in the repository. The links below open them separately rather than embedding large images in the README:

- [Coil-to-globule analysis](CtG%20Transition/coil_to_globule_professional.png)
- [Kremer–Grest chain analysis](RealChainSimulation/kg_analysis.png)
- [Freely jointed-chain analysis](FJC%20Simulation/fjc_analysis.png)
