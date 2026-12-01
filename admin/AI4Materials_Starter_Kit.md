# AI for Materials Science: Starter Kit

*Prepared for Muhammad Maikudi Isah, built around your DFT, magnetism, muon spectroscopy and AiiDA background.*

## 1. How to use this kit

This kit gives you everything needed to start in one place: a computing environment, tested starter code, a reading list, two concrete first projects, and a 12-week plan. The core idea is to avoid starting from zero. You begin with problems from your own field (muon sites, magnetic compounds), where you can judge whether a result is physically sensible.

The two starter projects are:

- **Project A:** benchmark a pretrained machine-learned interatomic potential (MLIP) against your own DFT relaxations.
- **Project B:** build a simple surrogate model on your muon-site data.

Do A first. It is quick, needs no training, and teaches you the tooling.

## 2. Environment setup

Use a clean Python environment so that PyTorch and your DFT/AiiDA tools do not conflict.

```bash
# Install Python 3.11
sudo apt install python3.11 python3.11-venv python3.11-distutils python3.11-tk -y

# Create environment (Option A: conda / mamba)
conda create -n aimat python=3.11 -y
conda activate aimat

# Create environment (Option B: mkvirtualenv)  --- PERSONAL CHOICE OF MINE
mkvirtualenv -p /usr/bin/python3.11 aimat
workon aimat

# Core scientific stack
pip install numpy scipy pandas matplotlib scikit-learn jupyterlab

# VS Code fix: if the kernel gets stuck on newer versions, downgrade ipykernel to 6
pip install "ipykernel==6.29.0" --force-reinstall
pkill -f jupyter
pkill -f jupyter_client

# Materials tooling
pip install ase pymatgen matminer

# ------------------------------------------------------------------------------
# ISSUE ENCOUNTERED (`pymatgen`):
# Installing `pymatgen` fails because its dependency `bibtexparser 1.4.4` is
# distributed only as a source tarball and fails to build a wheel using legacy
# `setup.py` under pip's isolated build environment.
#
# SOLUTION:
pip install --upgrade pip setuptools wheel
pip install --no-build-isolation bibtexparser==1.4.4
pip install pymatgen
# ------------------------------------------------------------------------------

# PyTorch (choose the build for your machine at pytorch.org, e.g., CPU or CUDA)
pip install torch

# Pretrained MLIPs (install one at a time to start)
pip install mace-torch
pip install chgnet
pip install matgl          # M3GNet / MEGNet models

# Benchmarking and Datasets (`matbench` & `mp-api`)
pip install matbench mp-api

# ------------------------------------------------------------------------------
# ISSUE ENCOUNTERED (`matbench` & `mp-api`):
# Running `pip install matbench mp-api` directly on Python 3.11 fails during
# dependency resolution (`ModuleNotFoundError: No module named 'distutils.msvccompiler'`).
# - Dependency Conflict: `matbench` enforces strict legacy version pins
#   (e.g., `matminer==0.7.4`, older `numpy`/`pymatgen`) that clash with modern
#   packages in Python 3.11.
# - Backtracking & Build Failure: `pip` backtracks to `matbench 0.5`, which
#   pins `scikit-learn==1.0`. Because no Python 3.11 wheels exist for
#   `scikit-learn 1.0`, `pip` tries to compile it from source using removed
#   `numpy.distutils` modules.
#
# SOLUTION:
# Install `mp-api` and modern dependencies first, then install `matbench==0.6`
# without enforcing its outdated dependency locks (dataset loading works normally,
# though legacy preset pipelines may show deprecation warnings):
pip install mp-api matminer scikit-learn
pip install --no-deps matbench==0.6
# ------------------------------------------------------------------------------

# JUST FOR ME: AFTER BASIC INSTALLATIONS
# Register the `aimat` Python virtual environment as a selectable kernel in Jupyter
python -m ipykernel install --user --name=aimat --display-name "python (aimat)"
```


Notes:

- Keep this environment separate from the one holding AiiDA and Quantum ESPRESSO. Merge them later only if needed.
- A GPU helps but is not required for Project A on small cells. For training, apply for GPU hours (CINECA/ISCRA or EuroHPC calls) once you have a working pipeline.
- The Materials Project API needs a free key from materialsproject.org. Store it as an environment variable, never in code.
- Pretrained model weights download on first use, so the first run needs internet access.

## 3. Project A: benchmark an MLIP against your DFT

**Goal:** take structures you already relaxed with Quantum ESPRESSO, relax them with a pretrained model, and quantify the difference.

### 3.1 Starter script: relax a structure with MACE-MP-0

```python
from ase.io import read, write
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter
from mace.calculators import mace_mp

calc = mace_mp(model="medium", default_dtype="float64", device="cpu")

atoms = read("structure.cif")
atoms.calc = calc

print("Initial energy (eV):", atoms.get_potential_energy())

# Relax positions and cell together
opt = BFGS(FrechetCellFilter(atoms), logfile="relax.log")
opt.run(fmax=0.05, steps=300)

print("Final energy (eV):", atoms.get_potential_energy())
print("Final volume (A^3):", atoms.get_volume())
write("relaxed_mace.cif", atoms)
```

### 3.2 Starter script: compare with your DFT result

```python
import numpy as np
from ase.io import read

dft = read("relaxed_dft.cif")
ml = read("relaxed_mace.cif")

# Volume error
dv = (ml.get_volume() - dft.get_volume()) / dft.get_volume() * 100
print(f"Volume difference: {dv:.2f} %")

# Lattice parameter comparison
print("DFT cell:", np.round(dft.cell.cellpar(), 3))
print("ML  cell:", np.round(ml.cell.cellpar(), 3))

# Atomic position deviation (valid when atom ordering is identical)
dr = np.linalg.norm(
    dft.get_scaled_positions() - ml.get_scaled_positions(), axis=1
)
print("Max scaled displacement:", dr.max())
```

For a more careful comparison, use `pymatgen.analysis.structure_matcher.StructureMatcher` to compare structures without relying on atom ordering.

### 3.3 What to measure

- Lattice parameters and volume versus DFT (typical errors of a few percent are common, and pretrained models often soften the potential energy surface).
- Force errors on DFT-relaxed structures: evaluate the MLIP forces on a DFT structure and compare with the DFT forces (MAE in eV/Angstrom).
- Energy ordering of competing structures or muon-site candidates.
- Run the same set with at least two models (MACE-MP-0, CHGNet, M3GNet) and compare.

### 3.4 Important physics caveats for your field

- **Magnetism:** foundation models are trained on spin-polarized DFT data, but they do not take your magnetic configuration as an input in a controlled way. Antiferromagnetic versus ferromagnetic energy differences are not reliable from these models. Test this explicitly on a system you know well.
- **Spin-orbit coupling and strongly correlated d/f systems** (Re-based perovskites, Tb or Pr compounds) are poorly represented in training data. Expect larger errors and treat results with suspicion.
- **The muon:** there is no muon in these models. Hydrogen is the usual proxy, but an interstitial H in a pretrained model has not been validated against your muon-site DFT. This is a research question in itself, not a given.
- **Zero-point and quantum effects** for the light muon are outside what these potentials describe.

## 4. Project B: surrogate model on muon-site data

**Goal:** predict a quantity from structure so DFT is needed only for final refinement.

### 4.1 Pick a well-posed target first

Start with something simple and unambiguous:

1. Classification: is a candidate interstitial position a low-energy site (within a threshold of the minimum)?
2. Regression: muon-site energy relative to the lowest-energy site in the same material.
3. Later: dipolar field at the site, or hyperfine coupling.

### 4.2 Suggested dataset schema

One row per candidate site:

| Column | Meaning |
| --- | --- |
| material\_id | Compound identifier (used for grouped splitting) |
| formula | Chemical formula |
| spacegroup | Space group number |
| site\_frac\_coords | Fractional coordinates of the candidate |
| dist\_nearest\_anion | Distance to nearest anion (Angstrom) |
| nearest\_anion\_element | Element of nearest anion |
| coordination\_proxy | Number of atoms within a cutoff radius |
| local\_density | Electron or atomic density proxy at the site |
| energy\_rel | Relative DFT energy within the material (eV) |
| is\_stable\_site | Label for classification |

If your AiiDA-Muon database already stores these results, the main work is exporting them to a clean table. Query the AiiDA database with `QueryBuilder`, flatten it into a pandas DataFrame, and save it as Parquet or CSV.

### 4.3 Baseline model with leakage-safe splitting

This is the most common mistake in materials ML: random splits put near-identical structures in both train and test sets and inflate scores. Split by material, not by row.

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("muon_sites.csv")

feature_cols = ["dist_nearest_anion", "coordination_proxy", "local_density"]
X = df[feature_cols].values
y = df["energy_rel"].values
groups = df["material_id"].values   # entire materials stay on one side

gkf = GroupKFold(n_splits=5)
maes = []
for train_idx, test_idx in gkf.split(X, y, groups):
    model = GradientBoostingRegressor(n_estimators=300, max_depth=3)
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    maes.append(mean_absolute_error(y[test_idx], pred))

print("MAE per fold (eV):", np.round(maes, 3))
print("Mean MAE (eV):", np.mean(maes).round(3))
```

Always compare against trivial baselines (predict the mean; predict by nearest-anion distance only). If your model does not clearly beat these, the features are not informative yet.

### 4.4 Featurization with matminer

```python
from matminer.featurizers.site import CrystalNNFingerprint
from pymatgen.core import Structure

struct = Structure.from_file("structure_with_muon_H.cif")
feat = CrystalNNFingerprint.from_preset("ops")
idx = len(struct) - 1   # index of the interstitial H site
vector = feat.featurize(struct, idx)
print(len(vector), "features")
```

## 5. Datasets and benchmarks to practice on

| Resource | Use |
| --- | --- |
| Materials Project | DFT energies, structures, magnetic ordering labels for many compounds |
| JARVIS-DFT | Large property set, good for graph neural network practice |
| OQMD | Formation energies and stability |
| Matbench | Standard tasks with fixed splits for fair comparison |
| Matbench Discovery | Benchmark for MLIPs predicting stability |
| MPtrj | Trajectory data used to train several foundation MLIPs |

Practice task for week 5: reproduce a Matbench baseline (for example formation energy) before touching your own data, so you know your pipeline is correct.

## 6. Reading list

**Foundations and reviews**

- Schmidt et al., review of machine learning in solid-state materials science, npj Computational Materials (2019).
- White, *Deep Learning for Molecules and Materials* (free online book, dmol.pub).
- Behler and Parrinello, neural-network representation of potential energy surfaces, Phys. Rev. Lett. (2007).
- Bartok et al., Gaussian approximation potentials, Phys. Rev. Lett. (2010).

**Graph networks and foundation models**

- Xie and Grossman, CGCNN, Phys. Rev. Lett. (2018).
- Choudhary and DeCost, ALIGNN, npj Computational Materials (2021).
- Chen and Ong, M3GNet, Nature Computational Science (2022).
- Deng et al., CHGNet, Nature Machine Intelligence (2023).
- Batatia et al., MACE and the MACE-MP-0 foundation model (2022 and 2023).

**Benchmarking and good practice**

- Dunn et al., Matbench, npj Computational Materials (2020).
- Riebesell et al., Matbench Discovery (2023, updated later).

Check exact titles and venues through Google Scholar before citing, since I am giving them from memory.

## 7. Core ML skills to learn alongside

1. **scikit-learn:** pipelines, cross-validation, grouped splits, feature importance.
2. **PyTorch:** tensors, autograd, training loops, saving checkpoints.
3. **Uncertainty:** ensembles and calibration. A prediction without an error bar is much less useful in a DFT-replacement setting.
4. **Experiment tracking:** start with plain CSV logs and Git, then try Weights & Biases or MLflow.
5. **Reproducibility:** fix random seeds, record package versions (`pip freeze > requirements.txt`), and keep a README per experiment.

## 8. 12-week plan

| Weeks | Focus | Deliverable |
| --- | --- | --- |
| 1 | Environment setup, run the MACE script on one structure | Working relax script |
| 2 | Scale to 10 to 20 of your DFT structures, automate with a loop | Table of volume and force errors |
| 3 | Add CHGNet and M3GNet, compare models | Comparison plot |
| 4 | scikit-learn fundamentals, grouped cross-validation | Notebook on a Matbench task |
| 5 | PyTorch basics, reproduce a Matbench baseline | Baseline score logged |
| 6 | Export muon-site data from AiiDA into a clean table | Versioned dataset file |
| 7 | Hand-crafted features, gradient boosting baseline | Baseline MAE with grouped splits |
| 8 | Try matminer descriptors, compare with trivial baselines | Feature ablation table |
| 9 | Introduce uncertainty (ensembles) | Calibration plot |
| 10 | Test the MLIP as a muon-site pre-screening step (H proxy) | Agreement with your DFT ranking |
| 11 | Write up methods and results; clean code | Internal report |
| 12 | Decide next step: fine-tune an MLIP, or extend aiida-muon | One-page proposal |

## 9. First-week checklist

- [ ] Create the `aimat` environment and run `python -c "import mace, ase, torch"` without errors.
- [ ] Pick 5 structures you have already relaxed with DFT.
- [ ] Run the MACE relaxation script on each.
- [ ] Record volume error and maximum force error in a spreadsheet.
- [ ] Create a Git repository with a README describing the question you are asking.
- [ ] Write down one hypothesis, for example: "MACE-MP-0 reproduces DFT lattice parameters within 3% for non-magnetic oxides but fails for my Re-based compounds."

## 10. Habits that protect you from common pitfalls

- Always report errors against DFT or experiment, not just against another ML model.
- Split data by material or structure family, never at random.
- Test on cases outside the training distribution (magnetic, spin-orbit, f-electron systems) and report where the model fails. For your field this is a publishable result.
- Keep an honest log of negative results. They are valuable when proposing fine-tuning.
- Be careful with claims from papers: reproduce the key number yourself before building on it.

## 11. Possible next steps after week 12

- Fine-tune a foundation MLIP on your own DFT data for magnetic or spin-orbit compounds.
- Build an AiiDA workflow that calls an MLIP for pre-screening, then runs DFT only on top candidates, as an extension to aiida-muon.
- Explore LLM-assisted workflow generation once you can verify outputs yourself.
- Write a short methods paper on benchmarking foundation MLIPs for interstitial hydrogen/muon sites in magnetic materials.