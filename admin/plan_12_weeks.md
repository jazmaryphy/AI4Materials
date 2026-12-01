# 12-Week Plan: AI for Materials Science

Start date: YYYY-MM-DD
Target end date: YYYY-MM-DD

## Goal
Run and benchmark a pretrained MLIP against my own DFT results (Project A),
then build a leakage-safe surrogate model on muon-site data (Project B).

## Working hypotheses
- H1: MACE-MP-0 reproduces DFT lattice parameters within 3% for non-magnetic oxides.
- H2: Errors are larger for magnetic / spin-orbit compounds (e.g. Re-based perovskites).
- H3: Simple structural features can rank muon-site candidates better than a trivial baseline.

## Success criteria (by week 12)
- [ ] Table of MLIP vs DFT errors for at least 10 structures and 2 models
- [ ] Clean muon-site dataset exported from AiiDA, versioned
- [ ] Baseline surrogate with grouped cross-validation, compared to trivial baselines
- [ ] One-page proposal for the next step

---

## Weekly tracker : [✓] or [✖] or ✅ or ❌ or [ ]

### Week 1: Setup
- ✅ Create conda/venv environment, test imports (mace, ase, torch)
- [ ] Create folder structure and Git repository
- [ ] Run MACE relaxation on one structure
Deliverable: working relax script
Notes / problems:
End-of-week review (EOWREV): 

### Week 2: Scale up Project A
- [ ] Select 10-20 DFT-relaxed structures
- [ ] Loop the relaxation over all of them
- [ ] Record volume and force errors
Deliverable: error table (CSV)
Notes / problems:

### Week 3: Compare models
- [ ] Add CHGNet and M3GNet
- [ ] Make comparison plot
Deliverable: model comparison figure
Notes / problems:

### Week 4: scikit-learn basics
- [ ] Cross-validation, grouped splits, feature importance
- [ ] Complete one Matbench task notebook
Deliverable: notebook in tutorials/matbench_practice
Notes / problems:

### Week 5: PyTorch basics
- [ ] Tensors, autograd, a training loop
- [ ] Reproduce a Matbench baseline score
Deliverable: baseline score logged
Notes / problems:

### Week 6: Muon-site dataset
- [ ] Query AiiDA, flatten to a pandas table
- [ ] Define target (energy_rel or is_stable_site)
- [ ] Save dataset with a version number
Deliverable: versioned dataset file
Notes / problems:

### Week 7: Baseline surrogate
- [ ] Hand-crafted features
- [ ] Gradient boosting with GroupKFold
- [ ] Trivial baselines for comparison
Deliverable: baseline MAE table
Notes / problems:

### Week 8: Better features
- [ ] matminer descriptors
- [ ] Feature ablation
Deliverable: ablation table
Notes / problems:

### Week 9: Uncertainty
- [ ] Ensemble of models
- [ ] Calibration plot
Deliverable: calibration plot
Notes / problems:

### Week 10: MLIP as muon-site pre-screening
- [ ] Use H as proxy, relax candidate sites with MLIP
- [ ] Compare ranking with DFT
Deliverable: agreement / disagreement summary
Notes / problems:

### Week 11: Write-up
- [ ] Methods and results text
- [ ] Clean code, update READMEs
Deliverable: internal report
Notes / problems:

### Week 12: Decide next step
- [ ] Choose: fine-tune MLIP, extend aiida-muon, or write methods paper
- [ ] Write one-page proposal
Deliverable: proposal
Notes / problems:

---

## End-of-week review (copy for each week)
- What worked?
- What failed, and why?
- What did I learn that surprised me?
- What is the plan for next week?

## Time log
| Date | Hours | What I did |
|------|-------|------------|

## Questions to ask collaborators
-
