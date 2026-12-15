# Frozen protocol v1

Frozen 15 December 2026, before any model code or result exists. Any later change creates
v2 and is labelled exploratory. Theory: `theory/theory.pdf`.

## Question

Does seeing propagation direction improve participant-independent EEG workload decoding,
and does the Dirac edge state carry that direction locally?

## Hypotheses

- **H1 (prediction).** The best direction-aware model beats the best direction-blind model
  in recording-level balanced accuracy on both datasets; the 95% participant-cluster
  bootstrap interval of the paired difference excludes zero.
- **H2 (direction is the cause).** On the direction-flip test (Proposition 3), direction-aware
  models lose accuracy (interval excludes zero). For direction-blind models, whole-recording
  second-order features are identical under x+ and x- (Proposition 3); segment-based ones
  are only approximately so. Both are measured, not assumed.
- **H3 (mechanism).** In trained TDB-EEG models, the reversal change of each link's flux has
  the sign of the measured imaginary coherency across that link, above chance.

Each hypothesis is reported whichever way it comes out.

## Data

| | STEW (primary) | COG-BCI (external) |
|---|---|---|
| Participants | 48 | 29, 3 sessions each |
| Labels | rest vs multitask | MATB easy vs difficult |
| Channels | 14 | 62 common EEG channels (TP9 is ECG; Cz absent for participants 1-9) |
| Recording | 150 s at 128 Hz | 5 min, resampled 500 to 128 Hz, central 38,400 samples |
| Licence | as distributed | CC BY 4.0 |

COG-BCI is used without any retuning: every choice below is fixed on STEW inner folds only.

## Preprocessing (identical for every model)

1. Constant detrend; 4th-order Butterworth band-pass 1-45 Hz, zero-phase (`sosfiltfilt`).
2. Channel z-scoring with mean and SD from outer-training participants only; clip at +/-8 SD.
3. Each recording is read as one continuous sequence of 3-second steps:
   STEW 19,200 samples = 50 steps exactly; COG-BCI 38,400 samples = 100 steps exactly.
   No samples are discarded, so time reversal maps steps onto steps (Lemma 1).
4. Direction tests are applied after preprocessing.

## Graph

Symmetric 3-nearest-neighbour graph on MNE `standard_1005` coordinates. Each link is oriented
from posterior to anterior (smaller to larger y; ties broken by smaller x). Link weight
k_l = exp(-d_l / mean d), with d_l the electrode distance.

## Models

All neural models share one encoder: a small temporal CNN applied identically to every
channel at every step. They have parameter counts within 10% of each other.

Direction-blind:
1. Band power (delta to gamma; Welch, 2 s symmetric Hann window, 1 s hop, which tiles both
   recordings exactly) + logistic regression.
2. Riemannian tangent space of the channel covariance + logistic regression.
3. Graph-free temporal CNN (encoder + mean over channels and steps).
4. Temporal GCN: node-only linear recurrence with symmetric normalised adjacency and
   orientation-free readouts (node energy, Dirichlet energy).

Direction-aware:
5. **TDB-EEG (proposed):** Dirac core with Cayley step, node input, readouts = node energy,
   edge energy and link fluxes, time-averaged, then a small MLP.
6. Engineered temporal GCN: model 4 plus an orientation-odd two-channel link readout
   (Proposition 2 remark), the fair comparator for TDB-EEG.

Ablations: TDB-EEG with energy readouts only (direction-blind for a linear encoder by
Corollary 2); TDB-EEG with electrode labels shuffled.

## Training and selection

- Outer: leave-one-participant-out (48 folds STEW, 29 folds COG-BCI).
- Inner: 5 grouped participant folds for hyperparameters and early stopping. The grid is
  learning rate {1e-3, 3e-3} x hidden width {16, 32}; for TDB-EEG also step h in {0.1, 0.5}
  and memory lambda in {0.8, 0.95}. The same budget of configurations applies to every model.
- 5 seeds: 1729, 2718, 31415, 57721, 65537. AdamW, at most 100 epochs, patience 15.
- Test labels are used once, after selection.

## Evaluation

- Primary: recording-level balanced accuracy (mean of step probabilities per recording).
  Secondary: ROC-AUC, Brier score, ECE.
- 95% intervals: participant-cluster bootstrap, 10,000 resamples, keeping each person's
  recordings together. Paired model comparisons use the same resamples, Holm-corrected
  across the comparisons of each hypothesis.
- **Direction-flip test (main mechanism test):** 20 surrogate draws per test recording,
  x+ and x- sharing each draw. Report accuracy(x+) - accuracy(x-) and the mean absolute
  change in predicted probability. Plain time reversal is reported as a supplement.
- **Flux check:** per link, the sign agreement between the flux reversal change and the
  measured imaginary coherency weighted by w_o (Theorem 2), against a permutation null.

## Compute

Runs execute on NForce (RTX 3060) only after Ram approves each launch. A one-fold timing
check comes first, and a firm estimate is given before the full runs.
