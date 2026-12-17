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

## Amendment A (15 December 2026, written before any result existed)

Implementation details fixed while writing the code; none were informed by data.

1. **COG-BCI length.** MATB runs last about 299.4 s, so each run is the central 38,016 samples
   (297 s, 99 steps of 3 s). The recording unit is one MATB easy or difficult run per session:
   29 participants x 3 sessions x 2 runs. Welch segments still tile exactly ((38,016 - 256) / 128 is an integer).
2. **Training and prediction.** Neural models train on random contiguous crops of half a recording
   and predict once per recording from the full recording. Classical models compute their features
   over the whole recording.
3. **Compute-driven reduction of the selection.** Inner folds: 3 (not 5). Every neural model gets
   the same 4 configurations: width {16, 32} x learning rate {1e-3, 3e-3}. Core settings are fixed,
   not tuned: lambda = 0.9 for every recurrent model, h = 0.25 for TDB-EEG. Logistic regression: C in
   {0.01, 0.1, 1, 10}. Selection uses seed 1729; the final epoch count is the median of the selected
   configuration's inner best epochs; final models use all 5 seeds and their probabilities are averaged.
4. **Readouts.** Model 4 (temporal GCN): node energy, Dirichlet energy and endpoint-symmetric link
   products x_i^c x_j^c' + x_j^c x_i^c' (c' = c + 1 mod width). Model 6 is identical except for a
   minus sign, so the only difference between them is the symmetry of the link readout.
   Model 3 (graph-free): per-channel time averages of the encoder output and its square.
5. **H1 decision rule.** Each direction-aware model is compared with each direction-blind model
   (paired, Holm-corrected over the four blind models). H1 holds for a model if every corrected
   interval excludes zero. The best-versus-best comparison is reported descriptively only.
6. **Shuffled-electrode ablation.** One fixed random permutation (seed 20261215) of the channels
   relative to the electrode positions, used for training and testing.
7. **Surrogates.** Computed on the scaled and clipped test recordings and not clipped again.
   Every model sees the identical surrogates (seeded by participant and draw).
8. **H3 flux check.** First surrogate draw of every test recording, every seed. The statistic is the
   pooled sign agreement between the observed flux change and the Theorem 2 prediction. The null
   permutes link labels within each recording, and H3 holds if p < 0.05.

## Amendment B (16 December 2026, after seeing interim STEW results, before any COG-BCI run)

Interim STEW results (TDB-EEG 46 of 48 folds) showed band power as the strongest model and almost no
effect of the direction-flip test. This motivated one question the protocol did not test: does
direction add information on top of band power? Two models are added:

- **Hybrid**: band power (computed inside the model from the same input: 3-s steps, symmetric Hann
  window, which tiles the input exactly) plus the full TDB-EEG core with flux readouts; separate
  normalisation of the two feature groups, one MLP head. Direction-aware.
- **Hybrid-blind**: identical but without flux readouts. Direction-blind (control).

Test: hybrid minus hybrid-blind and hybrid minus band power (paired, Holm over the two), plus the
direction-flip test and the flux check on the hybrid. Because the models were added after STEW
results were seen, **their STEW results are exploratory; COG-BCI is the confirmatory test.**
Everything else in the protocol is unchanged, and the original hypotheses are still reported in full.

## Amendment C (16 December 2026, before any COG-BCI result, before any new dataset is opened)

Purpose: turn the study into one whose conclusions hold whichever way the results go. STEW has been
seen, so everything below is exploratory on STEW and confirmatory on the other data.

1. **More data, declared in advance.** Confirmatory datasets: COG-BCI MATB easy vs difficult
   (unchanged); COG-BCI N-back 0-back vs 2-back, a second paradigm in the same download; and
   EEG During Mental Arithmetic (Zyma et al. 2019, PhysioNet, PDDL licence; about 20 channels;
   rest vs serial subtraction; ICA-cleaned by the authors). STEW is exploratory.
2. **Positive control: can the models see direction in real EEG at all?** Two levels, so a failure is
   interpretable:
   (a) capability: within each participant, tell x+ from x- across independent surrogate draws
       (train on some draws, test on others). This tests whether a model can read inter-electrode
       lag signs from real EEG at all;
   (b) consistency: the same task with leave-one-participant-out, which also requires a propagation
       direction shared across people.
   Band power and Riemannian features are at chance by Propositions 1 and 3; this is checked.
3. **Equivalence tests with margins fixed now.** A null claim is made only if the 90% bootstrap
   interval lies inside the margin (two one-sided tests at 5%): +/-0.02 balanced accuracy for the
   direction-flip effect, for hybrid minus hybrid-blind, and for TDB-EEG minus TDB-EEG energy-only.
   Otherwise a non-significant result is reported as inconclusive.
4. **Sensitivity.** TDB-EEG with step h in {0.05, 1.0} besides 0.25 (Theorem 2 is a small-h
   statement). Common-average re-referencing for band power and TDB-EEG, because lag estimates depend
   on the reference. Both on every confirmatory dataset.
5. **Artefact and order checks.** An artefact-only model (log SD, log peak-to-peak, drift) and band power
   without delta and gamma. Where the condition order is fixed (rest before task in STEW and the
   mental-arithmetic data), this is stated as a limitation, and the drift feature is reported on its own.
   For COG-BCI the documented task order is checked and used.
6. **Primary and secondary results.** Primary: H1, H2 and the positive control (2a) on each
   confirmatory dataset. Everything else is secondary and labelled as such. Holm correction within
   each family of comparisons, as before.

## Amendment D (16 December 2026, before any file of the new datasets was opened)

**Five independent datasets.** Confirmatory, beside COG-BCI and the mental-arithmetic data:
- **Wang 2022** (OpenNeuro ds004148; 60 participants x 3 sessions; 64-channel Brain Products,
  reduced to the channels common to all recordings; tasks performed with eyes closed). Two
  contrasts: eyes-closed rest (0) vs serial subtraction (1), which has a fixed order; and music (0)
  vs serial subtraction (1), whose order was counterbalanced by design.
- **Shin 2018** (TU Berlin; 26 participants; n-back in interleaved blocks). Contrast: 0-back (0) vs
  2-back (1). The unit is one task block, so each participant contributes many blocks of both kinds.
- COG-BCI N-back: zeroBACK (0) vs twoBACK (1), every session.
The order-controlled contrasts (COG-BCI, Wang music vs subtraction, Shin) are reported next to the
fixed-order ones, so any effect of recording order is visible.

**Recording length.** For each dataset, one rule fixed before looking at any signal: the central
K x 3 s of every recording, where K is the largest number of whole 3-s steps that every recording of
that dataset contains, read from the file headers only. All lengths are multiples of 128 samples,
so the Welch segments of the band-power baseline tile exactly.

**Density curve (secondary).** On COG-BCI MATB and Wang subtraction vs music: the same analysis on
electrode subsets of 32 and 19 electrodes (chosen by farthest-point sampling on the standard
positions, which does not use any signal), and on the 14 STEW electrode positions. Models: band power,
TDB-EEG, hybrid, hybrid-blind, engineered GCN. Question: does the direction effect grow with density?

**Mechanism readings (secondary, inference only, no extra training).**
1. Band-resolved flip test: flip the inter-electrode lag sign only inside one band (theta, alpha,
   beta) to see which band carries any direction effect.
2. Measured travelling-wave direction: a front-to-back index per recording from the imaginary
   cross-spectrum along the anterior-posterior links, compared between conditions (paired, by
   participant). This tests the published report of more forward alpha waves under load.
3. Per-link flux maps of the trained TDB-EEG models.

## Amendment E (16 December 2026, compute plan, before any result of the analyses it concerns)

Running every model on every dataset and variant with full selection would take weeks on one GPU.
- **Primary analyses keep full rigour** (inner selection, 5 seeds): on every confirmatory dataset,
  band power, Riemannian, graph-free, temporal GCN, engineered GCN, TDB-EEG, TDB-EEG energy-only,
  TDB-EEG shuffled, hybrid, hybrid-blind, artefact-only and mid-band; and the positive control
  (direction variant) for band power, Riemannian, graph-free, temporal GCN, engineered GCN, TDB-EEG and hybrid.
- **Secondary analyses** (step-size sensitivity, common-average reference, density curve) reuse the
  configuration and epoch count that the primary run selected for the same model and outer fold
  (the h variants reuse TDB-EEG's), and use 3 seeds (1729, 2718, 31415). This removes repeated
  selection, not any test data protection: selection was already done on training participants only.
- The within-participant capability test (amendment C 2a) is run after the primary results, on the
  datasets where the across-participant positive control is not above chance.

## Amendment F (17 December 2026, before any confirmatory result; only STEW results have been seen)

**Wider question.** The study asks what information EEG workload decoders rely on, not only whether
direction helps. The theory (Propositions 4-5, Corollary 3, Definition 1 of `theory/theory.tex`) defines
an exact ladder of test-time surrogates: the per-channel phase surrogate x° keeps only the channel
spectra; the shared-phase surrogate x+ keeps the full second-order cross-spectral description and
nothing else; the flip x- reverses only its antisymmetric (direction) part; the recording itself also
holds everything beyond second order.

**Primary measures**, for every model on every confirmatory task, from models trained on the original
recordings: R_spec = A(x°) - 1/2, R_cross = A(x+) - A(x°), R_beyond = A(x) - A(x+) (A = test AUC,
probabilities averaged over seeds, surrogate AUCs averaged over 20 draws), and the direction reliance
of Proposition 3 (balanced accuracy on x+ minus x-, as in v1; its AUC form is also reported). Each with a
95% participant-cluster bootstrap interval (10,000 resamples), a two-sided bootstrap p-value for
R != 0 with Holm correction across models within each task and rung, and a TOST equivalence decision
(90% interval inside +-0.02 AUC) for any claim that a model does not rely on a rung.
x° draws are seeded by (participant, draw, 11); the x+ / x- draws are exactly those of v1.

**Reading the measures.** R_dir compares two equally shifted surrogates. R_cross and R_beyond are
reliance of a trained model, not information content, because a surrogate can also be unlike the
training data. Corollary 3 gives exact reference points that every run must reproduce (a failure is a
bug, not a result): the Riemannian model has R_beyond = 0 and R_dir = 0 exactly.

**Positive controls** (trained, full selection, 5 seeds): three variants in which the two classes are
two versions of the same recording that differ in one rung only (one draw per recording, seed 99):
direction (x+ vs x-, unchanged from amendment C), cross (x+ vs x°) and beyond (x vs x+). They show
whether each model *can* use a rung when it carries the label. Run on STEW, Mental Arithmetic and
Shin N-back, for band power, Riemannian, graph-free, EEGNet, TDB-EEG and hybrid. The direction
control on COG-BCI and Wang (amendment E) is dropped: it repeats the same capability question at a
much larger cost.

**Two standard baselines** are added to every primary run so the audit covers networks the field uses:
EEGNet (F1 = width/2, D = 2, temporal kernel 64 = 0.5 s) and ShallowConvNet (width + width/4 filters,
temporal kernel 13 and pooling 38 / 8, the published values rescaled to 128 Hz), each applied to every
3-s step with step features averaged, the shared head, and the same grid, selection and seeds. They are
not parameter-matched; their parameter counts are reported.

**Datasets.** STEW is the development dataset: every STEW result so far was seen while designing this
amendment. It is rerun in full under this amendment (results/stew_f) and reported as development.
The confirmatory tasks are Mental Arithmetic, Shin N-back, COG-BCI MATB, COG-BCI N-back, Wang
arithmetic and Wang music. Nothing in this protocol changes after the first confirmatory result.
Cross-dataset summaries (secondary): for each model and rung, the sign of the estimate on each
confirmatory task and a DerSimonian-Laird random-effects mean.

**Earlier hypotheses.** H1-H3 and amendments B-E remain as specified and are reported as secondary
analyses.
