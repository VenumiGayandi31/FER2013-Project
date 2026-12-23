# Task 2 report section: structure and checklist

The marking criteria for a 1st (70%+) ask for "rigorous and systematic experimentation with
comprehensive comparisons and insightful critical analysis", and say that model selection
should be "convincingly justified, demonstrating excellent understanding of generalisation,
performance trade-offs, and limitations". The structure below is built to show those things.
Suggested length: about 900–1,100 of the group's 3,000 words. Write it in your own words,
using your own numbers.

## 3.1 Experimental design (~150 words)
- Aim: improve the Task 1 baseline, which overfits badly (train acc ~99% vs val ~52%; val loss rises from ~1.4 to ~3.7).
- Controls: same split, optimiser, lr, batch size, epochs, seeds, best-epoch rule, and metrics.
  Only one factor changes per experiment.
- Validation set: the same 20% of the train folder as Task 1 (random_split, seed 42; 5,742 images). The test set is untouched until the end.
- Selection metric: validation accuracy (as in Task 1). Macro precision, recall and F1 are reported too, because FER2013 is imbalanced (disgust has only 436 training images).


## 3.2 Strategies and results (~450 words, ~100 per strategy)
For each strategy, cover: **why** it should help (mechanism) → **what** you varied →
**result** (Δ vs baseline) → **interpretation** (gap, curves, per-class recall).
- Dropout: regularisation, prevents co-adaptation (Srivastava et al., 2014).
- Batch normalisation: stabilises and speeds up optimisation (Ioffe & Szegedy, 2015). Comment on convergence speed.
- Weight decay: decoupled AdamW (Loshchilov & Hutter, 2019). Explain why it is decoupled rather than L2 in Adam.
- Data augmentation: invariance to pose, framing and occlusion. Explain why horizontal flip is label-preserving for faces.

Figures and tables to include:
- **Table:** `figures/all_experiments_table.csv` (all runs: Acc, macro P/R/F1, gap, Δ vs baseline)
- **Figure:** `figures/best_per_strategy_curves.png` (validation curves of the baseline and the best variant of each strategy)
- **Figure:** `figures/all_experiments_gap.png` (generalisation gap)
- Optional: `figures/all_experiments_per_class.png` (per-class recall heatmap)

## 3.3 Ablation study (~200 words)
- The combined model, and the effect of removing each strategy: `figures/ablation_table.csv` and `figures/ablation_contribution.png`.
- Are the gains additive? Overlapping regularisers (e.g. dropout + augmentation) often give
  less together than the sum of their separate gains. Explain why.
- Did any strategy hurt when combined, e.g. too much regularisation leading to under-fitting at 20 epochs?

## 3.4 Model selection and generalisation (~150 words)
- The selected configuration and why: the validation evidence, a smaller gap, and acceptable cost.
- The test result reported **once** (`figures/test_results.csv`, `figures/final_test_confusion.png`).
  Is the test score consistent with validation? If yes, this supports a reliable selection.
- Remaining main confusions (typically fear ↔ sad, disgust → angry) and the effect of class imbalance.

## 3.5 Critical discussion and limitations (~150 words)
- Advantages and limitations of each strategy (training time, convergence, under-fitting risk, BN train/eval behaviour).
- Limitations of the study: fixed 20-epoch budget (penalises augmentation, which converges slowly);
  seeds (if only 1 was used, differences < ~1% may be noise); a single validation split; no LR schedule;
  only one factor tuned at a time.
- Future work: class-weighted loss or oversampling for disgust/fear, LR scheduling, deeper or
  pre-trained networks, more epochs for the augmented model.

## Individual contribution (Member 2)
Implemented the shared experiment pipeline, the four strategy experiments, the combined model
and leave-one-out ablation, the comparative analysis, and best-model selection and export for Task 3.
