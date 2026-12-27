# PointResKAN — interrupted single-seed baseline

The planned 5,000-epoch runs were stopped at the user's request after logged epochs 652 (ResKAN) and 671 (KAN). The latest validation checkpoints were at epochs 650 and 670; the best-validation checkpoints were preserved separately. This is not a completed 5,000-epoch result.

## Setup

Steady supervised GA-PINN adaptation, same fixed split, seed 42, Adam with weight decay 0.05, LR 0.0004 throughout the observed run, micro-batch 2, validation every 10 epochs. The KAN variant disables residual skips. The architectures are not parameter-matched.

## Results

| Metric | ResKAN | KAN |
|---|---:|---:|
| Best validation score (epoch) | 124.643 (240) | 122.951 (270) |
| Last validation score (epoch) | 151.859 (650) | 139.541 (670) |
| Exploratory test speed-magnitude MAE (m/s) | 0.09371 | 0.09132 |
| Exploratory test pressure MAE (Pa) | 24.369 | 21.138 |
| Exploratory test normalized-channel score | 177.271 | 175.498 |

The test evaluation used frozen minimum-validation checkpoints on 11 test geometries and two directions (22 cases). Speed MAE is the absolute difference of magnitudes, not vector error. The score is 100 times the sum of normalized-channel relative L2 values for p, u, v and w; it is not a physical percentage. No cases.csv denominators were supplied.

## Interpretation and limitations

Validation worsened after the observed best checkpoints while training continued; this is consistent with overfitting, though it does not prove that a later learning-rate drop could not have improved the 5,000-epoch run. In a retrospective simulation with validation every 10 epochs, patience 20 checks and min_delta 0, ResKAN would stop at epoch 440 and KAN at 470, retaining epochs 240 and 270 respectively. This is post hoc, not a prospective result.

KAN has lower observed validation and test scores in this one seed, but the architectures are not parameter-matched. The test set was already viewed during the pilot, so these test results are exploratory. No variance or statistical significance is established from one seed.

## Provenance

Frozen best and last checkpoints, histories, logs and evaluation outputs are preserved locally. Geometry, CFD data, predictions and weights are not included in this report.