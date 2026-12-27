# GA-PINN pilot: PointResKAN comparison

**Preliminary results; the data package is marked `publication_ready: false`.** This is a 200-epoch, single-seed pilot of a supervised GA-PINN adaptation, not a reproduction of the paper. Both runs were subsequently resumed toward 5,000 total epochs.

## Setup

PointResKAN with residual branches was compared with a no-skip variant. The latter removes five affine branches and has fewer parameters (1,236,740 versus 1,420,228); this is not a parameter-matched ablation.

Both runs used seed 42, effective batch 8, micro-batches of 2, 5,000 sampled cells and 300 inlet points per case in training, and validation every 10 epochs. Training comprised 100 geometries in two directions. Channel scaling was fitted on training data only. There was no augmentation.

Checkpoints were selected by the minimum validation score on 10 validation geometries. Test evaluation used frozen best-validation checkpoints on 11 test geometries in two directions (22 cases), evaluating the full cell clouds. Cases are averaged equally; no cases.csv denominator was used.

## Pilot results

ResKAN: best validation score 128.7416 at epoch 180; final epoch-200 validation score 140.9504. Test mean speed-magnitude MAE was 0.09725 m/s and pressure MAE was 23.115 Pa.

No-skip KAN: best validation score 130.3547 at epoch 90; final epoch-200 validation score 140.2019. Test mean speed-magnitude MAE was 0.09924 m/s and pressure MAE was 26.164 Pa.

Mean normalized-channel relative L2 values for p/u/v/w were 0.1297/0.6524/0.4567/0.5824 for ResKAN and 0.1412/0.6672/0.4576/0.5887 for no-skip KAN. The corresponding test scores were 182.12 and 185.47.

The score is 100 times the sum of the four normalized-channel relative L2 ratios; it is not a physical percentage. Speed MAE is the absolute difference between velocity magnitudes, not vector error. Pressure MAE is in Pa.

Per-case speed MAE ranged from 0.0065 to 0.1852 m/s for ResKAN and 0.0088 to 0.2028 m/s for no-skip KAN; pressure MAE ranged from 4.62 to 74.92 Pa and 7.02 to 87.48 Pa, respectively.

## Interpretation and limits

ResKAN has lower mean errors in this pilot, but one seed and a non-parameter-matched comparison do not establish general superiority. The full 5,000-epoch runs continue from the pilot state. Because this test set was already examined, any final evaluation on it must be treated as exploratory.

The pilot used Adam with learning rate 0.0004 and weight decay 0.05. The data package is restricted: geometry and CFD files stay in collaboration storage. No raw data, predictions or checkpoints are included in this draft.