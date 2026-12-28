# Ablation study

All methods share the same three initialization seeds and stratified split per dataset and budget. The table codes below are also the method arguments for `python -m districav.train`. A direction indicates the teacher and student in the alignment loss.

| Method | Intervention |
| --- | --- |
| `districav` | Full distribution and cavity branches with bidirectional score alignment. |
| `distribution_only` | Train the distribution encoder alone, retaining the static graph statistics. |
| `joint_prediction` | Keep both branches, their supervised losses and the gate. Remove both alignment directions. |
| `without_graph_guidance` | Remove only the graph-to-distribution loss. |
| `without_distribution_guidance` | Remove only the distribution-to-graph loss. Detached predictions still enter the graph branch. |
| `uniform_propagation` | Replace the cavity branch with uniform propagation using the same soft prediction source and training mask. |
| `bidirectional_kl` | Replace alignment by two directional KL losses at temperature 1.5 with the same weight schedule. |
| `uniform_without_graph_guidance` | Disable graph guidance in the uniform branch for the interaction contrast. |

The uniform replacement also changes the branch encoder and gate cues. Its difference from the full model measures the branch as a whole. KL and alignment use different gradient scales, so a comparison of the two losses does not isolate the variance weight.

## 40% supervision

| Method | YelpChi AUROC | YelpChi Macro-F1 | Amazon AUROC | Amazon Macro-F1 | T-Finance AUROC | T-Finance Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_without_graph_guidance` | 96.09 ± 0.15 | 85.16 ± 0.10 | 98.31 ± 0.10 | 92.41 ± 0.56 | 97.54 ± 0.18 | 93.21 ± 0.11 |
| `bidirectional_kl` | 97.23 ± 0.14 | 89.91 ± 0.26 | 98.32 ± 0.13 | 93.85 ± 0.50 | 97.23 ± 0.44 | 93.00 ± 0.27 |
| `uniform_propagation` | 96.42 ± 0.02 | 87.51 ± 0.26 | 98.45 ± 0.15 | 93.34 ± 0.13 | 97.53 ± 0.15 | 93.42 ± 0.21 |
| `without_distribution_guidance` | 97.32 ± 0.06 | 89.47 ± 0.06 | 98.49 ± 0.05 | 93.45 ± 0.70 | 97.64 ± 0.15 | 93.06 ± 0.26 |
| `without_graph_guidance` | 96.61 ± 0.13 | 86.23 ± 0.64 | 98.31 ± 0.18 | 92.41 ± 0.66 | 97.63 ± 0.01 | 93.11 ± 0.31 |
| `joint_prediction` | 96.58 ± 0.17 | 86.36 ± 0.42 | 98.39 ± 0.21 | 92.63 ± 0.21 | 97.44 ± 0.06 | 92.60 ± 0.37 |
| `distribution_only` | 94.38 ± 0.24 | 83.84 ± 0.36 | 98.04 ± 0.09 | 91.35 ± 0.60 | 97.16 ± 0.33 | 92.33 ± 0.18 |
| `districav` | 97.33 ± 0.06 | 89.56 ± 0.22 | 98.68 ± 0.05 | 93.37 ± 0.32 | 97.59 ± 0.12 | 93.08 ± 0.11 |

## 1% supervision

| Method | YelpChi AUROC | YelpChi Macro-F1 | Amazon AUROC | Amazon Macro-F1 | T-Finance AUROC | T-Finance Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_without_graph_guidance` | 83.52 ± 0.64 | 71.03 ± 0.57 | 94.65 ± 0.95 | 88.90 ± 0.58 | 96.28 ± 0.13 | 88.88 ± 0.33 |
| `bidirectional_kl` | 86.84 ± 0.39 | 73.43 ± 0.28 | 93.61 ± 2.90 | 88.80 ± 0.77 | 96.24 ± 0.19 | 90.96 ± 0.55 |
| `uniform_propagation` | 84.86 ± 0.43 | 71.70 ± 0.31 | 93.70 ± 0.98 | 90.83 ± 0.16 | 96.73 ± 0.32 | 92.14 ± 0.03 |
| `without_distribution_guidance` | 85.63 ± 0.78 | 73.90 ± 0.50 | 93.47 ± 2.27 | 88.77 ± 0.62 | 96.24 ± 0.32 | 91.32 ± 0.71 |
| `without_graph_guidance` | 84.13 ± 0.35 | 71.50 ± 0.11 | 93.19 ± 3.60 | 88.93 ± 0.56 | 96.32 ± 0.16 | 89.37 ± 0.49 |
| `joint_prediction` | 83.94 ± 0.27 | 71.78 ± 0.17 | 93.19 ± 3.60 | 88.93 ± 0.56 | 96.32 ± 0.16 | 89.37 ± 0.49 |
| `distribution_only` | 83.34 ± 0.79 | 70.69 ± 0.51 | 95.04 ± 0.59 | 88.95 ± 0.65 | 96.15 ± 0.21 | 88.28 ± 0.54 |
| `districav` | 87.05 ± 0.54 | 74.01 ± 0.44 | 93.03 ± 0.41 | 91.14 ± 0.40 | 96.96 ± 0.08 | 91.91 ± 0.22 |


## Interpreting the comparisons

The per-seed CSV uses unit-scale metrics. The tables below show percentages, with sample standard deviation across seeds. The same nodes are shared across seeds. These comparisons do not measure variation across random splits.

At 1% supervision, joint prediction and the model without graph guidance have identical selected predictions on Amazon and T-Finance. Both selected epochs before guidance began. The three Amazon runs selected epochs 2–3 and all three T-Finance runs selected epoch 7.

For the interaction in [paired differences](../results/paired_differences.csv), subtract the effect of graph guidance with the uniform branch from the effect with the cavity branch. The mean Macro-F1 interaction on YelpChi was +0.98 points at 40% and +1.85 at 1%. The corresponding values on T-Finance were −0.24 and −0.72 points.
