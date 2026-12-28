# Graph anomaly detection with 40% labeled nodes

Scores are percentages. Bold marks the largest reported value in each column. A dash indicates a missing value or an inapplicable field.

| Method | Venue | YelpChi AUROC | YelpChi Macro-F1 | Amazon AUROC | Amazon Macro-F1 | T-Finance AUROC | T-Finance Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | — | 66.52 | 57.57 | 89.80 | 79.17 | 87.15 | 70.57 |
| SVM | — | 70.37 | 70.77 | 90.51 | 90.71 | 78.16 | 76.23 |
| ChebyNet | NeurIPS’16 | 78.19 | 65.72 | 94.64 | 91.94 | 88.45 | 80.81 |
| GCN | ICLR’17 | 56.51 | 54.31 | 83.49 | 67.47 | 64.43 | 70.74 |
| GraphSAGE | NeurIPS’17 | 78.31 | 65.49 | 86.95 | 74.17 | 67.12 | 52.71 |
| GAT | ICLR’18 | 57.20 | 54.64 | 93.18 | 91.18 | 73.00 | 53.86 |
| FAGCN | AAAI’21 | 74.23 | 61.18 | 95.00 | 87.29 | — | — |
| GPRGNN | ICLR’21 | 82.25 | 63.19 | 93.72 | 80.66 | 54.82 | 56.25 |
| GATv2 | ICLR’22 | 77.97 | 65.22 | 93.18 | 91.98 | 87.49 | 71.22 |
| ChebyNetII | NeurIPS’22 | 79.45 | 66.94 | 97.47 | 92.26 | 92.69 | 86.34 |
| CARE-GNN | CIKM’20 | 76.19 | 63.32 | 90.67 | 86.39 | 93.79 | 82.59 |
| GraphConsis | SIGIR’20 | 69.83 | 58.70 | 87.41 | 75.12 | 91.42 | 73.46 |
| PC-GNN | WWW’21 | 79.87 | 63.00 | 95.86 | 89.56 | 91.23 | 63.18 |
| H2-FDetector | WWW’22 | 88.77 | 69.44 | 96.89 | 83.92 | 94.31 | 83.84 |
| HUGE | AAAI’25 | 82.50 | 68.30 | 94.20 | 87.50 | 89.80 | 78.40 |
| Grad | WWW’25 | 89.60 | 77.10 | 97.50 | 92.15 | 95.90 | 87.90 |
| SpaceGNN | ICLR’25 | 90.68 | 78.43 | 97.62 | 92.80 | 96.75 | 91.49 |
| BWGNN | ICML’22 | 89.67 | 76.44 | 97.42 | 91.72 | 94.35 | 86.87 |
| AMNet | IJCAI’22 | 78.19 | 66.93 | 94.78 | 91.25 | 88.41 | 72.81 |
| GHRN | WWW’23 | 89.57 | 77.54 | 97.07 | 92.36 | 95.77 | 87.92 |
| SEC-GFD | AAAI’24 | 83.70 | 70.62 | 97.54 | 91.87 | 96.03 | 87.75 |
| BioGNN | WWW’24 | 88.89 | 74.71 | 96.60 | 90.98 | 95.21 | 87.83 |
| APF | ICLR’26 | 79.00 | 66.13 | 90.58 | 77.23 | 89.44 | 83.51 |
| SAGAD | WWW’26 | 83.53 | 69.75 | 97.16 | 90.88 | 95.19 | 89.03 |
| EGNN | ICML’26 | 88.10 | 76.89 | 96.32 | 91.52 | 95.39 | 89.60 |
| EOGFD | TEVC’26 | 89.72 | 77.80 | 97.53 | 92.80 | 96.20 | 91.11 |
| DistriCav | Ours | **97.33** | **89.56** | **98.68** | **93.37** | **97.59** | **93.08** |

DistriCav reports the mean of three initializations on a fixed stratified split. The 26 external rows reproduce the supplied comparison tables. They include the [EOGFD benchmark](https://doi.org/10.1109/TEVC.2026.3670317) and additional published comparisons. We did not retrain these methods. See [the protocol](../docs/protocol.md) and [per-seed measurements](per_seed.csv).
