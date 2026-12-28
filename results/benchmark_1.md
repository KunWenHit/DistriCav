# Graph anomaly detection with 1% labeled nodes

Scores are percentages. Bold marks the largest reported value in each column. A dash indicates a missing value or an inapplicable field.

| Method | Venue | YelpChi AUROC | YelpChi Macro-F1 | Amazon AUROC | Amazon Macro-F1 | T-Finance AUROC | T-Finance Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | — | 59.83 | 53.90 | 83.62 | 74.68 | 82.93 | 61.00 |
| SVM | — | 62.92 | 60.47 | 81.62 | 83.49 | 71.47 | 67.69 |
| ChebyNet | NeurIPS’16 | 71.48 | 63.13 | 87.60 | 85.74 | 85.53 | 77.20 |
| GCN | ICLR’17 | 54.06 | 52.48 | 82.85 | 67.93 | 74.37 | 57.51 |
| GraphSAGE | NeurIPS’17 | 67.58 | 58.41 | 75.37 | 70.78 | 66.35 | 59.03 |
| GAT | ICLR’18 | 50.95 | 50.27 | 73.45 | 60.84 | 52.04 | 53.15 |
| FAGCN | AAAI’21 | 70.92 | 46.27 | 92.07 | 84.82 | — | — |
| GPRGNN | ICLR’21 | 54.19 | 46.07 | 80.77 | 51.14 | 89.57 | 80.47 |
| GATv2 | ICLR’22 | 72.13 | 61.30 | 66.05 | 56.58 | 86.99 | 70.61 |
| ChebyNetII | NeurIPS’22 | 71.67 | 61.66 | 91.89 | 90.36 | 92.89 | 80.25 |
| CARE-GNN | CIKM’20 | 71.96 | 61.25 | 63.87 | 88.30 | 90.73 | 76.25 |
| GraphConsis | SIGIR’20 | 66.41 | 56.79 | 74.11 | 68.59 | 90.28 | 71.73 |
| PC-GNN | WWW’21 | 72.47 | 59.82 | 90.40 | 79.86 | 90.76 | 62.06 |
| H2-FDetector | WWW’22 | 71.92 | 63.45 | 90.05 | 80.10 | 90.65 | 83.27 |
| HUGE | AAAI’25 | 68.50 | 58.60 | 85.30 | 79.20 | 84.70 | 72.50 |
| Grad | WWW’25 | 71.50 | 65.50 | 91.90 | 91.00 | 93.00 | 85.00 |
| SpaceGNN | ICLR’25 | 71.91 | 62.85 | 88.41 | 90.11 | 94.80 | 90.82 |
| BWGNN | ICML’22 | 72.71 | 65.23 | 89.45 | 90.92 | 91.15 | 84.89 |
| AMNet | IJCAI’22 | 72.56 | 62.83 | 89.14 | 88.56 | 87.28 | 70.84 |
| GHRN | WWW’23 | 71.76 | 64.30 | 90.27 | 89.16 | 89.18 | 73.20 |
| SEC-GFD | AAAI’24 | 72.29 | 61.91 | 88.25 | 91.26 | 93.42 | 87.63 |
| BioGNN | WWW’24 | 72.57 | 64.93 | 91.46 | 84.36 | 92.53 | 83.14 |
| APF | ICLR’26 | 72.74 | 61.87 | 89.63 | 75.30 | 88.18 | 83.27 |
| SAGAD | WWW’26 | 73.78 | 62.54 | 89.65 | 77.27 | 93.21 | 89.29 |
| EGNN | ICML’26 | 72.50 | 63.86 | 76.90 | 74.32 | 91.71 | 86.51 |
| EOGFD | TEVC’26 | 71.67 | 65.99 | 92.66 | **91.49** | 93.70 | 87.78 |
| DistriCav | Ours | **87.05** | **74.01** | **93.03** | 91.14 | **96.96** | **91.91** |

DistriCav reports the mean of three initializations on a fixed stratified split. The 26 external rows reproduce the supplied comparison tables. They include the [EOGFD benchmark](https://doi.org/10.1109/TEVC.2026.3670317) and additional published comparisons. We did not retrain these methods. See [the protocol](../docs/protocol.md) and [per-seed measurements](per_seed.csv).
