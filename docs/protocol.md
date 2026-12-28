# DistriCav model and evaluation

## Inputs and neighborhood statistics

The task is transductive semi-supervised node classification. Attributes and edges are visible for every node. Supervision uses training labels. The distribution branch fits signed-log feature scales, empirical midranks and structural role normalization on training nodes. Its statistics include relation-specific moments, differences from neighbors, and a comparison of all neighbors with the nearest 64. Tied neighbors at the cutoff share the remaining mass.

The graph branch uses all neighbors. For each relation it forms a uniform row-stochastic matrix and a similarity-weighted matrix. Similarity weights are proportional to the exponential of −4 times the sum of the mean absolute rank difference and 0.1 times the mean absolute standardized role difference. For either matrix $W$ and a node-message matrix $B$, the two aggregates before normalization are

$$H_1=WB,\qquad H_2=W^2 B-\operatorname{diag}(W^2)B.$$

The subtracted term removes immediate returns to the target. Different paths can still share sources. The model does not assume that all two-hop observations are independent.

The distribution logit $s$ gives a detached probability $q=\sigma(s/1.5)$. Every node sends its prediction. The message retains training membership $T$, the anchor prediction $Tq$ and a zero residual coordinate. The graph branch uses the training prior and shrinkage, along with contrasts between positive and negative soft prototypes. The training mask therefore remains informative. [Distribution encoder](../districav/distribution.py) · [Cavity computation](../districav/beliefs.py)

## Coupling and inference

For an active set of up to 4,096 sampled nodes outside the training set, each branch transforms its logits $x$ using

$$b=5\tanh(x/5),\quad a(x)=\frac{b-\bar b}{\sqrt{\operatorname{Var}(b)+1}},\quad w(x)=\frac{\operatorname{Var}(b)}{\operatorname{Var}(b)+1}.$$

The population variance is measured over sampled nodes with at least one neighbor. Each directional term is half the mean squared distance between the normalized student and detached teacher, multiplied by the detached teacher weight. The combined coefficient is zero for the first ten epochs and increases linearly to 0.25 at epoch 40. The objective also includes class-weighted cross-entropy on the fused logit, half-weighted branch losses and a penalty of 0.05 times the mean squared gate preactivation.

The graph weight is $0.4+0.2\tanh(u)$. Training combines bounded branch scores $3\tanh(x/3)$. At inference each branch adds $x/\max(3,\mathrm{RMS}(x))$ using the stored moving scale. Isolated nodes use the distribution logit. [Model](../districav/model.py) · [Optimization](../districav/optimization.py) · [Training](../districav/train.py)

## Fixed stratified split

We use the [EOGFD split rule](https://github.com/BERA-wx/EOGFD/blob/main/run_eogfd.py#L93-L146). Eligible Amazon indices start at 3305. All nodes are eligible on the other graphs. The two stratified draws each use random state 2. Training receives 40% or 1% of the eligible nodes. Of the remainder, 67% go to testing and the rest to validation. Each budget has its own split.

| Dataset | Labels | Training | Training positives | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| YelpChi | 40% | 18,381 | 2,671 | 9,099 | 18,474 |
| Amazon | 40% | 3,455 | 328 | 1,710 | 3,474 |
| T-Finance | 40% | 15,742 | 721 | 7,792 | 15,823 |
| YelpChi | 1% | 459 | 67 | 15,013 | 30,482 |
| Amazon | 1% | 86 | 8 | 2,822 | 5,731 |
| T-Finance | 1% | 393 | 18 | 12,858 | 26,106 |

We use initialization seeds 952252, 700772 and 855606. Validation occurs before each of 500 parameter updates. Among 19 thresholds from 0.05 to 0.95 we select the largest validation Macro-F1, preferring the earliest epoch and lowest tied threshold. Predictions must strictly exceed that threshold. AUROC uses the positive-class probabilities from the same checkpoint.

The three seeds measure initialization variability on a fixed split. Previous research on these models also used the same public split. The single isolated evaluation covered the 144 selected model instances reported here. It does not establish performance on unseen splits or new graphs.

## Inference and scoring

After the training example in the README, run prediction with the same numerical backend. This reconstructs the eligible holdout IDs from the training and validation partitions and checks the selected validation metrics.

```bash
python -m districav.predict --device cpu --model runs/Amazon/1/districav/952252/model.pt --out predictions/amazon.npz
```

Finalize all predictions before scoring. On the scoring host provide the corresponding labels from the custodian. No threshold search or model selection takes place here.

```bash
python -m districav.score --predictions predictions/amazon.npz --labels holdout/Amazon/1/labels.npz --out metrics.json
```

The command-line tools separate data access by function. The operator controls filesystem isolation. The score output uses fractions, while the comparison tables use percentages.

## Reproducibility checks

For publication we compared the released CPU encoder and the research implementation on synthetic graphs matching each dataset’s feature count and relation count. The two implementations produced identical logits for all 144 stored parameter sets on these fixtures. One optimization step for each of the seven dual-branch methods on each graph shape gave matching gradients and updated parameters. We also recomputed the 144 stored validation metrics from archived probabilities and validation labels.

The public tests use synthetic inputs and published aggregate counts. They do not require private checkpoints. These checks do not constitute a new full-data training run, a fresh test evaluation or validation of the CUDA build on other hardware.
