# 🧠 ENFS-Uni0 — Interpretability Playground

**Evolving Neuro-Fuzzy System based on Uni-Nullneurons**  
*Inspect how fuzzy knowledge changes with a nonstationary data stream.*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![Status](https://img.shields.io/badge/status-experimental-E0A13D) ![Paper](https://img.shields.io/badge/Neurocomputing-2021-137A7F)

Welcome! This repository demonstrates the **ENFS-Uni0** research model through readable IF–THEN rules, evolving Gaussian membership functions, feature relevance, geometric rule changes and exact local explanations. It contains two clearly separated variants:

- **Upstream**: the existing `ENFS_Uni0` classifier in [Kaike's evolvingfuzzysystems](https://github.com/kaikerochaalves/evolvingfuzzysystems), used unchanged as a reference.
- **Revised candidate**: an experimental implementation guided by the original paper, restoring weighted AND/OR logic, incremental feature relevance, supervised ADPA and offline Bolasso. It is **not** an official library release or a reproduction of the paper's tables.

## 📄 Published paper

Paulo Vitor de Campos Souza and Edwin Lughofer. *An evolving neuro-fuzzy system based on uni-nullneurons with advanced interpretability capabilities*. Neurocomputing 451 (2021), 231–251.

**[Read the paper](https://doi.org/10.1016/j.neucom.2021.04.065)** · [Library and source](https://github.com/kaikerochaalves/evolvingfuzzysystems) · [Library archival DOI](https://doi.org/10.5281/zenodo.15748291)

---

## 🔍 Interpretability first

![An actual rule learned on the sensor stream](example_output/revised_sensors_2/rule_card.png)

For example, the actual final rule R002 in the default sensor demonstration has the compact representation:

```text
IF Sensor A is High (impact 1.000)
   OR Sensor B is High (impact 0.670)
THEN coefficients [Class 0: -0.2529, Class 1: +0.2529]
```

The noise feature has impact 0.190 and is hidden **only for display** at threshold 0.20. The numerical Gaussian centers and widths are exported along with the linguistic labels, which are descriptive labels based on the warm-up terciles. Class coefficients are signed score weights, not probabilities. They should be interpreted with the rule firing levels and the bias, not as a standalone classification.

[Full rules](example_output/revised_sensors_2/rules_final.txt) · [Compact rules](example_output/revised_sensors_2/rules_compact.txt) · [Initial rules](example_output/revised_sensors_2/rules_initial.txt)

### Feature relevance evolves with the stream

![Incremental relevance](example_output/revised_sensors_2/feature_relevance.png)

In this example, the predictive sensor changes gradually from A to B. B increases from 0.007 to 0.670; A remains at 1.0 because the feature statistics retain all previous observations. This is not a claim of instantaneous drift detection.

### Logical neuron behavior

![Logical operators](example_output/operator_surfaces.png)

The main revised candidate uses the two valid endpoint cases (weighted product AND and probabilistic-sum OR). An optional interior ordinal-sum special case is provided for teaching; its conventions are documented explicitly.

### Evolving rule geometry and meaning

![Gaussian memberships](example_output/revised_sensors_2/memberships.png)

![Persistent rule](example_output/revised_sensors_2/persistent_rule.png)

![Rule change](example_output/revised_sensors_2/rule_change.png)

### Local prediction explanation

![Exact score decomposition](example_output/revised_sensors_2/local_explanation.png)

For every explained observation, the bias plus the signed contributions of active rules exactly reconstruct the emitted class scores. The explanations use the state **before** learning the corresponding label.

---

## 🧩 Model architecture

```mermaid
flowchart TD
  A[Input data stream] --> B[ADPA: cloud discovery]
  A --> C[Incremental class separability]
  B --> D[Gaussian membership functions]
  C --> E[Weighted logical neurons]
  D --> E
  E --> F[Offline Bolasso selection]
  F --> G[Indicator-based RLS]
  G --> H[Class scores and prediction]
  E --> I[Readable fuzzy rules]
  G --> I
  H --> J[Prequential evaluation]
  J --> K[Observe label and update]
  K --> B
  K --> C
```

The diagram summarizes the **revised** path. Bolasso is applied only during batch initialization, not for online-born rules. See [method notes](docs/METHOD.md) for all reconstruction choices and differences.

## 📊 Educational experiments

![Paired comparison](example_output/comparison.png)

Three paired seeds (42, 0, 1), 900 observations per stream, 180 for warm-up and 720 for test-then-train evaluation. The variants share a 10-rule cap, forgetting factor 0.99, training-only scaling and the same data. The initialization algorithms differ intentionally.

| Scenario | Upstream accuracy | Revised accuracy | Paired wins (revised) |
|---|---:|---:|---:|
| Binary geometry | 87.78% | 89.77% | 3/3 |
| Multiclass geometry | 87.96% | 87.22% | 0/3 |
| Sensor relevance | 93.89% | 95.00% | 3/3 |

![Prequential sensor stream](example_output/revised_sensors_2/accuracy.png)

In the seed-42 sensor demonstration, the revised model obtains 95.0% accumulated accuracy and 100% in the final 75 observations, versus 75.28% for its frozen warm-up model. Rule count evolves from 3 to 10; 88 rule appearances and 81 disappearances are observed. This high turnover merits further analysis despite good predictive accuracy. The multiclass result is less favorable and is retained intentionally.

[All paired results](example_output/comparison.csv) · [Summary](example_output/paired_summary.json)

---

## 📂 Repository structure

```text
ENFS-Uni0-Playground/
├── enfs_uni0_revised.py       # Independent experimental model
├── inspect_rules.py          # Rule identity, readable rules and exact local scores
├── streams.py                # Controlled synthetic data and drift
├── demo.py                   # Prequential experiments and rule export
├── compare.py                # Paired upstream/revised comparison
├── plots.py                  # Scientific figures
├── app.py                    # Optional Streamlit playground
├── docs/
│   ├── METHOD.md             # Equation-to-code mapping and limitations
│   └── UPSTREAM_REVIEW.md    # Draft maintainer review; not submitted
├── tests/
│   └── test_core.py          # Operator, structure and explanation checks
├── example_output/
│   ├── revised_sensors_2/    # Rules, snapshots, figures and history
│   ├── revised_geometry_2/
│   ├── revised_geometry_3/
│   ├── upstream_sensors_2/
│   ├── upstream_geometry_2/
│   ├── upstream_geometry_3/
│   ├── comparison.csv
│   ├── comparison.png
│   ├── operator_surfaces.png
│   └── paired_summary.json
├── requirements.txt
├── requirements-upstream.txt
├── requirements-playground.txt
├── CITATION.cff
└── README.md
```

## 🚀 Quick start

Extract the archive or clone the repository after it is published. From its root:

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python demo.py
```

Explore other options:

```bash
python demo.py --scenario geometry --classes 3
python demo.py --drift recurring --max-rules 15
python demo.py --connective AND --weighting single
python demo.py --connective MIXED
python demo.py --lambda-ff 1.0
```

To compare with the library version (requires Git and network access):

```bash
python -m pip install -r requirements-upstream.txt
python demo.py --variant upstream --scenario sensors
python compare.py --seeds 42 0 1
```

The pinned upstream commit is `9eae7e02da05cfde64d23ad450d77bd288911f22`. No upstream source is copied into this repository.

### Minimal Python API

```python
from enfs_uni0_revised import ENFS_Uni0_Revised

model = ENFS_Uni0_Revised(n_features=3, n_classes=2,
                          max_rules=10, lambda_ff=0.99,
                          random_state=42)
model.fit(X_initial, y_initial)  # normalized training-only inputs
for x, y in zip(X_stream, y_stream):
    prediction = model.predict_one(x)
    model.learn_one(x, int(y))
```

Use integer class indices `0 ... n_classes-1`. The number of classes is configured at construction; new unknown labels are not automatically expanded. `fit` expects a fresh model. `learn_one` also supports single-sample initialization. With the optional upstream dependency, replace the import with `from evolvingfuzzysystems.classification import ENFS_Uni0` to run the existing baseline.

## 🖥️ Interactive playground

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

The interface includes six tabs: **Fuzzy rules**, Feature relevance, Rule evolution, Memberships, Local explanations, and Performance. Select historical states, inspect a persistent rule, export a compact rule base and compare prediction contributions. The upstream option requires `requirements-upstream.txt` as well. The UI was syntax-checked; live Streamlit execution was not available during this validation.

## 🧪 Validation and scope

```bash
python -m unittest discover -s tests -v
```

12 tests passed with the temporary upstream source snapshot available (the upstream test is skipped if its optional dependency is absent). They cover endpoint operators, the interior special-case properties on a discrete grid, zero-weight endpoint neutrality, feature separability, supervised rule birth, dimensions, finite states, exact explanation decomposition, deterministic repeated runs, and multiclass predictions.

The revised candidate is intentionally experimental. It preserves paper mechanisms but uses explicit reconstruction choices for ADPA, widths, valid endpoint parameterization, Bolasso regularization and rule-state changes. The upstream comparison uses the inspected source logic, not an installed wheel. It does not show general superiority, numerical identity with MATLAB, or validated human interpretability. See [METHOD.md](docs/METHOD.md) and [proposed maintainer review](docs/UPSTREAM_REVIEW.md). No upstream changes have been submitted.

## 📚 Citation

Please cite the original paper and the upstream library when using the corresponding implementation:

```bibtex
@article{DECAMPOSSOUZA2021231,
  title = {An evolving neuro-fuzzy system based on uni-nullneurons with advanced interpretability capabilities},
  author = {de Campos Souza, Paulo Vitor and Lughofer, Edwin},
  journal = {Neurocomputing},
  volume = {451},
  pages = {231--251},
  year = {2021},
  doi = {10.1016/j.neucom.2021.04.065}
}
```

Library: Kaike Sa Teles Rocha Alves, *Evolvingfuzzysystems: a new Python library* (Zenodo, 2025). [DOI](https://doi.org/10.5281/zenodo.15748291).

The paper's authors and the upstream library maintainer are credited for their respective work. The candidate software license remains to be confirmed by the author; no license is implied by the article's access status. The upstream library's own license applies to its separately installed code.

**Making evolving fuzzy knowledge readable, inspectable and auditable.**
