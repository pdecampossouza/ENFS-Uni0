# Proposed maintainer review (not submitted)

**Goal:** align an optional ENFS-Uni0 implementation more closely with the 2021 Neurocomputing article while preserving compatibility and the existing implementation.

Upstream: [pinned classification.py](https://github.com/kaikerochaalves/evolvingfuzzysystems/blob/9eae7e02da05cfde64d23ad450d77bd288911f22/src/evolvingfuzzysystems/classification.py).

1. Review the active weighted-mean fallback and the simplified base uninorm. Adopt explicitly tested valid AND/OR endpoint cases; discuss the intended complete 2-uninorm conventions before enabling general interior parameters.
2. Restore data-driven incremental class separability (LOFO or single-feature) instead of fixed random weights. Keep the weights observable for rule inspection.
3. Restore the supervised ADPA rule-birth test (Eq. 28); review winning-rule indices after pruning and ensure class counts are not incremented twice on birth.
4. Review batch initialization, bootstrap LassoLars, covariance initialization and width/ADPA choices against the historical MATLAB.
5. Keep `ENFS_Uni0` unchanged while adding an experimental `ENFS_Uni0_Revised` or opt-in mode, with API and numerical regression tests. Decide with the maintainer how to expose it and document its license and attribution.

The 3-seed, 3-scenario educational comparison is in `example_output/comparison.csv`. It favors the candidate on the binary examples but not the multiclass example. It does not justify replacing the existing default yet. The candidate also has substantial rule turnover in the sensor scenario. Review exact formulas, more datasets, initialization sensitivity, rule stability, and licensing before submitting a patch or pull request. No contact or repository changes have been made.
