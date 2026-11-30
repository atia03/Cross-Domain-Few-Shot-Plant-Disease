# When Do Source Priors Help? — Research evidence and figure reproduction

Evidence supporting the manuscript *When Do Source Priors Help? A Benefit–Harm Audit of Cross-Domain Few-Shot Plant Disease Recognition*.

**Authors:** Atia Farzana Chowdury (corresponding author), Aminul Islam, Zhe Chen. Correspondence: atiafarzana@nuaa.edu.cn.

## Scope and status

This **review package** includes original result tables, experiment protocols, audited split records, and Kaggle plotting scripts. The records are from audited **exploratory development**, NOT an untouched independent external test set. Split seeds 42–44 use overlapping development populations; 20 support episodes per split and four target-label budgets create 240 matched configurations. The independent second image-review was recorded as pending and visual screening was not exhaustive. Audit records should not be interpreted as adjudicated biological labels.

**Important reproducibility limitation:** Original EXP05–EXP08 experiment execution/training source files are NOT included in the currently available uploaded materials. Thus this package supports reproduction/verification of saved results and figures, **not** full rerunning of feature extraction and all experiments from raw images. Add original Kaggle notebooks, source anchor generation scripts, feature caches/configuration and environment locks ONLY after verifying their provenance and permissions. No scripts have been fabricated to fill these gaps.

## Contents

- `experiments/EXP05` through `EXP08`: complete available saved numeric results and original JSON protocol files (original filenames normalized; bytes unchanged).
- `audit/audited_splits`: class map, quarantine manifest, image-family group manifest, and 3 split CSVs.
- `audit/cross_split_visual_audit` and `audit/development_duplicate_audit`: pair review tables and audit summaries, **excluding photographic sheets** pending rights and second review.
- `scripts/kaggle`: previous Kaggle figure regeneration scripts. Some expect the original Kaggle dataset path, so attach the same data or adjust file resolution carefully and retain original hash checks. See the script before execution.
- `figures/approved`: the three user-approved Kaggle-generated PNG figures. These figures are archived outputs; the original Kaggle ZIP provenance files should be added when available.
- `SHA256SUMS.txt`: file integrity manifest.

## Reproduce core numeric checks

Requires Python 3.10+ and `pandas`, `numpy`, `matplotlib`.

```bash
python scripts/verify_results.py
```

The verification script confirms experiment row counts, 240 matched keys per model, exact EXP05 baseline reproduction for EXP06–08, and no duplicate experiment/model keys. It does not verify whether raw source photos were licensed or review status resolved.

## Figure scripts

Run the original Kaggle scripts using the archived input layouts. Do not substitute manually typed results for experiment records. The figure-generating scripts are separate from the underlying experiment execution code.

## Recommended citation in the paper

"The archived experimental protocols, audited split manifests, episode-level results, and figure-generation scripts are available at [PUBLIC REPOSITORY URL] (archival release/commit [HASH])."

**Do not add this claim or URL to the manuscript until the repository is public, files are verified, and a release is fixed.**

## Rights, privacy and scientific integrity

No proprietary pretrained weights, unlicensed PlantDoc photographs, watermarked stock photos, private credentials, or editable manuscripts have been included. Link to official datasets and cite their source publications; publish image identifiers/relative paths and audit notes only where permitted. Review the repository for filenames containing sensitive data before making it public. The research code and data license must be selected by authors only after confirming upstream rights.

## Still needed to claim full end-to-end reproducibility

1. The original EXP05–EXP08 notebooks/scripts (including feature extraction, classifier fitting, seeds, method implementations, baseline controls).
2. An explicit environment specification (Python, library versions, model revision/weights identifier and download instructions).
3. Executable instructions to obtain public datasets and recreate the exact 27-class map and split files.
4. Saved figure-generator outputs plus provenance ZIPs from Kaggle (or their identical hashes).
5. Independent second visual audit completion, plus permission audit for photographic material.
6. A tagged archival release with a version identifier/DOI, if available.
