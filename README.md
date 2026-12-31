# NHANES mortality multiverse

Explore 29,376 survey-weighted and unweighted Cox specifications across nine exposures and 34 exposure–endpoint pairs. Adjustment set was the largest main source of all-cause log-HR variation for eight exposures. Survey handling was largest for sodium.

[Summary](results/table_exposure_endpoint_summary.csv) · [Sensitivity analysis](results/sensitivity.csv) · [Figures](results/figures) · [Specification-level results](results/all_multiverse_specs_v1.parquet)

All specifications converged. 192 serum vitamin C heart mortality fits triggered numerical warnings and 7,316 specifications had fewer than ten events per parameter. Across-specification percentiles describe model variation, not confidence limits. The Parquet contains model summaries only.

## Rebuild from source

Obtain [NHANES files](https://wwwn.cdc.gov/nchs/nhanes/), USDA FPED and the [public linked mortality files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm). Use data/nhanes_xpt, data/nhanes_xpt_supp and data/usda_fped as expected by scripts/gate1_build_and_audit.py. Download and validate mortality data with scripts/gate1_download_ndi.py and run the Gate 1 build. The two tests cover engine comparison and synthetic stress. Run the Gate 4 pilot and review before the Gate 5 orchestrator and figures scripts. Frozen hashes describe the source environment. Newly generated files must receive their own checks and manifests. No individual-level merged cohort is distributed.

## Verify this release

Run `python verify.py` in the repository root. It checks result hashes, row counts and Python syntax. Use Linux and a clean Python 3.12 environment with `pip install -r requirements.txt` for the analysis entry points. Additional historical scripts may require source-specific inputs or dependencies. This release does not include participant records, fitted models, private drafts or an external registration. Audit labels refer to internal software checks. No blanket redistribution rights over upstream datasets are implied.
