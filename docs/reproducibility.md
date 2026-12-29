# Verify and report a GEVAT run

[Home](../README.md) · [Inputs](installation.md) · [Training](training.md) · [Association](association_testing.md)

## Example results

The [README command](../README.md#usage) tests four windows on chromosomes 1 and 2. The table shows the expected p-values with SKAT 2.2.5.

| Window | Chromosome | Intercept only | Adjusted for sex |
|---|---:|---:|---:|
| NPHP4 | 1 | 0.263505 | 0.265405 |
| RYR2 | 1 | 0.282321 | 0.234878 |
| ADD2 | 2 | 0.155717 | 0.103838 |
| FIGLA | 2 | 0.155717 | 0.103838 |

Of 2,200 SNPs, 2,199 have encoder weights. The four windows contain 12 distinct tested SNPs and 17 SNP–window memberships. ADD2 and FIGLA contain the same five weighted SNPs, so their results match. Neither model has a hit below 0.05/4 = 0.0125.

## Which files to inspect

Copy the directory printed after `MOKA results`. Each path below starts there. An adjusted run includes the intercept-only results for the same people.

| Relative path | What it establishes |
|---|---|
| `settings.json` | Source prefix, weight file and mode, trait type, region path, selected terms, categorical variables, software versions and run ID |
| `covariates/sample_summary.tsv` | Input N, missing outcomes, additional exclusions for missing covariates, final N, binary cases/controls, panel and weighted SNP counts |
| `association/chr*.tsv` | Window eligibility, per-model statistics, SKAT marker counts and newly counted variants |
| `association/merged_unadjusted.tsv` | Raw p-values from the intercept-only fit |
| `association/merged_adjusted.tsv` | Raw p-values from the adjusted fit, only when adjustment is enabled |
| `comparison/untestable_windows.tsv` | Nonempty windows with no eligible variant or a zero kernel |
| `comparison/significant_gene_counts.tsv` | Null formula, tested windows, unique SNPs, total marker memberships, threshold and significant count |
| `comparison/genomic_inflation.tsv` | Genomic inflation by fitted model |
| `comparison/association_retention.tsv` | Paired significant counts, retained, lost, gained and retention fraction |
| `qq_plots/*.pdf` and `manhattan_plots/*.pdf` | Expected versus observed p-values and genomic position plots for each model |
| `comparison/R_session.txt` | R and loaded package versions |

**Privacy.** Keep `private/`, individual rows in `covariates/`, the `.pcs/` cache, logs, source paths, inventories, checkpoints and sample-level data within the approved environment. Review aggregate outputs for disclosure risk before sharing them.

### Read the effective settings

A column name in `settings.json` under `selected` means it entered the adjusted model. `n_pcs` records the configured count even when `compute_pcs` is false. Verify the selected PC columns. An age file in an inventory does not by itself show that age was used. The isolated workflow rejects spectral decorrelation. Historical output labels alone cannot verify its use.

Set `RUN` to the printed path. Replace `YOUR_RUN_ID` with the actual directory name. For another dataset, use its full path instead.

```bash
RUN="results/adjusted/test_geno/E/YOUR_RUN_ID"
cat "$RUN/covariates/sample_summary.tsv"
cat "$RUN/comparison/significant_gene_counts.tsv"
```

<details>
<summary>Verify sample counts, chromosome coverage, p-values and plots</summary>

This read-only check uses the original annotation at its recorded path. It also checks paired window identities and recomputes the Bonferroni counts.

```bash
python - "$RUN" <<'PY'
import csv, json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
cfg = json.loads((root / "settings.json").read_text())

def rows(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def require(condition, message):
    if not condition:
        raise ValueError(message)

sample, = rows("covariates/sample_summary.tsv")
n = int(sample["n_final"])
excluded = int(sample["missing_phenotype"]) + int(sample["missing_covariates"])
require(n + excluded == int(sample["n_input"]), "Inconsistent sample counts")
require(excluded == int(sample["n_excluded"]), "Check sequential exclusions")
if cfg["is_binary"]:
    require(int(sample["cases"]) + int(sample["controls"]) == n, "Case/control mismatch")
terms = ",".join(cfg["selected"])
require(terms == sample["covariates"], "Covariate names disagree")
print(cfg["label"], "binary" if cfg["is_binary"] else "quantitative",
      "N", n, "excluded", excluded, "adjustment", terms or "none")
print("Categorical", cfg["categorical"], "PC computation", cfg["compute_pcs"])
with open(cfg["gene_regions_file"], encoding="utf-8-sig", newline="") as f:
    expected = {int(r["Chromosome"]) for r in csv.DictReader(f)}
observed = {int(p.stem[3:]) for p in (root/"association").glob("chr*.tsv")}
require(expected == observed, "Missing or unexpected chromosomes")
stats = {r["model"]: r for r in rows("comparison/significant_gene_counts.tsv")}
models = ["unadjusted"] + (["adjusted"] if cfg["use_covariates"] else [])
require(set(stats) == set(models), "Wrong model set")
windows, hits = {}, {}
for m in models:
    table = rows(f"association/merged_{m}.tsv")
    keys = [(r["Gene_name"], r["Gene_chromosome"], r["Region_start"], r["Region_end"])
            for r in table]
    windows[m] = set(keys)
    require(len(keys) == len(windows[m]) > 0, "Empty or repeated windows")
    p = [float(r["pvalue"]) for r in table]
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in p), "Invalid P")
    cutoff = 0.05 / len(table)
    hits[m] = {key for key, v in zip(keys, p) if v < cutoff}
    require(int(stats[m]["n"]) == n and int(stats[m]["genes"]) == len(keys), "N or window count")
    require(math.isclose(float(stats[m]["threshold"]), cutoff), "Threshold mismatch")
    require(int(stats[m]["significant"]) == len(hits[m]), "Hit count mismatch")
    for folder in ("qq_plots", "manhattan_plots"):
        with (root / folder / f"{m}.pdf").open("rb") as f:
            require(f.read(4) == b"%PDF", "Invalid report plot")
    print(m, "windows", len(keys), "cutoff", cutoff, "hits", len(hits[m]))
if "adjusted" in models:
    require(windows["unadjusted"] == windows["adjusted"], "Test families differ")
    both = len(hits["unadjusted"] & hits["adjusted"])
    retention, = rows("comparison/association_retention.tsv")
    require(int(retention["retained"]) == both, "Retention mismatch")
    print("Retained", both, "out of", len(hits["unadjusted"]))
print("Verified", len(observed), "chromosomes")
PY
```

</details>

## Interpreting the numbers

- **Sample size.** Subtract missing outcomes first, then additional incomplete covariates. The per-variable missing counts may overlap. Avoid summing them.
- **Test family.** The region file gives candidate windows. Empty windows are skipped. A nonempty window with zero kernel or no eligible markers has no usable p-value and is recorded separately. Count tested windows independently for each trait and method. Distinct SNP counts are smaller than total memberships when windows overlap.
- **Bonferroni.** The merged p-values are raw. For $m$ tested windows, count $P<0.05/m$. This is a per-analysis family. It gives no additional correction across methods or phenotypes. The supplied four-region example uses $m=4$. Do not transfer its threshold to the full panel.
- **Retention.** Let $U$ and $A$ be the significant windows before and after adjustment. Retention is $|U\cap A|/|U|$, undefined when $U$ is empty. Matching uses gene, chromosome, start and end. This measures sensitivity to adjustment within one cohort. It does not measure independent replication.
- **Genomic inflation.** MOKA divides the median of the upper-tail one-degree-of-freedom chi-square quantiles of gene p-values by the theoretical median. Inspect the QQ plot and null simulations as well. Correlated windows, true signals and model misspecification can affect this diagnostic. Four windows are insufficient to assess calibration.
- **Representation learning.** Case-only models use phenotype labels to select training participants. When assessing false-positive control, specify whether weights were learned in independent data, fixed across null replicates or refitted using each replicate's labels. These designs answer different questions.

## What the association test estimates

For each phenotype, GEVAT supplies a fixed SNP weight vector. MOKA constructs a complete-case design matrix $X$ of dimensions $n \times q$, where $n$ is the number of eligible participants and $q$ includes the encoded factor contrasts. A factor with $L$ levels contributes $L-1$ columns. The formula adds one intercept. The binary and quantitative null models are

$
\operatorname{logit}\Pr(Y_i=1\mid X_i)=\beta_0+\sum_{j=1}^{q}\beta_j X_{ij},
$

$
Y_i=\beta_0+\sum_{j=1}^{q}\beta_j X_{ij}+\epsilon_i.
$

An intercept-only model sets $q=0$. The adjusted workflow fits both `y ~ 1` and `y ~ X` on identical participants, using SKAT outcome type `D` or `C`. Each chromosome reuses the fitted null for all eligible windows. The R worker sets the seed to 42 for each null fit. The null assumes independent observations conditional on the design, with a common residual variance for quantitative traits. Check convergence, case balance, sparse categories, relatedness and exclusions. Including PCs alone does not establish that relatedness is controlled.

The test checks the observed SSD variant identifiers and orders the fixed scores accordingly. SKAT's weighted linear kernel corresponds to

$
K_g=G_g\,\mathrm{diag}(w_j^2)\,G_g^\mathsf{T},
$

where $G_g$ contains the genotype columns for window $g$ after genotype handling. Supply the original scores directly. Do not square the file values a second time. Signed inputs can cancel within ED before kernel weighting. Covariates change the fitted null and residuals. They leave the learned scores fixed. Explicit interaction terms are absent from this kernel.

## Validation and reference results

### Trace a command to the implementation

| Step | Source | What to verify |
|---|---|---|
| Choose the execution path | [Launcher](../single_folder_reconstruction_and_moka.py) and [argument handling](../utils/association.py) | `requested` and `validate` select and check the isolated path before any training. `saved_weights` resolves the input files. |
| Learn and align SNP scores | [VAE](../runner/gevat_main.py), [AE](../runner/gevat_XAI_main.py), [loaders and exports](../runner/utils.py), [ED merge](../utils/merge_enc_and_dec_weights.py) | Check the phenotype filter, split, objective, feature order and number of variants exported. |
| Hand off the analysis | [GEVAT association interface](../utils/association.py) | `run_association` creates a temporary configuration for each source and runs Snakemake target `moka_test`. The [legacy YAML editor](../utils/update_config_file.py) changes the staged file in place. |
| Build the job graph | MOKA `workflow/Snakefile`, `workflow/association.py`, `workflow/rules/association.smk` | Check settings, run identifiers, chromosome dependencies and rule environments. |
| Prepare and test | MOKA `scripts/prepare_association.py`, `scripts/association.R` | Check sample exclusions, variant ordering, design matrix, null models, kernel and reports. |
| Compare with direct SKAT | MOKA `tests/integration.py` and `tests/direct_skat.R` | Compare both outcome types against an independent BED reader. |

### Run the tests

Run the tests from the GEVAT folder. Use the [installation paths](installation.md) or set `MOKA_DIR` to your MOKA checkout. The MOKA integration test uses temporary example files and needs the local R, PLINK and Snakemake dependencies. It checks the original unadjusted worker on ordered weights, the new worker on reversed input, and an independent direct SKAT calculation from decoded BED genotypes for binary and quantitative phenotypes.

```bash
python -m unittest discover -s tests
(
  cd "${MOKA_DIR:-$HOME/moka}" || exit 1
  python -m unittest discover -s tests
  python tests/integration.py
)
```

### Four-method example with previously saved pruned weights

This separate reference analysis used the original 2,200-SNP trio for association, the 2,153-SNP LD-pruned panel for ten individual PCs, FAM sex and the 18,955 candidate windows. All 2,400 participants were eligible. Spectral decorrelation was off. The neural weight tables came from previous fits. Use these values to understand the report format. The README example uses a different weight table, region file and adjustment set.

| Method | Weighted SNPs | Distinct tested SNPs | Tested windows | Intercept-only hits | Adjusted hits | λ before | λ after |
|---|---:|---:|---:|---:|---:|---:|---:|
| E | 2,152 | 2,005 | 9,378 | 67 | 0 | 2.071 | 1.298 |
| D | 2,152 | 2,005 | 9,378 | 58 | 0 | 2.071 | 1.383 |
| ED | 2,152 | 2,005 | 9,378 | 66 | 0 | 2.051 | 1.383 |
| XAI | 2,153 | 2,006 | 9,376 | 56 | 0 | 2.135 | 1.357 |

Ten XAI windows on chromosome 19 had a zero kernel. Adjustment reduced inflation, which remained above one. These example results alone cannot establish calibration.

## Record each study run

Save an aggregate row for each cohort, method and model. A minimal table can use the following header. A blank or unavailable cohort result must remain distinguishable from a completed run with zero hits.

```text
cohort	method	trait	model	training_population	n_input	n_final	cases	controls	selected_terms	pc_panel	pc_count	spectral	weight_source	n_weighted_snps	n_tested_snps	windows	untestable	bonferroni_threshold	hits	lambda_gc	run_id
```

Also retain the command, both repository revisions and local changes, genome build, quality-control and pruning settings, region version, run logs, random seeds, selected hyperparameters, CPU/GPU type, peak memory, elapsed time and versions of every tool used. Distinguish training time from association-only time.

<details>
<summary>Save software versions and checksums</summary>

The following creates a fresh private record of the code revisions, relevant packages in the active Python environment and file checksums. Use it in the GEVAT root, with `RUN` pointing to one result. Hashing a large BED reads the entire file. Repeat the version check in any separate training environment. Keep the R session report, rule environment, models, training logs and preprocessing scripts with the study record.

```bash
set -eo pipefail
umask 077
mkdir -p results
MOKA_DIR="${MOKA_DIR:-$HOME/moka}"
RECORD="$(mktemp -d "$PWD/results/record.XXXXXXXX")"
printf 'Run record: %s\n' "$RECORD"
git rev-parse HEAD > "$RECORD/gevat.commit"
git status --short > "$RECORD/gevat.status"
git -C "$MOKA_DIR" rev-parse HEAD > "$RECORD/moka.commit"
git -C "$MOKA_DIR" status --short > "$RECORD/moka.status"
python - > "$RECORD/python-packages.txt" <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys
print(sys.version)
for name in ("numpy", "pandas", "pyyaml", "snakemake", "tensorflow", "keras",
             "hyperopt", "matplotlib", "scikit-learn", "shap", "xgboost", "seaborn"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "absent from this environment")
PY
python - "$RUN" > "$RECORD/input-sha256.tsv" <<'PY'
from pathlib import Path
import hashlib, json, sys
cfg = json.loads((Path(sys.argv[1]) / "settings.json").read_text())
files = list(cfg["inputs"])
if cfg["compute_pcs"]:
    files += [cfg["pc_prefix"] + "." + ext for ext in ("bed", "bim", "fam")]
print("sha256\tpath")
for p in dict.fromkeys(files):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    print(h.hexdigest(), p, sep="\t")
PY
```

</details>

## Troubleshooting

| Observation | Check and action |
|---|---|
| Missing `association.smk` or unrecognised options | Verify the absolute GEVAT and MOKA paths and revisions. Use the installation checks. |
| Missing `helper/gene_regions.csv` | Pass an explicit verified annotation. The [historical extraction block](installation.md#gene-regions) reads a pinned version. |
| Missing ED or SHAP file in a fresh checkout | Use the README's explicit encoder table or decoder table. Automatic four-method discovery expects all four files from a prior fit. |
| Different weight counts or a failed ID join | Compare the original BIM, chromosome, position, RAW suffix, first BIM record and duplicate IDs. Check the saved ED inputs for identical row order. |
| No SHAP signal or a skipped batch | Check for at least 100 training rows, version-specific return shape, a nonempty batch file and nonzero scores. Do not replace failed scores with ones. |
| PC panel mismatch | Check the prefix without an extension, the pruned trio, both ID columns and the requested PC count. |
| Constant sex or rank-deficient design | Check the complete-case subset and redundant factor or PC columns. Document any justified model change. |
| No significant hits | Inspect the tested-window count, family threshold, raw p-values and untestable windows. Check model calibration. Zero hits and empty reports are different outcomes. |
| Historical spectral status is uncertain | Check the actual MOKA configuration and logs for each run. Report unknown if unavailable. |
| Conda activation fails on an unbound backup variable | Activate the environment before enabling Bash `set -u`. |

## Methods template

Fill in the bracketed fields using the reports for each cohort. Remove inapplicable terms.

> For [cohort], we tested [number] gene windows in [N] participants using fixed [method] variant weights derived from [training population and panel]. We fitted [logistic or linear] SKAT null models with [exact covariates and PC count] and compared them with intercept-only models fitted to the same complete cases. We matched individuals by family and individual identifiers, aligned variant weights to genotype order and used the weighted linear kernel. Spectral decorrelation was disabled. We assessed significance at 0.05 divided by the number of tested windows and reported the proportion of initially significant windows retained after adjustment.

