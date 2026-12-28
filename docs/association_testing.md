# Gene association with saved weights

[Home](../README.md) · [Installation](installation.md) · [Training](training.md) · [Check results](reproducibility.md)

Run each example from the GEVAT folder. The examples assume MOKA is in `~/moka`. If yours is elsewhere, add `--moka-dir /path/to/moka` to each command. Replace paths beginning with `/data/` with your own files.

## One weight table

This example tests the four supplied regions with GEVAT-E and no covariates.

```bash
python single_folder_reconstruction_and_moka.py test_geno \
  --association-only --weights-type E \
  --weights-file output_weights/hopt/test_geno_encoder_snp_and_weights.tsv \
  --gene-regions-file docs/example/gene_regions.csv
```

For GEVAT-D, use `--weights-type D` and `output_weights/hopt/test_geno_decoder_snp_and_weights.tsv`. Both example files use commas despite their `.tsv` suffix.

- `--association-only` skips pruning, training and weight extraction.
- `--weights-file` selects the table. `--weights-type` labels the results.
- `--gene-regions-file` sets the windows to test. Use your [full annotation](installation.md#gene-regions) for a study.

MOKA prints the result folder after `MOKA results`. Open `association/merged_unadjusted.tsv` for the gene-level p-values. By default, reports go under `results/`. Use `--output-dir` to choose another folder.

## All four GEVAT methods

If you have all four tables from the same fit, omit `--weights-file` and `--weights-type`.

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort \
  --association-only \
  --gene-regions-file /data/annotation/gene_regions.csv
```

The example expects this layout. The bundled data include only the E and D tables used above.

```text
/data/cohort/
  cohort.bed
  cohort.bim
  cohort.fam
  output_weights/hopt/
    cohort_prune_encoder_snp_and_weights.tsv
    cohort_prune_decoder_snp_and_weights.tsv
    cohort_prune_encoder_decoder_snp_and_weights.tsv
    cohort_prune_shap_weights.tsv
```

| Method | Source | To run only this method |
|---|---|---|
| GEVAT-E | Encoder | `--weights-type E` |
| GEVAT-D | Decoder | `--weights-type D` |
| GEVAT-ED | Sum of encoder and decoder scores | `--weights-type ED` |
| GEVAT-XAI | Autoencoder SHAP scores | `--weights-type XAI` |

The launcher checks that every requested table exists before testing. It searches `output_weights/hopt/` for binary traits or `output_weights/hopt_cc_com_or_quant/` for quantitative traits, then `moka_pipeline/weights/`. For other locations, pass the exact file as in [one weight table](#one-weight-table).

## Adjust for covariates

### Ten principal components and sex

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort \
  --association-only --weights-type E \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --compute-pcs --pc-prefix /data/cohort/cohort_prune --n-pcs 10 --include-sex
```

The first path selects the genotypes to test. `--pc-prefix` selects the LD-pruned panel for individual principal components (PCs). Both panels must have the same FID/IID pairs. MOKA reads sex from the FAM file. For PCs alone omit `--include-sex`. For sex alone see the [README example](../README.md#usage).

**Compare the two files in the same adjusted run.** MOKA fits both models on participants with complete data and keeps the SNP weights fixed. A separate unadjusted run may include additional people.

| File in `association/` | Model |
|---|---|
| `merged_adjusted.tsv` | Selected covariates and intercept |
| `merged_unadjusted.tsv` | Intercept only |

<details>
<summary>Try PC adjustment with the bundled genotypes</summary>

Run the PLINK commands once in a fresh directory for the pruned files. Keep the same shell for the GEVAT command.

```bash
PANEL_DIR="$(mktemp -d)"
plink --bfile test_geno/test_geno --indep-pairwise 50 5 0.2 --allow-no-sex --out "$PANEL_DIR/ld"
plink --bfile test_geno/test_geno --extract "$PANEL_DIR/ld.prune.in" \
  --make-bed --out "$PANEL_DIR/test_geno_prune"
```

```bash
python single_folder_reconstruction_and_moka.py test_geno \
  --association-only --weights-type E \
  --weights-file output_weights/hopt/test_geno_encoder_snp_and_weights.tsv \
  --gene-regions-file docs/example/gene_regions.csv \
  --compute-pcs --pc-prefix "$PANEL_DIR/test_geno_prune" --n-pcs 10 --include-sex
```

MOKA runs PLINK 1.9 with `--autosome --pca K header tabs` before complete-case selection. It reuses scores in `.pcs/` when the panel, options and PLINK version match. Keep that cache private. Avoid simultaneous writes to the same output folder.

</details>

### Age, batch and recruitment site

Use a tab-separated file with one row per participant. Match FID and IID exactly, including leading zeros.

```text
FID	IID	age	batch	site
0001	001	52	B1	North
0001	002	67	B2	South
0002	001	NA	B1	North
```

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort \
  --association-only --weights-type E \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --compute-pcs --pc-prefix /data/cohort/cohort_prune --n-pcs 10 --include-sex \
  --covariates-file /data/cohort/baseline.tsv --covariates age batch site \
  --categorical-covariates batch site
```

If the TSV already contains PCs and sex, select those columns directly.

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort \
  --association-only --weights-type E \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --covariates-file /data/cohort/complete-baseline.tsv \
  --covariates PC1 PC2 PC3 PC4 PC5 PC6 PC7 PC8 PC9 PC10 sex age \
  --categorical-covariates sex
```

Check `covariates/sample_summary.tsv` for exclusions, final sample size and case counts.

<details>
<summary>How MOKA handles missing data and categorical variables</summary>

1. MOKA matches participants in FAM order. Duplicate IDs fail. Missing TSV rows count as missing external covariates.
2. MOKA excludes missing outcomes first, then participants missing any selected covariate. Missing values include blank cells, dots, NA, NaN, Inf and −9. Age must be positive.
3. Sex uses PLINK codes 1 and 2 as categories. Code 0 is unknown. Supply sex from only one source. Omit it for a single-sex cohort.
4. A factor with L levels contributes L−1 columns. MOKA adds one intercept and rejects constant or collinear terms and models without residual degrees of freedom.
5. SKAT handles missing genotypes separately.

</details>

## Quantitative traits

Use `--quantitative` when FAM column 6 contains a continuous outcome. Zero is valid and −9 is missing. For binary traits, the default, 1 means control, 2 means case, and 0 or −9 means missing.

```bash
python single_folder_reconstruction_and_moka.py /data/trait/trait_prune \
  --association-only --quantitative --weights-type E \
  --weights-file /data/trait/weights/trait_encoder.tsv \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --compute-pcs --n-pcs 10 --include-sex \
  --covariates-file /data/trait/baseline.tsv --covariates age batch \
  --categorical-covariates batch
```

## SKAT and PCA-GEVAT

These examples use the same pruned genotypes and adjustment terms. Compare the actual SNP and window counts across methods because a weight table can cover only part of the panel.

### SKAT

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort_prune \
  --association-only --weight-mode skat \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --compute-pcs --n-pcs 10 --include-sex
```

`--weight-mode skat` uses SKAT’s Beta(1,25) weights. Change it to `--weight-mode uniform` for equal weights. Both modes work without a weight file.

### PCA-GEVAT

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort_prune \
  --association-only --weights-type PCA \
  --weights-file /data/pca/weights/input_pca20_snp_and_weights.csv \
  --gene-regions-file /data/annotation/gene_regions.csv \
  --compute-pcs --n-pcs 10 --include-sex
```

The **20 loadings per SNP** give one weight $w_j = \sum_{k=1}^{20} l_{jk}^2$. The **10 scores per person** adjust the null model. Changing `--n-pcs` affects adjustment only.

<details>
<summary>Create the PCA weight file if needed</summary>

The exporter requires the separate RLGEN repository and PLINK 2. Use the same pruned panel as the neural models. Preserve missing genotypes for mean imputation.

```bash
REPO_DIR="${REPO_DIR:-$HOME/RL_GENO}"
PANEL=/data/cohort/cohort_prune
PCA_OUT=/data/pca
mkdir -p "$PCA_OUT"
plink --bfile "$PANEL" --recode A --allow-no-sex --out "$PCA_OUT/input"
python "$REPO_DIR/analysis/export_pca_gevat_weights.py" \
  --raw "$PCA_OUT/input.raw" --bim "$PANEL.bim" \
  --out-dir "$PCA_OUT/weights" --pcs 20 --missing-policy mean --seed 42
```

Seed 42 applies only to the example PCA export. If an existing table uses IDs beginning with `RLGEN_BIM_ROW_`, keep its companion `moka_run/genotype_data/variant_id_mapping.csv` beside the `weights/` directory.

</details>

## Command reference

```bash
python single_folder_reconstruction_and_moka.py --help
```

| Argument | Default | Meaning |
|---|---|---|
| `folder_name` | Required | Same-name cohort directory, or PLINK prefix for isolated execution |
| `--association-only` | Off | Use saved genotypes and scores, bypass all model work |
| `--reconstruction` | Off | Run VAE and AE training or extraction. Incompatible with association-only, a supplied weight file and SKAT baselines |
| `--quantitative` | Off | Fit a continuous-outcome null and select the quantitative weights directory |
| `--weights-file` | Automatic discovery | Existing four-column CSV or TSV |
| `--weights-type` | All four or supplied filename stem | With discovery select E, D, ED or XAI. With a supplied file set the report label |
| `--weight-mode` | `file` | `uniform` or `skat` omit both file and label arguments |
| `--covariates-file` | None | TSV keyed by FID and IID |
| `--covariates` | All external columns except IDs | Space-separated column names. Explicit automatic sources are added once |
| `--categorical-covariates` | None | Selected factors, space-separated. Sex is automatically categorical |
| `--compute-pcs` | Off | Compute or reuse scores on an existing LD-pruned panel |
| `--n-pcs` | 10 | Positive number of individual PC scores |
| `--pc-prefix` | Input plus `_prune` | Input ending in `_prune` or `_pruned` is reused directly |
| `--include-sex` | Off | Include FAM column 5 as a factor |
| `--moka-dir` | `~/moka` | Path to the updated MOKA checkout |
| `--gene-regions-file` | MOKA configuration | Explicit CSV recommended. See [region retrieval](installation.md#gene-regions) |
| `--plink-path` | PATH, then MOKA configuration for isolated execution | Full path to PLINK 1.9 |
| `--cores` | 4 | Maximum concurrent chromosome workers |
| `--use-conda` | Off | Use Snakemake rule environments |
| `--output-dir` | `results` for isolated runs | Parent directory for separate method and input-specific reports |
| `--spectral` | Off | Historical option only. The isolated workflow rejects this flag |

## Legacy execution

<details>
<summary>Folder-only commands and spectral decorrelation</summary>

A bare command such as `python single_folder_reconstruction_and_moka.py /data/cohort` invokes historical preprocessing, creates a pruned panel, prepares RAW data, merges existing E and D scores, copies the SHAP export and stages MOKA under `cohort/moka_pipeline/`. The historical `--reconstruction` flag adds the training runners. The bare route can replace files and log per-method failures while continuing. Check every expected merged table. Use the explicit association-only route when preserving previous work.

The legacy launcher expects a local `~/moka` with its configured region file in place. Its genotype preparation checks `--plink-path`, then `PATH`, and can download PLINK if both fail. The same PLINK lookup applies to a fresh reconstruction. Supply a verified executable path on offline clusters. Association-only execution requires an existing installation.

Spectral decorrelation transforms the phenotype and genotype matrix. The transformed intercept, covariates and outcome distribution require separate validation. The isolated workflow sets spectral mode off and rejects `--spectral`. For older runs the launcher writes `is_spectral_decorrelated` while the MOKA Snakefile reads `spectral_decorrelated`. A filename ending in `_sd` does not establish that the transformation ran. Inspect the effective configuration and worker logs before describing a historical cohort.

</details>

Continue with [model definitions, result files, verification and troubleshooting](reproducibility.md).
