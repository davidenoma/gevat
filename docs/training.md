# From PLINK genotypes to GEVAT weights

[Home](../README.md) · [Installation and inputs](installation.md) · [Association commands](association_testing.md) · [Reporting](reproducibility.md)

## Train and test in one command

Use this command for a **new fit** with the [model and association tools](installation.md) installed. For existing weights, skip training and use [association only](association_testing.md).

```bash
python single_folder_reconstruction_and_moka.py test_geno \
  --reconstruction --moka-dir ~/moka \
  --gene-regions-file docs/example/gene_regions.csv \
  --compute-pcs --n-pcs 10 --include-sex \
  --output-dir results/new-fit
```

This trains a variational autoencoder (VAE) and an autoencoder (AE). It learns weights on LD-pruned SNPs, then tests the four example regions using the original genotypes and matched weights. It adjusts for ten PCs and sex.

- **Models and weights** go under `results/new-fit/training-*/test_geno/`.
- **Reports** go under `results/new-fit/adjusted/test_geno/`.
- **For your own study**, replace `test_geno`, the gene CSV and the MOKA path. Add `--quantitative` for a continuous trait.

Add `--use-conda` for separate MOKA dependencies. On a machine without a display, set `MPLBACKEND=Agg` before starting.

## 1. Choose the training population

Follow steps 1–5 **instead of the single command** if you have a pruned panel, need to switch environments or want to run each model separately.

| Intended use | VAE argument | AE argument | Association |
|---|---|---|---|
| Case-control GEVAT | `cc` | `cc` | Binary, the launcher default |
| Continuous trait | `quantitative` | `quantitative` | `--quantitative` |
| Pooled binary VAE sensitivity analysis | `cc_com` | No equivalent in this AE runner | Binary, explicitly select the pooled VAE weight file |

For `cc`, only cases coded 2 enter training. Both cases and controls enter association testing if eligible. Check the phenotype codes first. If there are no 2s, the case loader keeps every row.

The `quantitative` setting keeps all rows. The pooled `cc_com` option works only in the VAE runner.

## 2. Prepare a panel in a new directory

Start in the GEVAT folder and keep the same shell through step 5. For a new study, set `SOURCE` to your PLINK prefix and `NAME` to a unique cohort name. The commands create a new work folder to avoid reusing old models.

```bash
set -euo pipefail
umask 077
export GEVAT_DIR="$PWD"
export MPLBACKEND=Agg
SOURCE="$GEVAT_DIR/test_geno/test_geno"
NAME=test_geno
mkdir -p "$GEVAT_DIR/results"
WORK="$(mktemp -d "$GEVAT_DIR/results/weights.XXXXXXXX")"
PANEL="$WORK/${NAME}_prune"
printf 'Working directory: %s\n' "$WORK"

# Prune in windows of 50 SNPs, advancing five at a time, with r² cutoff 0.2.
plink --bfile "$SOURCE" --indep-pairwise 50 5 0.2 --allow-no-sex --out "$WORK/ld"
plink --bfile "$SOURCE" --extract "$WORK/ld.prune.in" --make-bed --out "$PANEL"
wc -l "$SOURCE.bim" "$PANEL.bim" "$PANEL.fam"
```

For an **existing pruned panel**, run only the variable and directory setup above, then set `PANEL=/absolute/path/to/cohort_prune` in place of both PLINK commands. Do not run a second pruning pass. The name `PANEL` denotes an extension-free prefix throughout.

```bash
STEM="$(basename "$PANEL")"
# Keep PLINK's untouched export available for checking missingness and for PCA.
plink --bfile "$PANEL" --recode A --out "$WORK/export"
RAW="$WORK/$STEM.raw"
# Replicate the launcher's historical text replacement in a new file.
sed 's/NA/0/g' "$WORK/export.raw" > "$RAW"
```

The example retains 2,153 of 2,200 SNPs and all 2,400 people with PLINK 1.90b7.2. The model uses unscaled dosages of 0, 1 or 2. The historical RAW conversion replaces every `NA` with 0, a valid genotype count. It can also change IDs containing `NA`. SKAT uses the original BED, where missing calls remain missing.

<details>
<summary>Check the RAW header, sample IDs and SNP order before training</summary>

```bash
python - "$WORK/export.raw" "$RAW" "$PANEL.bim" <<'PY'
from pathlib import Path
import sys
source, prepared, bim = map(Path, sys.argv[1:])
snps = [r.split()[1] for r in bim.read_text().splitlines()]
with source.open() as a, prepared.open() as b:
    original, header = a.readline().split(), b.readline().split()
    if header != original or header[:6] != "FID IID PAT MAT SEX PHENOTYPE".split():
        raise ValueError("Metadata or header changed during RAW preparation")
    if [col[:-2] for col in header[6:]] != snps:
        raise ValueError("Check BIM order and single-base RAW allele suffixes")
    missing = n = 0
    for line in a:
        old, new = line.split(), b.readline().split()
        if len(new) != len(header) or old[:6] != new[:6] or set(new[6:]) - {"0","1","2"}:
            raise ValueError("Invalid dosage or changed participant metadata")
        missing += old[6:].count("NA")
        n += 1
print("Samples", n, "variants", len(snps), "NA calls replaced", missing)
PY
```

</details>

## 3. Run the VAE and AE

**Reusing a model?** Follow [checkpoint staging](#files-and-checkpoint-reuse) before executing this section. Without matching model files these commands start new fits.

Activate the model environment. If Conda reports an unbound variable, run `set +u` before activation and `set -u` afterward. The scripts write to the current folder. Each expects the RAW file, BIM file and population in that order. Use `TRAIT=quantitative` for continuous traits.

```bash
cd "$WORK"
TRAIT=cc
```

**GEVAT-E and GEVAT-D** use the VAE.

```bash
python "$GEVAT_DIR/runner/gevat_main.py" "$RAW" "$PANEL.bim" "$TRAIT" 2>&1 | tee vae.log
```

**GEVAT-XAI** uses the AE and SHAP. Run both models for the four-method workflow.

```bash
python "$GEVAT_DIR/runner/gevat_XAI_main.py" "$RAW" "$PANEL.bim" "$TRAIT" 2>&1 | tee ae.log
```

For the pooled binary VAE use a separate study directory and run only the VAE command with `cc_com`. This changes the representation training population. The later binary null still uses FAM codes 1 and 2.

<details>
<summary>Model settings, loss functions and validation splits</summary>

| Setting | VAE, E and D | AE, XAI |
|---|---|---|
| Input | Pruned additive dosages | Same feature order |
| Held-out split | 20% of eligible rows, split seed 42 | Same rule |
| Validation | 25% of the remaining rows | Same rule |
| Hyperopt | 10 TPE trials when no checkpoint is found | 10 TPE trials when no checkpoint is found |
| Trial score | Last validation loss | Last training loss |
| Hidden layers per side | 1–16 | 1–16 |
| Hidden widths | 128, 256 or 512 | Same choices |
| Hidden activation | ReLU or sigmoid | Same choices |
| Learning rate | 10⁻⁶, 10⁻⁵, 10⁻⁴ or 10⁻³ | Same choices |
| Batch size | 16, 32, 64 or 128 | Same choices |
| Epoch candidates | 50, 100, 150 | 50, 100, 150, 200 |
| Latent candidates | 4, 8, 16, 32, 64, 128, 512, 1024 and integer parts of 1%, 5%, 10%, 50% of M variants | 4, 8, 16, 32, 64, 128 |
| Early stopping | Patience 5, best weights restored in trials and final fit | Same for trials, final fit uses selected epoch count |
| Decoder and objective | Linear output, mean squared error plus mean KL divergence | Linear output, mean squared error |

The scripts initialize Python, NumPy and TensorFlow seeds to 11. Hyperopt receives no explicit random-state argument. The VAE samples latent noise during prediction. Save the selected hyperparameters from the logs, actual model files and version information. Candidate ranges alone do not identify a trained model. For fewer than 100 variants, the VAE's fractional candidates can include a zero-dimensional code.

For the example, case-only learning uses 1,200 cases, with 960 in the initial training partition and 240 held out. Keras reserves 240 of the 960 rows for validation. The VAE's later five-fold summary predicts with the same fitted model in every fold. Use the original test partition to assess held-out reconstruction. The fold MSE writer reuses the first MSE filename. Preserve `vae.log` to retain the original split and whole-matrix values. The R² helper uses `np.mean(original)` without an explicit axis, so confirm centering before comparing R² values across software versions.

</details>

## 4. Verify and combine the weights

For M variants, E sums each row of the first M-by-H encoder kernel. D sums each column of the final H-by-M decoder kernel. The sums retain signs. ED adds E and D **before** SKAT kernel weighting. The legacy merge utility adds positions in the input tables, so verify unique, identical keys in identical order before merging.

The VAE reader infers a header when reading a tab-delimited BIM. With a standard headerless BIM this removes the first record from E and D. ED inherits those IDs. In the two supplied full-panel tables the omitted ID is `rs2993510`. The XAI reader explicitly retains the first BIM line. Treat coverage as a per-method quantity. Do not fill omitted weights with zero. Resolve unexpected differences before using a comparison as a matched-panel analysis.

The AE samples one batch of 100 training rows without replacement. Its SHAP calculation uses the same rows for background and evaluation. The reduction is `mean(abs(shap_values[0]), axis=-1)`. With an array shaped people × SNPs × latent outputs, indexing zero selects the first person. A list of per-output matrices has different semantics and can trigger a skipped batch. Inspect the SHAP version, log and per-batch CSV before interpreting the result. This expression alone does not establish an average over 100 people.

```bash
SUBDIR=hopt
if [[ "$TRAIT" != cc ]]; then SUBDIR=hopt_cc_com_or_quant; fi
WEIGHTS="$WORK/output_weights/$SUBDIR"
E="$WEIGHTS/${STEM}_encoder_snp_and_weights.tsv"
D="$WEIGHTS/${STEM}_decoder_snp_and_weights.tsv"
ED="$WEIGHTS/${STEM}_encoder_decoder_snp_and_weights.tsv"
SHAP_DIR="$WORK/model_outputs/hopt_AE/shap_values_$STEM.raw"
XAI="$SHAP_DIR/${STEM}_merged_snp_and_weights.csv"

python - "$PANEL.bim" "$E" "$D" "$XAI" <<'PY'
import csv, math, sys
with open(sys.argv[1]) as f:
    records = [row.split() for row in f]
keys = [(r[1], r[0], r[3]) for r in records]
panel = set(keys)
if len({k[0] for k in keys}) != len(keys):
    raise ValueError("Duplicate BIM IDs")
def check(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ids = [(r["SNP_ID"], r["Chromosome"], r["Position"]) for r in rows]
    values = [float(r["Weight"]) for r in rows]
    if len(set(ids)) != len(ids) or set(ids) - panel:
        raise ValueError(f"Duplicate or unmatched variants in {path}")
    if not all(map(math.isfinite, values)) or not any(values):
        raise ValueError(f"Invalid or all-zero scores in {path}")
    missing = panel - set(ids)
    print(path, "rows", len(ids), "omitted", len(missing))
    if missing and (path == sys.argv[4] or missing != {keys[0]}):
        raise ValueError("Unexpected omissions. Check BIM and RAW identifiers")
    return ids
e, d, xai = map(check, sys.argv[2:])
if e != d:
    raise ValueError("Refusing ED merge because E and D keys or row orders differ")
print("Variants shared by all three source tables", len(set(e) & set(xai)))
PY

test -s "$SHAP_DIR/shap_values_sample_0.csv"
test ! -e "$ED"
python "$GEVAT_DIR/utils/merge_enc_and_dec_weights.py" "$E" "$D" "$ED"
# Stage a conventional XAI filename for automatic four-method discovery.
test ! -e "$WEIGHTS/${STEM}_shap_weights.tsv"
cp "$XAI" "$WEIGHTS/${STEM}_shap_weights.tsv"
```

The files are comma-delimited despite the `.tsv` suffix. Existing E and D tables can also be passed directly to association testing without running this merge. The local reference check in [reporting](reproducibility.md) used previously saved weights. Do not expect stochastic retraining to reproduce their exact p-values.

## 5. Move from training to testing

Return to the GEVAT folder and activate the association environment. This example uses the original genotypes for testing and the pruned panel for PCs. Replace the demo CSV with your [study annotation](installation.md#gene-regions). Add `--quantitative` for continuous traits.

```bash
cd "$GEVAT_DIR"
```

```bash
python single_folder_reconstruction_and_moka.py "$SOURCE" \
  --association-only --weights-type E --weights-file "$E" \
  --gene-regions-file docs/example/gene_regions.csv --moka-dir ~/moka \
  --compute-pcs --pc-prefix "$PANEL" --n-pcs 10 --include-sex \
  --output-dir "$WORK/association-results"
```

<details>
<summary>Run all four methods with the full study annotation</summary>

Use this loop in place of the single-method example. Set `MOKA_DIR` and `REGIONS` as described in [installation](installation.md#gene-regions). To use the pruned panel for both testing and PCs, replace `"$SOURCE"` with `"$PANEL"`.

```bash
cd "$GEVAT_DIR"
OUT="$WORK/association-results"
RUN_ARGS=(--association-only)
if [[ "$TRAIT" == quantitative ]]; then RUN_ARGS+=(--quantitative); fi
for method in E D ED XAI; do
  case "$method" in
    E)   file="$E" ;;
    D)   file="$D" ;;
    ED)  file="$ED" ;;
    XAI) file="$XAI" ;;
  esac
  python single_folder_reconstruction_and_moka.py "$SOURCE" \
    "${RUN_ARGS[@]}" --moka-dir "$MOKA_DIR" \
    --gene-regions-file "$REGIONS" --weights-file "$file" --weights-type "$method" \
    --compute-pcs --pc-prefix "$PANEL" --n-pcs 10 --include-sex \
    --output-dir "$OUT" --cores 4
done
```

</details>

The [association guide](association_testing.md) covers external covariates and SKAT controls. Check the reports for all four methods using the [verification commands](reproducibility.md#read-the-effective-settings).

## Files and checkpoint reuse

| Location relative to the training directory | Contents |
|---|---|
| `model/<stem>.keras` | Case-only VAE |
| `model_cc_com_qt/<stem>.keras` | Pooled or quantitative VAE |
| `model_AE/<stem>.keras` | AE for XAI, shared naming across populations |
| `model_outputs/<subdir>/` and `model_outputs/cv/<subdir>/` | Loss plot and reconstruction summaries |
| `output_weights/hopt/` | Default case-only VAE tables |
| `output_weights/hopt_cc_com_or_quant/` | Pooled and quantitative VAE tables |
| `model_outputs/hopt_AE/shap_values_<stem>.raw/` | Batch CSV, SHAP plot and merged XAI table |

Weight extraction is keyed by filename. The runner cannot infer the correct cohort, variant order, split, loss or training seed from that filename. Keep different populations in separate directories. If using a saved checkpoint, work in a new directory with copies of the verified models in the corresponding paths. Check all intended files first. Absent checkpoints can start training. Loading an existing AE still recomputes SHAP. Use `--association-only` to avoid both operations.

For **case-only re-extraction**, complete [panel preparation](#2-prepare-a-panel-in-a-new-directory) first. Set `ARCHIVE` to a trusted previous training directory containing the original pruned BIM, prepared RAW and both model directories. The checks below require byte-identical inputs. A difference warrants checking the participant order, phenotype coding, variant order and allele orientation before reusing the models. The archive needs its own record of the training population and seed.

```bash
set -euo pipefail
ARCHIVE=/data/study/previous-fit
cmp "$ARCHIVE/$STEM.bim" "$PANEL.bim"
cmp "$ARCHIVE/$STEM.raw" "$RAW"
test -s "$ARCHIVE/model/$STEM.keras"
test -s "$ARCHIVE/model_AE/$STEM.keras"
mkdir "$WORK/model" "$WORK/model_AE"
for folder in model model_AE; do
  cp "$ARCHIVE/$folder/$STEM.keras" "$WORK/$folder/$STEM.keras"
  cmp "$ARCHIVE/$folder/$STEM.keras" "$WORK/$folder/$STEM.keras"
done
```

Continue at [section 3](#3-run-the-vae-and-ae) with `TRAIT=cc` only after both copies pass. In a quantitative run use `model_cc_com_qt` in place of `model` in all three commands and set `TRAIT=quantitative`. Neither of these model directories is required for association from saved scores.

## Separate prediction experiments

The following optional programs train classifiers. Keep their artifacts separate from association fits. Use only binary data with known labels 1 and 2, since these scripts map other values to the positive class. These commands are independent of the association protocol.

```bash
PRED="$(mktemp -d "$WORK/prediction.XXXXXXXX")"
(
  cd "$PRED"
  python "$GEVAT_DIR/runner/gevat_predictor.py" "$RAW"
  python "$GEVAT_DIR/runner/gevat_dual_task.py" "$RAW" \
    --model_type joint --output_dir "$PRED/joint" --epochs 5 --batch_size 32 \
    --latent_dim 32 --learning_rate 0.001 --test_size 0.2 --run_cv --n_folds 3
)
```

The predictor fits classifiers on VAE latent means. Its checkpoint directory overlaps the pooled VAE naming convention, so use a fresh directory. The dual-task runner combines reconstruction and classification and has its own loss options. Inspect `python runner/gevat_dual_task.py --help` for its optional tuning flags. Neither produces the paired MOKA association report.
