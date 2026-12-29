# Installation and inputs

[Home](../README.md) · [Training](training.md) · [Association commands](association_testing.md) · [Check results](reproducibility.md)

For the [README example](../README.md#usage), complete steps 1 and 2. You can skip the model packages and full gene annotation.

## 1. Locate both repositories

GEVAT prepares weights and starts the analysis. MOKA runs the gene tests and writes the reports. Use Bash on Linux or macOS.

If you already have both repositories, skip cloning.

```bash
git clone https://github.com/davidenoma/gevat.git "$HOME/gevat"
git clone https://github.com/davidenoma/moka.git "$HOME/moka"
```

Set these paths once. Change them if you cloned into different folders.

```bash
export GEVAT_DIR="$HOME/gevat"
export MOKA_DIR="$HOME/moka"
cd "$GEVAT_DIR"
ls utils/association.py "$MOKA_DIR/workflow/rules/association.smk"
```

Both files must exist. If your MOKA folder has a different name, such as `../wkas_pipeline`, use that path with `--moka-dir` in the examples.

<details>
<summary>Check all example files and record the repository versions</summary>

```bash
for file in single_folder_reconstruction_and_moka.py utils/association.py \
            docs/example/gene_regions.csv \
            test_geno/test_geno.{bed,bim,fam} \
            output_weights/hopt/test_geno_encoder_snp_and_weights.tsv \
            "$MOKA_DIR/config/config.yaml" "$MOKA_DIR/workflow/rules/association.smk" \
            "$MOKA_DIR/scripts/prepare_association.py" "$MOKA_DIR/scripts/association.R"
do
  if [[ ! -s "$file" ]]; then
    printf 'Missing required file: %s\n' "$file" >&2
  fi
done
git rev-parse HEAD
git -C "$MOKA_DIR" rev-parse HEAD
git status --short
git -C "$MOKA_DIR" status --short
```

Resolve missing files before continuing. Record local modifications alongside both commit IDs. A commit ID alone cannot describe an uncommitted revision. The MOKA workflow used for this guide was available locally at `a2dd2255bdda2dd0bedea0f9ff0a08dacb55d171`.

</details>

## 2. Install the association tools

If you have a working Python 3 environment with these packages, skip to the checks.

```bash
conda create -n moka-association -c conda-forge -c bioconda \
  python=3.11 'snakemake>=8,<9' 'plink=1.90*' pyyaml pandas numpy r-base r-skat
conda activate moka-association
```

Check the active environment from the GEVAT folder.

```bash
python --version
python -c 'import numpy, pandas, yaml; print(numpy.__version__, pandas.__version__, yaml.__version__)'
plink --version
snakemake --version
Rscript -e 'library(SKAT); print(R.version.string); print(packageVersion("SKAT"))'
python single_folder_reconstruction_and_moka.py --help
```

You can now run the [four-region example](../README.md#usage) without a GPU.

- If PLINK 1.9 is outside your `PATH`, pass `--plink-path /path/to/plink`. Association-only execution requires an installed copy.
- To let Snakemake install the rule dependencies, add `--use-conda`. The launch environment still needs Conda, Snakemake, PLINK and PyYAML. MOKA reads `workflow/envs/association.yaml`.

<details>
<summary>Versions used to check the example</summary>

The `python` command was tested with Python 3.12.2, NumPy 1.26.4, pandas 2.3.3, PyYAML 6.0.3, Snakemake 8.0.1, PLINK 1.90b7.2, R 4.4.2 and SKAT 2.2.5. The launcher also ran with Python 3.13.3 and NumPy 2.4.2. Record the versions resolved on your machine.

</details>

### Training and extraction

Only install the model packages if you plan to train or load neural models. The loaders use `read_csv(verbose=...)`, which requires a compatible pandas release.

```bash
conda create -n gevat-model python=3.11 pip
conda activate gevat-model
python -m pip install -r requirements.txt 'pandas<3'
python -m pip check
python - <<'PY'
from importlib.metadata import version
import tensorflow as tf
import shap, hyperopt, sklearn, xgboost
for name in ("tensorflow", "keras", "numpy", "pandas", "hyperopt", "shap",
             "scikit-learn", "xgboost", "pyyaml"):
    print(name, version(name))
print("Visible GPUs", tf.config.list_physical_devices("GPU"))
PY
```

The requirements specify minimum versions. When reusing a checkpoint, match its original environment and verify the SHAP output shape. The [training guide](training.md) explains how to switch between environments or run both stages in one environment.

<details>
<summary>Historical software versions</summary>

The earlier README reported NumPy 1.21.6, pandas 1.3.5, TensorFlow and Keras 2.6.0, Hyperopt 0.2.7, Matplotlib 3.4.3, scikit-learn 0.24.2, XGBoost 1.5.2, SHAP 0.39.0, seaborn 0.11.2 and PyYAML 5.4.1. It also listed REGENIE 2.2.4 and SKAT 2.0.5 for benchmarking. These are historical records. The quick start uses the association software identified above. REGENIE is outside the GEVAT launcher.

</details>

## 3. Validate the input panel

| File | Required contents | Used by |
|---|---|---|
| `.bed` | SNP-major PLINK binary genotypes | PLINK, PC calculation and SKAT |
| `.bim` | Six headerless fields in BED order, chromosome, SNP ID, genetic distance, position, A1 and A2 | Weight mapping and regional selection |
| `.fam` | Six headerless fields in BED sample order, FID, IID, father, mother, sex and phenotype | Sample identity, optional sex and outcome |
| `.raw` | Space-separated additive dosages with FID, IID, PAT, MAT, SEX, PHENOTYPE followed by SNP columns | Neural runners only |
| Weight CSV or TSV | `SNP_ID,Chromosome,Position,Weight` with finite numeric weights | File-based tests |
| External TSV | `FID`, `IID` and requested covariates, preserving leading zeros | Optional adjustment |

For a folder argument `/data/study` the launcher expects `/data/study/study.bed`, `.bim` and `.fam`. The isolated workflow also accepts a file prefix such as `/data/study/cohort_A`. Omit the extension. Use simple names containing letters, digits, underscore, dot or hyphen and avoid shell metacharacters and spaces in training paths.

For binary outcomes use FAM 1 for control and 2 for case. MOKA excludes 0 and −9 as missing binary phenotypes. For quantitative outcomes pass `--quantitative`. A true zero is valid and −9 denotes missing. Sex codes are 1 male, 2 female and 0 unknown. Keep age in an external file. Inspect phenotype coding before training, since the neural data loaders have different filtering rules.

<details>
<summary>Check PLINK file dimensions and participant IDs</summary>

The following read-only check works on the example and can be repeated with a study prefix. It checks dimensions, duplicate sample IDs, variant IDs and the BED header. It reports counts only.

```bash
PREFIX="$PWD/test_geno/test_geno"
python - "$PREFIX" <<'PY'
from collections import Counter
from pathlib import Path
import sys
prefix = sys.argv[1]
def six(ext):
    with open(prefix + ext) as f:
        for number, line in enumerate(f, 1):
            fields = line.split()
            if len(fields) != 6:
                raise ValueError(f"{ext} row {number} must have six fields")
            yield fields
fam = list(six(".fam"))
snps = [r[1] for r in six(".bim")]
if not fam or not snps:
    raise ValueError("Empty panel")
if len({tuple(r[:2]) for r in fam}) != len(fam):
    raise ValueError("Duplicate FID/IID")
if len(set(snps)) != len(snps):
    raise ValueError("Duplicate BIM IDs")
bed = Path(prefix + ".bed")
with bed.open("rb") as f:
    if f.read(3) != bytes([108, 27, 1]):
        raise ValueError("Expected SNP-major BED")
if bed.stat().st_size != 3 + len(snps) * ((len(fam) + 3) // 4):
    raise ValueError("BED size disagrees with BIM/FAM")
print("Samples", len(fam), "variants", len(snps))
print("Sex codes", Counter(r[4] for r in fam))
print("Phenotypes coded 1 and 2", sum(r[5] == "1" for r in fam), sum(r[5] == "2" for r in fam))
PY
```

Expected for `test_geno` are 2,400 participants, 2,200 SNPs, 1,430 males, 970 females and 1,200 individuals in each binary phenotype class. Apply study-specific quality control before running GEVAT. This check does not establish reference build, ancestry, relatedness, marker quality or sample consent.

</details>

## Gene regions

The four-window example works directly from `docs/example/gene_regions.csv`. Its rows are copied from the archived MOKA annotation below. They illustrate single-variant, multivariant and overlapping windows on chromosomes 1 and 2. Do not use the example CSV for genome-wide reporting.

For a study supply a versioned CSV with columns `GeneName,Start,Stop,Chromosome` on autosomes 1–22. Both endpoints are inclusive. Match the genome build to the BIM. Use the boundaries as supplied, including any pre-existing flanks. Do not add the flanks again. MOKA uses the chromosomes in the CSV to construct its job graph.

<details>
<summary>Retrieve the historical 18,955-window annotation</summary>

The local MOKA revision above lacks `helper/gene_regions.csv`. To reproduce the **historical example annotation**, use the following Bash block with a full MOKA Git history. It reads the file from the named commit into a new directory, verifies its checksum and leaves the working tree alone. For an alternative annotation, set `REGIONS` to its absolute filename and record its own digest instead.

```bash
set -euo pipefail
umask 077
mkdir -p results
ANNOTATION="$(mktemp -d "$PWD/results/regions.XXXXXXXX")"
REGIONS="$ANNOTATION/gene_regions.csv"
git -C "$MOKA_DIR" show 1ce547683eaa84f77e55223a4c32f201fe002827:helper/gene_regions.csv > "$REGIONS"
python - "$REGIONS" <<'PY'
import csv, hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
digest = hashlib.sha256(p.read_bytes()).hexdigest()
if digest != "bfbd10567e3bdff54548f613a228e5be8f7846873ae62b4fbfe985d1daeebf66":
    raise ValueError("Unexpected annotation checksum")
with p.open() as f:
    print("Gene windows", sum(1 for _ in csv.DictReader(f)))
print("SHA-256", digest)
PY
export REGIONS
printf 'Annotation file: %s\n' "$REGIONS"
```

Expect 18,955 windows before intersecting with weighted variants. A shallow checkout may lack the pinned commit. Use a full checkout or an archived copy with the verified digest. In the [association commands](association_testing.md), replace `/data/annotation/gene_regions.csv` with the printed path or `"$REGIONS"` in the same shell.

</details>
