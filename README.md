# GEVAT

GEVAT (Genotype-Embedding-Weighted Variance-Component Test) uses SNP weights to test whether each gene region is associated with a trait. It reports one p-value per tested region.

## Usage

Run this command from the GEVAT folder after [installation](docs/installation.md). Replace `~/moka` with your [MOKA](https://github.com/davidenoma/moka) folder if it is elsewhere.

```bash
python single_folder_reconstruction_and_moka.py test_geno \
  --association-only --weights-type E \
  --weights-file output_weights/hopt/test_geno_encoder_snp_and_weights.tsv \
  --gene-regions-file docs/example/gene_regions.csv \
  --include-sex --moka-dir ~/moka
```

This example uses the supplied encoder weights and four gene regions. It fits two models on the same 2,400 people, one with sex as a covariate and one without. No training or GPU is needed.

### Check the results

Open the folder printed after `MOKA results`. For this example it is under `results/adjusted/test_geno/E/`.

| File | Expected result |
|---|---|
| `covariates/sample_summary.tsv` | 1,200 cases and 1,200 controls |
| `association/merged_adjusted.tsv` | Four gene regions, including NPHP4 with P ≈ 0.2654 |
| `comparison/significant_gene_counts.tsv` | Zero significant regions in either model at P < 0.0125 |

[Compare all four p-values](docs/reproducibility.md#example-results) or [troubleshoot a run](docs/reproducibility.md#troubleshooting).

## Run your own data

Use a PLINK prefix without the `.bed`, `.bim` or `.fam` extension. Replace the sample paths below with your files. Use [gene regions](docs/installation.md#gene-regions) for your genome build.

**With saved weights**, use `--association-only` to keep existing models and weights unchanged.

```bash
python single_folder_reconstruction_and_moka.py /data/cohort/cohort \
  --association-only --weights-type E --weights-file /data/weights/encoder.tsv \
  --gene-regions-file /data/annotation/gene_regions.csv --moka-dir ~/moka
```

**To train new models**, follow the [training guide](docs/training.md). Running the launcher with only a folder name can regenerate files.

| Task | Guide |
|---|---|
| Run GEVAT-E, D, ED and XAI together | [Use four saved weight tables](docs/association_testing.md#all-four-gevat-methods) |
| Adjust for PCs, sex, age or other covariates | [Covariate examples](docs/association_testing.md#adjust-for-covariates) |
| Analyze a continuous trait | [Quantitative example](docs/association_testing.md#quantitative-traits) |
| Compare with SKAT or PCA-GEVAT | [Baseline methods](docs/association_testing.md#skat-and-pca-gevat) |
| Extract weights from saved Keras models | [Reuse checkpoints](docs/training.md#files-and-checkpoint-reuse) |
| Verify an analysis or report the methods | [Reproducibility guide](docs/reproducibility.md) |

[Workflow diagram](https://github.com/user-attachments/assets/45a9332f-9c8f-4b8f-a0ac-ba66938105f9) · [All command options](docs/association_testing.md#command-reference) · [Prediction experiments](docs/training.md#separate-prediction-experiments)

## Support and attribution

For help, open a [GEVAT issue](https://github.com/davidenoma/gevat/issues) with the version, command, error and aggregate counts. Exclude individual identifiers, genotypes and private file paths. You can also contact david.enoma@ucalgary.ca or quan.long@ucalgary.ca.

When reporting analyses, cite the GEVAT study and the methods used, and identify the exact GEVAT and MOKA revisions. The project acknowledges the UK Biobank, dbGaP and WTCCC data resources, DisGeNET and the MOKA pipeline.

Contributions are welcome through a feature branch and pull request with a reproducible example.

## License

MIT License
