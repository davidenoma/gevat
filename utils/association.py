"""GEVAT interface to the isolated MOKA association workflow."""
from pathlib import Path
import shutil
import subprocess
import tempfile

SOURCES = {"E": "encoder_snp_and_weights", "D": "decoder_snp_and_weights",
           "ED": "encoder_decoder_snp_and_weights", "XAI": "shap_weights"}


def add_options(parser):
    """Add optional association parameters to the single-folder ArgumentParser."""
    group = parser.add_argument_group("MOKA association using saved SNP weights")
    group.add_argument("--association-only", action="store_true", help="Skip all training, pruning and extraction")
    group.add_argument("--covariates-file", type=Path, help="Tab-separated FID, IID and covariates")
    group.add_argument("--covariates", nargs="+", help="External columns to select, default all")
    group.add_argument("--categorical-covariates", nargs="+", help="Selected columns to treatment-code")
    group.add_argument("--compute-pcs", action="store_true", help="Calculate individual PCs on an existing pruned panel")
    group.add_argument("--pc-prefix", type=Path, help="PLINK prefix for PCs, default <prefix>_prune")
    group.add_argument("--n-pcs", type=int, default=10)
    group.add_argument("--include-sex", action="store_true", help="Use FAM column 5 as a factor")
    group.add_argument("--output-dir", type=Path, help="Isolated output root, default results/")
    group.add_argument("--moka-dir", type=Path, help="Updated MOKA repository, default ~/moka")
    group.add_argument("--gene-regions-file", type=Path, help="Already flanked MOKA CSV")
    group.add_argument("--weights-file", type=Path, help="Existing GEVAT, PCA-GEVAT or external weight table")
    group.add_argument("--weights-type", help="Output label for a file or saved method E, D, ED, XAI")
    group.add_argument("--weight-mode", choices=("file", "uniform", "skat"), default="file")
    group.add_argument("--cores", type=int, default=4, help="Concurrent chromosome workers")
    group.add_argument("--use-conda", action="store_true", help="Let Snakemake manage R and Python dependencies")


def requested(args):
    """Return True for an opt-in invocation. Never silently drop adjustment options."""
    return (args.association_only or args.compute_pcs or args.include_sex or args.covariates_file
            or args.covariates or args.categorical_covariates or args.pc_prefix or args.output_dir
            or args.moka_dir or args.gene_regions_file or args.weights_file or args.weights_type
            or args.weight_mode != "file" or args.n_pcs != 10 or args.use_conda or args.cores != 4)


def validate(args):
    """Reject incompatible CLI options before starting any preprocessing or training."""
    if args.spectral:
        raise ValueError("The isolated workflow does not support spectral decorrelation. "
                         "The transformed intercept and covariates have not been validated.")
    if args.reconstruction and (args.association_only or args.weights_file or args.weight_mode != "file"):
        raise ValueError("--reconstruction cannot be combined with saved or unweighted association-only inputs")
    if args.weight_mode != "file" and (args.weights_file or args.weights_type):
        raise ValueError("uniform and skat do not take weight files or labels")
    if args.cores < 1 or args.n_pcs < 1:
        raise ValueError("--cores and --n-pcs must be positive")
    if not args.compute_pcs and (args.pc_prefix or args.n_pcs != 10):
        raise ValueError("--pc-prefix and --n-pcs require --compute-pcs")
    if args.covariates and not (args.covariates_file or args.compute_pcs or args.include_sex):
        raise ValueError("Supply a covariate file or enable automatic covariates")


def saved_weights(args, prefix):
    """Resolve fixed weight sources before starting any association jobs.

    Parameters
    ----------
    args : argparse.Namespace
        CLI options. File mode defaults to all four original GEVAT sources.
    prefix : pathlib.Path
        Association BED prefix, with or without the pruning suffix.

    Returns
    -------
    list of tuple
        Method label and absolute weight filename, or None for SKAT baselines.
        A missing source raises FileNotFoundError and never triggers training.
    """
    if args.weight_mode != "file":
        return [(args.weight_mode, None)]
    if args.weights_file:
        return [(args.weights_type or args.weights_file.stem, str(args.weights_file.resolve(strict=True)))]
    stem = prefix.name if prefix.name.endswith(("_prune", "_pruned")) else prefix.name + "_prune"
    subdir = "hopt_cc_com_or_quant" if args.quantitative else "hopt"
    folders = [prefix.parent / "output_weights" / subdir, prefix.parent / "moka_pipeline/weights"]
    sources = []
    # Resolve the entire requested set before launching the first job.
    # An explicit --weights-file bypasses this naming convention.
    for method in ([args.weights_type] if args.weights_type else SOURCES):
        if method not in SOURCES:
            raise ValueError("Supply --weights-file for labels other than E, D, ED and XAI")
        filename = f"{stem}_{SOURCES[method]}.tsv"
        path = next((d / filename for d in folders if (d / filename).is_file()), None)
        if not path:
            raise FileNotFoundError(f"Missing {filename}. Specify --weights-file or select a saved --weights-type.")
        sources.append((method, str(path)))
    return sources


def run_association(args, prefix):
    """Invoke MOKA in an isolated directory with the existing genotype and weights.

    Parameters
    ----------
    args : argparse.Namespace
        Validated options from add_options. Paths are relative to the caller.
    prefix : pathlib.Path
        Absolute BED/BIM/FAM prefix with N individuals and M variants.

    Returns
    -------
    None
        Snakemake writes content-specific reports under output_dir and prints
        their paths. Configuration, models and source weights are never edited.
        Missing inputs and failed jobs propagate to the calling shell.

    Examples
    --------
    See the first-run command in README.md for a complete example using
    the distributed weights and four-window region CSV.
    """
    import yaml

    repo = (args.moka_dir or Path("~/moka")).expanduser().resolve()
    if not (repo / "workflow/rules/association.smk").is_file():
        raise FileNotFoundError("Set --moka-dir to a MOKA checkout with association.smk")
    cfg = yaml.safe_load((repo / "config/config.yaml").read_text())
    regions = args.gene_regions_file or repo / cfg["gene_regions_file"]
    output = (args.output_dir or Path("results")).resolve()
    plink = args.plink_path or shutil.which("plink") or repo / cfg["plink_path"]
    # All paths used by Snakemake must survive the switch to a temporary
    # working directory. The CLI is authoritative for adjustment options.
    cfg.update(association_only=True, output_dir=str(output), genotype_prefix=prefix.name,
               genotype_file_path=str(prefix.parent), gene_regions_file=str(regions.resolve(strict=True)),
               is_binary=not args.quantitative, plink_path=str(Path(plink).resolve()),
               spectral_decorrelated=False, is_spectral_decorrelated=False, weight_mode=args.weight_mode,
               use_covariates=bool(args.covariates_file or args.compute_pcs or args.include_sex),
               covariates_file=str(args.covariates_file.resolve(strict=True)) if args.covariates_file else None,
               covariates=args.covariates or [], categorical_covariates=args.categorical_covariates or [],
               compute_pcs=args.compute_pcs, n_pcs=args.n_pcs, include_sex=args.include_sex,
               pc_prefix=str(args.pc_prefix.resolve()) if args.pc_prefix else None)
    for label, path in saved_weights(args, prefix):
        cfg.update(weights_type=label, weights_file=path)
        # Give each method an independent config and Snakemake working tree.
        # Data and reports stay under the absolute output root after cleanup.
        with tempfile.TemporaryDirectory(prefix="gevat-moka-") as directory:
            stage = Path(directory)
            for name in ("scripts", "workflow"):
                (stage / name).symlink_to(repo / name, target_is_directory=True)
            (stage / "config").mkdir()
            (stage / "config/config.yaml").write_text(yaml.safe_dump(cfg))
            cmd = ["snakemake", "--snakefile", "workflow/Snakefile", "--cores", str(args.cores),
                   "moka_test", "--rerun-incomplete"]
            if args.use_conda:
                cmd += ["--use-conda", "--conda-prefix", str(output / ".conda")]
            print(f"Running MOKA {label} for {prefix.name}", flush=True)
            subprocess.run(cmd, cwd=stage, check=True)


def input_prefix(value):
    """Accept a PLINK prefix or a same-name cohort folder and check its trio."""
    path = Path(value).expanduser().absolute()
    prefix = path / path.name if path.is_dir() else path
    for ext in ("bed", "bim", "fam"):
        if not Path(str(prefix) + "." + ext).is_file():
            raise FileNotFoundError(f"Missing {prefix}.{ext}")
    return prefix
