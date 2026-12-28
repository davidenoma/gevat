"""Test the GEVAT command line without training models."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "single_folder_reconstruction_and_moka.py"


class Association(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ["PATH"])

    def test_association_only(self):
        for tool in ("plink", "snakemake"):
            stub = self.bin / tool
            stub.write_text("#!/bin/sh\n" + ("exit 99\n" if tool == "plink" else
                'cp config/config.yaml "$CAPTURE"\n'))
            stub.chmod(0o700)
        self.env["CAPTURE"] = str(self.root / "captured.yml")
        for name in ("workflow/rules", "config", "scripts", "geno/model", "geno/output_weights/hopt"):
            (self.root / name).mkdir(parents=True)
        (self.root / "workflow/rules/association.smk").touch()
        (self.root / "config/config.yaml").write_text("gene_regions_file: genes.csv\n")
        (self.root / "genes.csv").touch()
        for ext in ("bed", "bim", "fam"):
            (self.root / f"geno/geno.{ext}").touch()
        weight = self.root / "geno/output_weights/hopt/geno_prune_encoder_snp_and_weights.tsv"
        model = self.root / "geno/model/saved.keras"
        for path in (weight, model):
            path.write_bytes(b"immutable")
        cmd = [sys.executable, str(CLI), "geno", "--association-only", "--weights-type", "E",
               "--moka-dir", ".", "--include-sex", "--compute-pcs", "--n-pcs", "3"]
        subprocess.run(cmd, env=self.env, cwd=self.root, check=True)
        cfg = yaml.safe_load((self.root / "captured.yml").read_text())
        self.assertTrue(cfg["association_only"] and cfg["include_sex"] and cfg["compute_pcs"])
        self.assertEqual(cfg["n_pcs"], 3)
        self.assertEqual(cfg["weights_file"], str(weight))
        self.assertEqual(model.read_bytes(), b"immutable")
        self.assertEqual(weight.read_bytes(), b"immutable")
        for flag in ("--spectral", "--reconstruction"):
            fail = subprocess.run(cmd + [flag], env=self.env, cwd=self.root, capture_output=True)
            self.assertNotEqual(fail.returncode, 0)

    def test_legacy_help(self):
        help_text = subprocess.check_output([sys.executable, str(CLI), "--help"], text=True)
        for flag in ("--reconstruction", "--quantitative", "--association-only", "--include-sex",
                     "--categorical-covariates", "--covariates-file", "--output-dir"):
            self.assertIn(flag, help_text)
