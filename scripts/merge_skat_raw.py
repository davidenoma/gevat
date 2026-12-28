#!/usr/bin/env python3
"""Merge 22 SKAT files without changing p-values or collapsing gene rows."""
import argparse
import csv
import os
import tempfile
from pathlib import Path


def signature(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ino


def merge(folder):
    name = folder.name
    source = folder / 'skat_submission' / 'skat_unweighted'
    output = source / f'merged_{name}_SKAT.tsv'
    files = [source / f'{name}_{c}_result_chr_{c}.txt' for c in range(1, 23)]
    before = [signature(p) for p in files]
    header, rows, counts = None, [], []
    for chrom, path in enumerate(files, 1):
        with path.open() as handle:
            contents = [line.split() for line in handle if line.strip()]
        if len(contents) < 2:
            raise ValueError(f'chr{chrom}: empty/header-only')
        if header is None:
            header = contents[0]
            if not {'Gene_name', 'pvalue'} <= set(header):
                raise ValueError('Gene_name/pvalue columns required')
        if contents[0] != header or any(len(r) != len(header) for r in contents[1:]):
            raise ValueError(f'chr{chrom}: inconsistent header or columns')
        counts.append(len(contents) - 1)
        rows.extend(contents[1:])
    if before != [signature(p) for p in files]:
        raise ValueError('source files changed during reading; retry after jobs finish')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=source, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
            writer.writerow(header)
            writer.writerows(rows)
        if before != [signature(p) for p in files]:
            raise ValueError('source files changed before publication')
        os.link(temporary, output)  # Atomic, refuses to overwrite.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    gene_index = header.index('Gene_name')
    print(f'MERGED {name}: {len(rows)} rows; {len({r[gene_index] for r in rows})} gene names')
    print('  Chromosome row counts:', ', '.join(f'{c}:{n}' for c, n in enumerate(counts, 1)))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sim-out', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', help='Only these dataset folder names')
    p.add_argument('--include-null', action='store_true')
    args = p.parse_args()
    for folder in sorted((args.sim_out / 'datasets').glob('sim_h*_rep_*')):
        if args.datasets and folder.name not in args.datasets:
            continue
        if not args.include_null and folder.name.startswith('sim_h0_rep_'):
            continue
        try:
            merge(folder)
        except (OSError, ValueError) as exc:
            print(f'SKIP {folder.name}: {exc}')
    print('File checks do not establish job completion; use after chromosome jobs finish.')


if __name__ == '__main__':
    main()
