"""Build the historical signed encoder-plus-decoder table for aligned exports."""

import argparse
import pandas as pd


def merge_and_sum(file1, file2, output_file):
    """Combine the two GEVAT score tables from a single VAE fit.

    Parameters
    ----------
    file1, file2 : str or path-like
        Comma-separated encoder and decoder exports, including the four
        columns SNP_ID, Chromosome, Position and Weight. Both files must
        have unique variant keys in exactly the same row order.
    output_file : str or path-like
        New path for the combined CSV. An existing file is replaced.

    Returns
    -------
    None
        Writes one signed sum per aligned variant. The helper does not
        validate input order. Run the check in docs/training.md first.
    """
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    merged_df = pd.merge(df1, df2, on=["SNP_ID", "Chromosome", "Position"])

    # The join establishes output coordinates. Addition below uses the
    # original DataFrame indices, so shuffled or missing rows invalidate ED.
    merged_df['Weight'] = df1['Weight'] + df2['Weight']

    merged_df.drop(['Weight_x', 'Weight_y'], axis=1, inplace=True)
    merged_df.to_csv(output_file, index=False)


def main():
    """Parse three positional paths and write the ED table."""
    parser = argparse.ArgumentParser(description="Merge and sum based on SNP_ID, Chromosome, and Position columns")
    parser.add_argument("file1", help="Path to the first input file")
    parser.add_argument("file2", help="Path to the second input file")
    parser.add_argument("output_file", help="Path to the output file")
    args = parser.parse_args()

    merge_and_sum(args.file1, args.file2, args.output_file)


if __name__ == "__main__":
    main()
