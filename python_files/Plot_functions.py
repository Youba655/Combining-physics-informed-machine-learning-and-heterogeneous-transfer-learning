# Author: Youba Abed
import pandas as pd


# Compute the overlap matrix: for each pair of CSV datasets, the number of rows
# they have in common (used to check how much source/target samples overlap).
def compute_overlap_matrix(files_dict):
    overlap_matrix = pd.DataFrame(index=files_dict.keys(), columns=files_dict.keys(), dtype=int)

    # Compare each pair of datasets
    for file1 in files_dict:
        df1 = pd.read_csv(files_dict[file1])
        for file2 in files_dict:
            df2 = pd.read_csv(files_dict[file2])
            # Get the common samples between df1 and df2
            common_samples = pd.merge(df1, df2, how='inner')  # assuming common columns for merging
            overlap_matrix.loc[file1, file2] = common_samples.shape[0]

    return overlap_matrix
