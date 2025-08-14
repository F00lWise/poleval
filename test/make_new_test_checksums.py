import pandas as pd
import hashlib
import sys
import os

"""
Run this script only to generate new checksums for the unttist checking consistency of generated data.
Only when the generated data are supposed to permanently change should this be necessary!
"""

PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../examples/"))


def calculate_checksum(file_path):
    """Calculate the SHA256 checksum of a normalized CSV file."""
    df = pd.read_csv(file_path)
    # Round floats to 10 decimal places to avoid errors from computational precision
    df = df.round(10)
    # Serialize the DataFrame to a consistent CSV string
    normalized_csv = df.to_csv(index=False)
    # Compute the checksum of the normalized content
    sha256 = hashlib.sha256()
    sha256.update(normalized_csv.encode("utf-8"))
    return sha256.hexdigest()

if __name__ == "__main__":
    # Pass file paths as command-line arguments
    filenames = ["example_0_dataC1s.csv",
                    'example_0_dataGa2p.csv',
                    'example_0_dataO1s.csv',
                    'example_0_dataPd3d.csv']

    for file in filenames:
        file_path = os.path.join(PROJ_DIR, file)
        checksum = calculate_checksum(file_path)
        print(f"{file_path}: {checksum}")