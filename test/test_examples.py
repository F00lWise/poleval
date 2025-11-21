"""
Test module to run all notebooks and check validity of produced data.

The order of execution matters, so we need to manually run test in correct
order. To test that all notebooks run without throwing errors, run (on the
command line):

```
python -m unittest discover -s test/ -k "Example"
```

To test validity of generated data, run:
    
```
python -m unittest discover -s test/ -k "Generated"
```
"""
import nbformat
import os
import unittest

from nbconvert.preprocessors import ExecutePreprocessor
import hashlib
import pandas as pd

PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../examples/"))
# Run all notebooks with the default kernel of the current virtual environment
KERNEL = "python3"


def run_notebook(notebook_path):
    nb = nbformat.read(notebook_path, as_version=4)
    ep = ExecutePreprocessor(kernel_name=KERNEL)
    # metadate declares _where_ (in which folder) to execute notebook
    ep.preprocess(nb, {"metadata": {"path": PROJ_DIR}})


class TestExampleNotebooks(unittest.TestCase):
    """
    Runs the example notebooks
    """
    def test_executes_wo_error_evaluation(self):
        """
        This function simply runs all notebooks and checks that no
        error is thrown.
        """
        print(f"Running Example notebooks ...")
        for fn in filter(lambda x: x.endswith(".ipynb") and x.startswith("Example"), os.listdir(PROJ_DIR)):
            print(f"\nRunning notebook {fn} ...")
            notebook_path = os.path.join(PROJ_DIR, fn)
            print(notebook_path)
            with self.subTest(msg=f"running {fn}"):
                run_notebook(notebook_path)

class TestGeneratedData(unittest.TestCase):
    """
    Checks that spectra saved from the example notebooks remain unchanged.
    """
    def test_checksums(self):
        def calculate_checksum(file_path):
            """Calculate the SHA256 checksum of a normalized CSV file."""
            df = pd.read_csv(file_path)
            # round floats to 10 decimal places to avoid errors from computational precision
            df = df.round(10)
            # Serialize the DataFrame to a consistent CSV string
            normalized_csv = df.to_csv(index=False)
            # Compute the checksum of the normalized content
            sha256 = hashlib.sha256()
            sha256.update(normalized_csv.encode("utf-8"))
            return sha256.hexdigest()
        
        """
        This function should assert that SHA256 hashes (or similar) of generated
        data files have certain (hard-coded) values, so we can make sure that
        updates of POLEVAL do not change the retrieved results.
        """
        filenames = ["example_0_dataC1s.csv",
                        'example_0_dataGa2p.csv',
                        'example_0_dataO1s.csv',
                        'example_0_dataPd3d.csv']
        
        expected_checksums = ['d7efd303650c478f99b3276f944f3c6e0d22e217cfe78f9536d91b3630354be7',
                                '716d16ef6dd70dc29f1b228772dcb5c0e1f72076847a643e84593bf8c1e74ad2',
                                '3d564c3e8452edbcad41c453086abb9f7168abc1d7b380f5d5ae4bfe48ccacb6',
                                'f9f8eec123457a9482b96252197baa09b13a1ad60d339925cf42adcfa6e9962e']
        for filename, expected_checksum in zip(filenames, expected_checksums):
            file_path = os.path.join(PROJ_DIR, filename)
            actual_checksum = calculate_checksum(file_path)
            self.assertEqual(actual_checksum, expected_checksum, "Checksum does not match!")


if __name__ == "__main__":
    unittest.main()

