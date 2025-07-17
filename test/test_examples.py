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

PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../examples/"))
# Run all notebooks with the default kernel of the current virtual environment
KERNEL = "python3"


def run_notebook(notebook_path):
    nb = nbformat.read(notebook_path, as_version=4)
    ep = ExecutePreprocessor(kernel_name=KERNEL)
    # metadate declares _where_ (in which folder) to execute notebook
    ep.preprocess(nb, {"metadata": {"path": PROJ_DIR}})


class TestExampleNotebooks(unittest.TestCase):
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

    def calculate_checksum(file_path):
        """Calculate the SHA256 checksum of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()

    class TestGeneratedData(unittest.TestCase):
        def test_checksums(self):
            """
            This function should assert that SHA256 hashes (or similar) of generated
            data files have certain (hard-coded) values, so we can make sure that
            updates of POLEVAL do not change the retrieved results.
            """
            file_paths = os.path.join(PROJ_DIR, ["example_0_dataC1s.csv",
                                                 'example_0_dataGa2p.csv',
                                                 'example_0_dataO1s.csv',
                                                 'example_0_dataPd3d.csv'])
            expected_checksums = ["01ca934cb72a4096cebcebc4e847dfff1b492495d271ddc76f340c71f2703cde",
                                  '604be5f36f762c4b8775da784bb48b48aeb6658916773a3e73c1683f872f79f4',
                                  '76fe33f8766756e45e764c7b07b2d86f0e4716b54f40f14748fc315dc05b311a',
                                  'f0c898ffae72f4fa265eefe9d80726fb81c35161060646f69269472fec0b6b5b']
            for file_path, expected_checksum in zip(file_paths, expected_checksums):
                actual_checksum = calculate_checksum(file_path)
                self.assertEqual(actual_checksum, expected_checksum, "Checksum does not match!")


if __name__ == "__main__":
    unittest.main()

