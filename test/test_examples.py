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

PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../examples/"))


def run_notebook(notebook_path):
    nb = nbformat.read(notebook_path, as_version=4)
    # Note that one could run with a designated kernel:
    # ep = ExecutePreprocessor(kernel_name=KERNEL)
    #
    # Here we assume that Jupyter is installed in the same virtual
    # environment that holds POLEVAL, so we do not need to change
    # the kernel.
    ep = ExecutePreprocessor()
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
    def test_checksums(self):
        """
        This function should assert that SHA256 hashes (or similar) of generated
        data files have certain (hard-coded) values, so we can make sure that
        updates of POLEVAL do not change the retrieved results.
        """
        raise NotImplementedError


if __name__ == "__main__":
    unittest.main()

