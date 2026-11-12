"""Run the diffrt suite: tmp/vhuman-rocm-venv/bin/python -m diffrt.tests.test_all (LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib)."""
from pathlib import Path
import unittest


def load_tests(loader, tests, pattern):
    modules = [f"{__package__}.{p.stem}" for p in sorted(Path(__file__).parent.glob("test_*.py")) if p.stem != "test_all"]
    return loader.loadTestsFromNames(modules)


if __name__ == "__main__":
    unittest.main()
