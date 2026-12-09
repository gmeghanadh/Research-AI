"""Test package marker.

Makes `from tests.conftest import make_pdf` work under both `pytest` and
`python -m pytest`, independent of whether the current directory is on
sys.path (it is not when the pytest console script is used, which is what CI
does).
"""
