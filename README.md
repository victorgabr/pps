# This is a mirror of PyPlanScoring repository on Bitbucket.
More details about this package, take a look at the user manual: https://github.com/victorgabr/pps/blob/master/docs/_build/rinoh/pyplanscoring.pdf

Poster presented at 60th AAPM Meeting, Music City Center, Nashville, TN

SU-I-GPD-T-292 The Validation of PyPlanScoring Radiotherapy Dose
Evaluation Software - V.ALVES *, A.Nobeh, F.DeBlois

## Installation & usage

PyPlanScoring is still an alpha package and is not published on PyPI: the
repository has no `setup.py`/`pyproject.toml`, so there is nothing to
`pip install` directly from it. As the maintainer explained in
[issue #7](https://github.com/victorgabr/pps/issues/7), the intended way to
use it is to clone the repository and embed it as a local package:

1. Clone the repository:

        git clone https://github.com/victorgabr/pps.git

2. Make sure the cloned source directory is on your `PYTHONPATH`, e.g.:

        export PYTHONPATH=/path/to/pps:$PYTHONPATH

   or simply open the cloned folder as your project in your IDE (VS Code:
   use it as the workspace folder; PyCharm: open the folder as a project).

3. The dependencies are listed in `pyplanscoring/requirements.txt` (numpy,
   pydicom, scipy, matplotlib, pandas, numba, joblib, Pillow, quantities and
   vispy). Install them into your Python environment, e.g.:

        pip install -r pyplanscoring/requirements.txt

You can then import the package from the source directory, for example:

        from pyplanscoring.core.dicom_reader import PyDicomParser

More details about the API are in the user manual linked at the top of this
file.

