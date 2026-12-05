# ARCIS V1 supplementary reproducibility

This CPU-only extension reproduces the equal-image Guo–Ping benchmark and the
observer experiment on locally captured ARCIS application frames. It reuses the
frozen P4 corpus, messages and emission plan at
[52e2d5d](https://github.com/EkodeckStephane/ARCIS-PERM-RRNS/commit/52e2d5da0fb6547f449b5a2f15a07389bd10f572).
The experiments were designed after P4. The expected CSVs and execution record
are in [expected](expected/). The French [interpretation note](expected/NOTE_INTERPRETATION.md)
summarizes the results and their scope.

## Run from the repository root

The verified environment used Python 3.12.16 and dependencies in the adjacent
requirements file. Create a separate virtual environment for these analyses.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r repro/v1_extensions/requirements.txt

python repro/v1_extensions/run_benchmark.py --only equal --out results/equal
```

The first command that runs a benchmark needs no VOC images. It uses the
archived centroid decisions for 256 representatives under the 14 channels.
It checks all 840 original Guo–Ping records before evaluating 420 new RS cases.
It checks that all original ARCIS and new comparator cases have identical
numbers of image occurrences on the paired workload. The covers' byte counts
are tabulated separately.

For the framed observer, provide the original
[PASCAL VOC 2012 JPEGImages](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/)
directory. The runner checks the bytes of the 7,000 selected files against
the P4 manifest. The optional VOC Annotations directory regenerates and checks
the thematic category membership lists.

```sh
python repro/v1_extensions/run_benchmark.py --only both \
    --jpeg-dir /path/to/VOC2012/JPEGImages \
    --annotations-dir /path/to/VOC2012/Annotations \
    --out results/v1-extension
```

Use a new output directory for each run. The runner writes a ZIP beside the
directory and records execution status, package versions and output hashes.
Return status is nonzero if a selected experiment is blocked. When running
both experiments, the first can finish even if the second lacks image assets.

## Verify the inputs and outputs

```sh
(cd repro/v1_extensions && sha256sum -c INPUT_SHA256SUMS.txt)
(cd repro/v1_extensions/expected && sha256sum -c SHA256SUMS.txt)
diff -r repro/v1_extensions/expected/equal_images results/v1-extension/equal_images
diff -r repro/v1_extensions/expected/framed_observer results/v1-extension/framed_observer
```

The public artifact includes the compact centroid-decision maps and associated
archived descriptor commitments. To independently regenerate those decisions
from retained P4 descriptors, supply the original CID archive and PZM cache
available from the corresponding author subject to corpus terms. This option
verifies the CID, cache contract, block hashes and each resulting centroid
decision. It does not re-extract PZM features from JPEGs. For those steps use
the original [P4 replay guide](../../docs/REPRODUCIBILITY.md).

```sh
python repro/v1_extensions/run_benchmark.py --only equal \
    --cid /path/to/GUO_CID_L8.zip --pzm-cache /path/to/pzm_test \
    --out results/equal-with-cache
```

The small `narcis` package contains the needed modules from the frozen
revision. Its `protocol.py` carries the exact `keyed_permutation` function
excerpt so this CPU replay does not need PyTorch. The P4 selection and
emission-plan manifests are read directly from the repository's campaign
directory and checked against the archived receipt for framed capture.
Original JPEGs, raw image captures and the full PZM descriptor cache are
supplied separately as described above.

The observer uses local application-frame bytes and identically framed
synthetic VOC controls. Training and test differ by message identifier and
draw from a shared image pool. These results describe the tested controls and
do not estimate detectability on actual user traffic.
