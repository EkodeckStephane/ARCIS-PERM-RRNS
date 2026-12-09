# ARCIS-PERM-RRNS

**ARCIS: Robust and Authenticated Coverless Image Steganography through Local Permutations and Redundant Residue Coding**

Research artifact for manuscript V1. ARCIS transmits short authenticated messages by selecting and ordering natural images from a finite, shared image bank. The transmission path combines a calibrated visual index, an alphabet of local permutations, a redundant residue number system (RRNS) and AES-GCM. Receiver accuracy depends on image retrieval under the specified transformations. The algebraic correction bound applies at the residue-symbol level. Preservation of the image pixels provides no guarantee of statistical indistinguishability.

## What the artifact covers

| Component | Location | Role |
| --- | --- | --- |
| Permutation codebook, RRNS and session logic | [src/narcis](src/narcis) | Evaluated coding, authentication and transport contracts |
| Frozen experiment | [campaign](campaign) | Source overlay, five encoder checkpoints, image selection, emission plan and integrity manifests |
| Regression tests | [tests](tests), [campaign/tests](campaign/tests) and [analysis_tools](analysis_tools) | Shared dependencies, campaign integration and independent audit logic |
| Campaign replay and analysis | [Reproducibility guide](docs/REPRODUCIBILITY.md) | Environment, exact inputs, commands, expected record counts and limits |

The retained Python namespace is `narcis` to preserve imports and experiment provenance. Only the campaign under the frozen cyclic codebook is evidence for V1.

## Supplementary V1 experiments

The equal-image Guo–Ping comparison and the local framed-observer experiment are
reproducible with the [supplementary runner and expected tables](repro/v1_extensions/).

## Quick verification

From the repository root on a CPU host with Python 3.12 or 3.13:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu torchvision==0.25.0+cpu
python -m pip install -r requirements.txt
python tools/verify_artifact.py
python -m pytest -q
```

The integrity check verifies the recorded campaign files and the correspondence between the frozen source overlay and the integrated package. The tests run without the benchmark images or remote state. See the guide for the stricter numerical profile used by the original experiment.

## Experimental design

Five fixed encoders use the same 7,000 selected PASCAL VOC 2012 images. The design covers 150 messages of 8, 32 or 64 bytes over 14 conditions, including clean, JPEG, noise, blur, rotation and cropping. Each primary result measures exact authenticated recovery of the whole message. Six decoding variants use identical traffic. Two additional uncoded ablations change traffic and address a different question. Classes-only operation at 64 bytes is inadmissible under the declared bank constraint and is tracked as such.

The Guo–Ping comparison is an independent eight-bit candidate implementation. Its two modes share a common 30-message workload. The observer was fitted on Caltech-101 development data and evaluated on VOC with artificial uniform-selection and reordering controls. The reported AUC describes those contrasts. The design does not support a claim of robustness to arbitrary visual transformations, operational concealment, or superiority over the published Guo–Ping implementation.

## Data and citation

Obtain the original images from [PASCAL VOC](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/) and [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) under their applicable terms. The accompanying reproducibility archive contains consolidated outcomes and observer scores. The original images are obtained from their respective providers. Contact the authors to request retained descriptor caches and other experimental state, subject to the applicable terms.

To cite this artifact, use the manuscript title above, manuscript version V1 and the Git commit used in your analysis. Author order is Stéphane Gaël R. Ekodeck, Arthur Ulrich Ewane, Juvet Karnel Sadié, Vivien Loïck Beyala Kamgang, Serge Alain Ebélé and Chantal Marguerite Mveh-Abia. No publication DOI or software reuse licence has been assigned. The public test keys are deterministic fixtures.

## Extended comparative evaluation

The [extended comparison directory](repro/v1_comparison/) provides the five independent candidate workflows, 8,820 archived observations, the matched workload, numerical replay and derived tables. It complements the frozen ARCIS implementation and the matched-image/observer experiments. The [complete companion supplementary archive](repro/supplementary/ARCIS_V1_ESM_1.zip) accompanies the manuscript; its [SHA-256 checksum](repro/supplementary/SHA256SUMS.txt) verifies the exact distributed ZIP.
