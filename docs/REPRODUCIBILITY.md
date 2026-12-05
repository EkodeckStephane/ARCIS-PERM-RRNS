# ARCIS V1 reproducibility guide

## Verify source and run regression tests

Run the commands in the [README](../README.md) from a fresh clone. The tests cover coding and framing, receipt validation, tamper checks, bank labels, replay ownership, calibration and test caches, channel transformations, detector controls and the comparator contract. No dataset download is required at this level. Record the Git commit, Python version, CPU wheel versions and command exit codes.

The integrated package combines the required source at NARCIS revision `e1706a8e59aa078b188a4a621590d9c90491de99` with the frozen campaign overlay. The overlay copies of `protocol.py` and `__init__.py` are retained within `campaign/` for manifest verification. As in the original campaign runner, execution uses the base package copies of those two files. The frozen manifest includes the source package, campaign scripts, input records, checkpoints and logs. The codebook identity is `ARCIS-CYCLIC-PREFIX-64`. The permutation commitment is `5a4328ad58fc4885ce362cddb4c14e7c236dda417cfb6534bfb47705359fd0f7`.

## Recompute results from the archived records

Extract the accompanying `ARCIS_V1.0_Reproducibility.zip` outside the repository. Use a working copy of its `evidence/` directory because the verifiers write derived reports alongside the inputs.

```sh
cd /path/to/working-copy/evidence
python audit_aggregate.py
python audit_final_aggregates.py
```

Use NumPy 2.4.6 for exact reproduction of the observer control selections. The input records contain 16,100 ARCIS rows, 840 comparator rows, 1,610 summary rows and 900 scored contrast observations. Check 90 primary strata, including clean controls. There are nine AUCs and 450 distinct positive and control sequences in the design. These checks recompute counts, traffic-normalised results and AUCs from the stored observations. Independent feature extraction, detector fitting and image decoding require a separate replay.

## Replay the frozen campaign from retained inputs

Obtain the calibrated banks, original VOC image files, frozen receipt, original authorization tied to that receipt and the corresponding numerical environment. Source assets and their hashes are documented in [the frozen protocol](../campaign/FREEZE_PROTOCOL.md) and [the source manifest](../campaign/SHA256_FINAL.json). Use the official PASCAL VOC 2012 images with the original byte content and names in `campaign/VOC_SELECTION.json`. Use Caltech-101 and `campaign/DEV_PARTITION.json` for the separate detector preparation step. Keep third-party images outside this repository.

The frozen CPU profile recorded Python 3.13.18, x86-64 AVX2, MKL-DNN enabled, one intra-operation and one inter-operation thread, torch 2.10.0+cpu, torchvision 0.25.0+cpu, NumPy 2.4.6, Pillow 11.3.0, SciPy 1.16.3, pandas 2.2.3 and scikit-learn 1.6.1. The replay also checks the hash of the PyTorch configuration. The released receipt provides the authoritative runtime profile. A profile that differs may still pass the regression suite.

On newer x86-64 CPUs, the PyTorch-reported capability and the CPU kernels chosen by oneDNN can differ. This was observed during independent replay. In particular, setting the PyTorch capability to AVX2 without capping oneDNN on the validation host changed the development bank and observer coefficients. The following settings reproduced the checked encoder prefixes bit for bit, the original development bank and sequence records, and the detector coefficients to within 2.11e-13 on that host. Set these variables before starting Python and record them when reporting a replay.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 DNNL_MAX_CPU_ISA=AVX2
```

The instructions below consume the existing bank state and receipt. Use separate output storage. Each of the five banks must contain its original metadata and clean descriptors. The preparation steps and original Colab orchestration are included in the accompanying archive.

```sh
export PYTHONPATH="$PWD/src:$PWD/campaign"
python campaign/run_final.py \
  --pkg "$PWD/campaign" \
  --state /path/to/original/bank-preparation-id \
  --voc /path/to/VOC2012 \
  --receipt /path/to/frozen-receipt-directory \
  --authorization /path/to/original/AUTHORIZATION.json \
  --output /path/to/separate/results
```

The receipt directory contains `FREEZE_RECEIPT.json`, `DETECTOR.json` and `EMISSION_PLAN.json` under those exact names. The analysis archive calls the identical plan file `FINAL_EMISSION_PLAN.json`. The runner uses the digest of the receipt as the output subdirectory. It validates the profile, frozen assets and bank identity before it resumes or generates case files. It expects 5,600 case records and 455,000 perturbed descriptor evaluations before cache reuse. The runtime depends on the host and input state.

For an independent reconciliation of the retained case store and descriptor caches, pass the receipt hash output directory as `--state` and the archive's `evidence/work` as `--inputs`:

```sh
python analysis_tools/audit_results.py \
  --state /path/to/results/receipt-hash \
  --inputs /path/to/evidence/work \
  --out /path/to/new-audit-directory \
  --verify-cache
```

Only a complete input state can reconcile the case records to all 16,100 consolidated rows. The full decoder replay, comparator fidelity to the published method and detector retraining are separate claims. Latency here is local computation time. The five banks share the same images, so treating all observations as independent would misstate uncertainty.

## Supplementary V1 experiments

The [supplementary reproducibility directory](../repro/v1_extensions/) covers the equal-image Guo–Ping comparison and the local framed observer. Its lightweight runner uses the archived P4 decisions or the retained descriptors, and a separate CPU dependency profile.
