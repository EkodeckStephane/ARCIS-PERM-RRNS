# ARCIS V1 — Extended comparison

This directory accompanies the ARCIS V1 manuscript. The frozen ARCIS implementation remains unchanged. The complete comparison contains 8,820 archived observations, 17 configurations, 420 common message–condition cells and five independent retrieval candidates. SURF is excluded because its workload is incomplete. The separate equal-image Guo–Ping + Reed–Solomon benchmark is retained under ../v1_extensions.

## Numerical replay

Use Python 3.12 or 3.13 and install the dependencies in `requirements.txt`. Run `python replay_public.py --out results/comparison` from this directory. The public replay verifies the archived outcomes and regenerates global, length, condition, budget, paired bootstrap and Pareto tables; it does not regenerate visual descriptors or repeat decoding.

The five notebooks document the candidate execution workflows, including the fixed Keras DenseNet and bounded LTCS candidates. They require the original VOC images, the pinned revision and method-specific inputs. Original image bytes and third-party corpora are not redistributed here. The [complete companion supplement](../supplementary/ARCIS_V1_ESM_1.zip) preserves compact recorded evidence and the full original aggregate-analysis input archive. `article_figures/` contains the current TikZ/PGFPlots figure fragments. Verify the supplement against [its SHA-256 checksum](../supplementary/SHA256SUMS.txt). The original pixel files and full intermediate descriptor caches are not distributed in this archive; follow the corpus and calibration instructions for image-level reproduction.
