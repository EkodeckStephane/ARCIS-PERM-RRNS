# ARCIS V1 — Extended comparison

This directory accompanies the ARCIS V1 manuscript. The frozen ARCIS implementation remains unchanged. The complete comparison contains 8,820 archived observations, 17 configurations, 420 common message–condition cells and five independent retrieval candidates. SURF is excluded because its workload is incomplete. The separate equal-image Guo–Ping + Reed–Solomon benchmark is retained under ../v1_extensions.

## Numerical replay

Use Python 3.12 or 3.13, numpy==2.3.5 and pandas==2.2.3. Run `python replay_public.py --out results/comparison` from this directory. The public replay verifies the archived outcomes and regenerates global, length, condition, budget, paired bootstrap and Pareto tables; it does not regenerate visual descriptors or repeat decoding.

The five notebooks document the candidate execution workflows, including the fixed Keras DenseNet and bounded LTCS candidates. They require the original VOC images, the pinned revision and method-specific inputs. Original image bytes and third-party corpora are not redistributed here. The original archive supplied with the article preserves the compact recorded evidence and audit scripts; it is distinct from the full descriptor caches. The complete supplementary archive still needs to be transferred to the repository; this directory does not claim that transfer is complete.
