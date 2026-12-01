# How Do RNNs and Transformers Divide Labor in Hybrid Language Models? — Experiment & Operator Package (`hybrid_gdn_fla`)

PyTorch operators, experiment implementations, and archived measurements accompanying

> **How Do RNNs and Transformers Divide Labor in Hybrid Language Models?**

---

## 1. Repository Structure / 代码分门别类结构

```text
hybrid-gdn-fla/
├── README.md                                     # Documentation & experiment-to-section mapping
├── LICENSE                                       # MIT License
├── pyproject.toml / requirements.txt             # Minimal pure-PyTorch package dependencies
├── run_all_experiments.sh                        # CLI runner (--tests | --quick | --controlled | --openweight | --all)
├── src/hybrid_gdn_fla/                           # Core operator, codec & model library (CUDA / MPS / CPU portable)
│   ├── ops.py                                    # Pillar 1 (1-pass GDN/KDA/GDN-2 & 2/4-tap ShortConv) + Pillar 2 (Prescaled-FP16 Bilateral Ruiz INT8)
│   ├── triton_kernels.py                         # Race-free `@triton.jit` CUDA/ROCm single-pass recurrent step kernel
│   ├── codecs.py                                 # Online state & KV codecs: Pure Ruiz (INT8), Unified Ruiz KV (§5.4), Event/Po2 Ruiz (6b), STEPQuant, KIVI, SVD & 1D baselines
│   ├── models.py                                 # Trainable GDN / KDA / GDN-2 / SC2+QSplit, SWA, CSA (-mu_h), 1x Shared KV, Global NoPE
│   ├── qwen35_loader.py                          # Pure-PyTorch + safetensors loader & online W=64 evaluator for Qwen3.5-4B & 9B
│   └── paths.py                                  # Portable accelerator, dataset & HuggingFace snapshot resolver
├── experiments/                                  # 14 experiment drivers across 6 categories
│   ├── 01_interface_and_priority/                # §1–§3: Recall ceiling (Eq. 1), +K_{B_1} circuit atlas, Prop. 2 saddle & 5-seed GDN/KDA/GDN-2
│   ├── 02_lag1_mechanics/                        # §2.2: lag-1 o lag-1 splicing, 1:1/3:1/7:1 ratios, conjugate routing, ShortConv-2 biopsy
│   ├── 03_lag0_and_cross/                        # §2.2 & §4: Prop. 1 SWA L(W-1) wall, 5K MuSiQue SVD vs weak tail, 32L -mu_h & 4-stage |S_T| cross
│   ├── 04_csa_receiver_codesign/                 # §2.3 & §4.2: 32L shared mu_h co-origin with CSA, stride-8 fix, 1x Shared KV & 16x Global NoPE
│   ├── 05_operator_and_benchmarks/               # §5: Kernel exactness, Thm. 1 & 2 bounds, speedups & 5-domain 110.6K-token online W=64 suite
│   └── 06_architectural_extensions/              # §6 & App. E: Pyramidal (funnel-horizon) cross-chunk reduction & intra-triplet rank tapering
├── tests/test_suite.py                           # Unit, Theorem 1/2, autograd, SVD stability & zero-hardcoded-path hygiene tests
├── data/                                         # Layer-level probe data and checksums for the external corpus inputs
└── results/                                      # Reference experiment JSON outputs
```

---

## 2. Installation and verification

From the repository root, install the package and run the checks that use generated tensors and the source files.

```bash
python -m pip install -e .
python tests/test_suite.py TestHybridGDNFLAKernels TestTrainableHybridModels TestRepositoryHygiene.test_zero_hardcoded_user_paths_and_valid_syntax
```

The `data/` directory contains the published layer-level measurements. The corpus-dependent drivers read local Parquet inputs. File names, upstream projects, and exact checksums for the authors' copies are listed in [data/README.md](data/README.md). The software is provided under the included MIT license. Each external dataset has its own terms.

To run the complete package checks with the original input files, put them in `data/` alongside `qwen_nonce_layers.csv`, then run the following commands.

```bash
(cd data && shasum -a 256 -c SHA256SUMS)
bash run_all_experiments.sh --tests
```

An existing input directory containing both the Parquets and the CSV can also be selected with `HYBRID_DATA_DIR`. The runner accepts `--quick`, `--controlled`, and `--openweight`. Open-weight runs can require downloading the Qwen checkpoints.

### Scope of the released drivers

The JSON files in `results/` contain the reference measurements. Some public drivers are reduced experiments. For example, `exp03` defaults to four layers, width 64 and 300 steps. The five-domain summary for Table 2 can be calculated from `results/results_5domain_online_suite_4b_9b.json` by averaging the five domain values with equal weight at each scale. The supplied `exp13` driver uses a different sample allocation and reads the first HotpotQA column, which is the ID in the archived input. The full Table 2 sampling driver is not included in this release. The real-checkpoint path in `exp08` compares short Web and Python-file metadata inputs. Its synthetic mode is a smoke check.

## 3. Experiment Matrix / 实验脚本与论文章节映射

| Category | Script (`experiments/`) | Paper Target |
| :--- | :--- | :--- |
| **01 Handshake & Harmony** | `01_interface_and_priority/exp01_multipair_recall_ceiling.py` | §1 Multi-pair recall ceiling (`Eq. 1`) |
| | `01_interface_and_priority/exp02_circuit_atlas_and_kb1.py` | §2.1 Carrying/Matching atlas & `+K_{B_1}` handshake |
| | `01_interface_and_priority/exp03_saddle_and_kda_gdn2_5seed.py` | §3 Prop. 2 saddle flow & 5-seed `GDN` vs `KDA` vs `GDN-2` (`Table 1`) |
| **02 Key-Composer `lag-1`** | `02_lag1_mechanics/exp04_splicing_and_mixing_ratios.py` | §2.2 `lag-1 o lag-1` splicing & `1:1`/`3:1`/`7:1` topologies |
| | `02_lag1_mechanics/exp05_conjugate_qv_and_qsplit.py` | §2.2 & App. C.1 Conjugate Q/V shift routing & `Q-Split` |
| | `02_lag1_mechanics/exp06_shortconv2_spectrum_and_ppl.py` | §2.2 `24x4` `ShortConv` spectrum & `ShortConv-2` pruning |
| **03 Horizon & State Biopsy** | `03_lag0_and_cross/exp07_swa_horizon_wall.py` | §2.2 Prop. 1 stateless SWA `L(W-1)` horizon wall |
| | `03_lag0_and_cross/exp08_musique_5k_spectrum_biopsy.py` | §4.1 `5K` `MuSiQue` static DC sink vs weak entity tail |
| | `03_lag0_and_cross/exp09_two_layer_cross_heatmaps_32l.py` | §4.2 `-mu_h` origin, 4-term split & 4-stage `|S_T|` cross biopsy |
| **04 Lightweight Receivers** | `04_csa_receiver_codesign/exp10_csa_shared_mu_origin_32l.py` | §2.3 & §4.2 32-layer shared `mu_h` co-origin of GDN `sigma_1^2` & `CSA` |
| | `04_csa_receiver_codesign/exp11_csa_phase_lock_and_kv_nope.py` | §2.3 & App. C.3 Stride-8 `CSA` fix, `1x` Shared KV & `16x` Global NoPE |
| **05 `HybridGDN-FLA` Suite** | `05_operator_and_benchmarks/exp12_kernel_equivalence_and_bounds.py` | §5.1–5.2 Single-pass exactness, Thms. 1 & 2 bounds & codec speedups |
| | `05_operator_and_benchmarks/exp13_five_domain_online_4b_9b.py` | §5.3 5-domain `110.6K`-token online `W=64` benchmark (`Table 2`) |
| **06 Pyramidal Hybrids** | `06_architectural_extensions/exp14_pyramidal_cross_chunk_funnel.py` | §6 & App. E.1 (`Table 9`): Pyramidal `pos=0` cross-chunk funnel & rank tapering |
