#!/usr/bin/env bash
# Unified Experiment & Operator Test Runner (Experiments Only — Zero Manuscript/Plotting Dependencies)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

MODE="${1:---quick}"

run_tests() {
  echo "=== [1] Running Unit, Theorem, Model & Path-Hygiene Test Suite ==="
  python3 tests/test_suite.py
}

run_quick_smoke() {
  echo "=== [2] Running Quick Smoke Verification Across All 14 Categorized Experiments ==="
  for script in \
    experiments/01_interface_and_priority/exp01_multipair_recall_ceiling.py \
    experiments/01_interface_and_priority/exp02_circuit_atlas_and_kb1.py \
    experiments/01_interface_and_priority/exp03_saddle_and_kda_gdn2_5seed.py \
    experiments/02_lag1_mechanics/exp04_splicing_and_mixing_ratios.py \
    experiments/02_lag1_mechanics/exp05_conjugate_qv_and_qsplit.py \
    experiments/02_lag1_mechanics/exp06_shortconv2_spectrum_and_ppl.py \
    experiments/03_lag0_and_cross/exp07_swa_horizon_wall.py \
    experiments/03_lag0_and_cross/exp08_musique_5k_spectrum_biopsy.py \
    experiments/03_lag0_and_cross/exp09_two_layer_cross_heatmaps_32l.py \
    experiments/04_csa_receiver_codesign/exp10_csa_shared_mu_origin_32l.py \
    experiments/04_csa_receiver_codesign/exp11_csa_phase_lock_and_kv_nope.py \
    experiments/05_operator_and_benchmarks/exp12_kernel_equivalence_and_bounds.py \
    experiments/05_operator_and_benchmarks/exp13_five_domain_online_4b_9b.py \
    experiments/06_architectural_extensions/exp14_pyramidal_cross_chunk_funnel.py
  do
    echo "--- Running ${script} --quick ---"
    python3 "${script}" --quick
  done
  rm -f results/_smoke_exp*.json
}

run_controlled() {
  echo "=== Running Full Controlled, Real-Corpus Pretraining & Pyramidal Funnel Suites ==="
  python3 experiments/01_interface_and_priority/exp01_multipair_recall_ceiling.py
  python3 experiments/01_interface_and_priority/exp02_circuit_atlas_and_kb1.py
  python3 experiments/01_interface_and_priority/exp03_saddle_and_kda_gdn2_5seed.py
  python3 experiments/02_lag1_mechanics/exp04_splicing_and_mixing_ratios.py
  python3 experiments/02_lag1_mechanics/exp05_conjugate_qv_and_qsplit.py
  python3 experiments/03_lag0_and_cross/exp07_swa_horizon_wall.py
  python3 experiments/04_csa_receiver_codesign/exp11_csa_phase_lock_and_kv_nope.py
  python3 experiments/05_operator_and_benchmarks/exp12_kernel_equivalence_and_bounds.py
  python3 experiments/06_architectural_extensions/exp14_pyramidal_cross_chunk_funnel.py
}

run_openweight() {
  echo "=== Running Open-Weight Qwen3.5-4B / 9B Biopsies & 5-Domain Online Suite ==="
  python3 experiments/02_lag1_mechanics/exp06_shortconv2_spectrum_and_ppl.py --mode qwen35
  python3 experiments/03_lag0_and_cross/exp08_musique_5k_spectrum_biopsy.py --scale 4B
  python3 experiments/03_lag0_and_cross/exp09_two_layer_cross_heatmaps_32l.py
  python3 experiments/04_csa_receiver_codesign/exp10_csa_shared_mu_origin_32l.py
  python3 experiments/05_operator_and_benchmarks/exp13_five_domain_online_4b_9b.py --scales 4B 9B
}

case "${MODE}" in
  --tests)
    run_tests
    ;;
  --quick)
    run_tests
    run_quick_smoke
    ;;
  --controlled)
    run_tests
    run_controlled
    ;;
  --openweight)
    run_tests
    run_openweight
    ;;
  --all)
    run_tests
    run_controlled
    run_openweight
    ;;
  *)
    echo "Usage: bash run_all_experiments.sh [--tests | --quick | --controlled | --openweight | --all]"
    exit 1
    ;;
esac
