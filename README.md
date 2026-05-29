# SynapShard: DRL-Based Dynamic Shard Optimization for Blockchain Systems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Go 1.21+](https://img.shields.io/badge/Go-1.21%2B-00ADD8.svg)](https://go.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

> **SynapShard** uses Deep Reinforcement Learning (PPO) combined with Leiden community detection
> to dynamically optimize shard assignments in blockchain sharding systems, minimizing
> cross-shard transaction ratio (CSR) while maintaining load balance.

---

## Architecture

```
                     ┌─────────────────────────────┐
                     │   Ethereum Transaction Data  │
                     │   (XBlockETH dataset)        │
                     └──────────────┬──────────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │   Leiden Community Detection  │
                     │   (256 groups from tx graph)  │
                     └──────────────┬──────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              │                     │                     │
   ┌──────────▼──────────┐  ┌──────▼───────┐  ┌─────────▼─────────┐
   │  State Extraction   │  │  PPO Agent   │  │  BlockEmulator    │
   │  s_t ∈ R^{4659}     │──│  (Python)    │──│  (Go, gRPC)       │
   │  [M|L|C|H_loc|H_gl] │  │  Actor-Critic│  │  Shard Simulation │
   └─────────────────────┘  └──────────────┘  └───────────────────┘
                                    │
                     ┌──────────────▼──────────────┐
                     │   Migration Plan (gRPC)      │
                     │   group_id → target_shard    │
                     └─────────────────────────────┘
```

## Repository Structure

```
SynapShard/
├── drl_agent/                  # PPO-based shard optimizer (Python)
│   ├── config.py               # Hyperparameters and dimensions
│   ├── networks.py             # Actor-Critic neural networks
│   ├── ppo_agent.py            # PPO algorithm (GAE, clipped surrogate)
│   ├── state_extraction.py     # Observation vector construction
│   ├── shard_state.py          # Group-to-shard mapping manager
│   ├── train.py                # Training loop with validation
│   ├── grpc_agent_server.py    # gRPC inference server
│   └── README_METHOD.md        # Detailed methodology notes
├── data/
│   └── preprocessing/          # Leiden community detection pipeline
│       ├── config.py           # Paths and hyperparameters
│       └── leiden_grouping.py  # Transaction graph → 256 communities
├── simulation/
│   ├── block-emulator/         # Modified BlockEmulator (Go)
│   │   ├── synapshard/         # Custom SynapShard consensus module
│   │   ├── partition/          # Shard partitioning strategies
│   │   └── run_benchmark.bat   # Benchmark orchestration
│   └── proof_simulation/       # ZKP state migration verification
├── benchmark_results/          # Analysis & plotting scripts
│   ├── plot_results.py         # Publication-quality figures
│   ├── plot_ablation.py        # Ablation study plots
│   └── leiden_benchmark.py     # Leiden parameter sensitivity
├── tests/                      # Unit tests
├── scripts/                    # Reproduction scripts
├── requirements.txt            # Python dependencies
├── DATA.md                     # Dataset information
├── CITATION.cff                # Citation metadata
└── LICENSE                     # MIT License
```

## Prerequisites

- **Python** ≥ 3.10
- **Go** ≥ 1.21 (for BlockEmulator)
- **CUDA** (optional, for GPU-accelerated training)

## Installation

```bash
git clone https://github.com/<OWNER>/SynapShard.git
cd SynapShard

pip install -r requirements.txt
```

## Quick Start

### 1. Data Preprocessing

See [DATA.md](DATA.md) for dataset information. The raw Ethereum transaction data comes from [XBlockETH](https://github.com/xblock-eth/XBlockETH).

```bash
cd data/preprocessing
python leiden_grouping.py
```

### 2. Train the DRL Agent

```bash
python -m drl_agent.train \
    --run-name experiment_01 \
    --steps 2048 \
    --batch-size 64 \
    --val-steps 25000 \
    --seed 42
```

### 3. Run Inference Server

```bash
python -m drl_agent.grpc_agent_server \
    --checkpoint checkpoints/experiment_01/best_model.pt \
    --port 50051
```

### 4. Run Benchmarks

```bash
cd simulation/block-emulator
go build -o blockEmulator .
./blockEmulator

cd benchmark_results
python plot_results.py
python plot_ablation.py
```

## Method Overview

SynapShard addresses the dynamic shard assignment problem through three components:

1. **Leiden Community Detection**: Groups Ethereum addresses into 256 communities based on transaction co-occurrence, reducing the search space from millions of addresses to hundreds of groups.

2. **PPO-based Shard Optimizer**: A Proximal Policy Optimization agent observes the current group-to-shard interaction matrix, load distribution, and CSR history to decide group migrations.

3. **gRPC Integration**: The trained policy is deployed as a gRPC server (Python) that communicates with the BlockEmulator (Go) for real-time shard reassignment.

| Feature | Design Choice | Rationale |
|---------|--------------|-----------|
| Action masking | Binary mask before softmax | Prevents invalid migrations |
| Multi-action | K=5 sequential migrations per step | Amortizes observation cost |
| Reward shaping | Potential-based (Ng 1999) | Level bonus accelerates convergence |
| Temporal context | k=3 history window | Captures traffic trends |
| Architecture | LayerNorm, separate Actor-Critic | Stable small-batch RL training |

For detailed methodology, see [`drl_agent/README_METHOD.md`](drl_agent/README_METHOD.md).

## Reproducibility

- All random seeds are set explicitly (`--seed` flag controls `torch`, `numpy`, and Python `random`)
- Model checkpoints include optimizer state for resumable training
- See [`scripts/reproduce.sh`](scripts/reproduce.sh) for end-to-end reproduction

## Testing

```bash
python -m pytest tests/ -v
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{tran2026synapshard,
  title   = {SynapShard: DRL-Based Dynamic Shard Optimization for Blockchain Systems},
  author  = {Tran, Hoang Hai},
  year    = {2026},
  note    = {Source code available at \url{https://github.com/<OWNER>/SynapShard}}
}
```

## Acknowledgments

- [BlockEmulator](https://github.com/HuangLab-SYSU/block-emulator) — base blockchain emulator
- [Leiden Algorithm](https://github.com/vtraag/leidenalg) — community detection
- [gnark](https://github.com/ConsenSys/gnark) — ZKP framework for state migration proofs
- [XBlockETH](https://github.com/xblock-eth/XBlockETH) — Ethereum transaction dataset

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
