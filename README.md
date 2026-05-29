# SynapShard: DRL-Based Dynamic Shard Optimization for Blockchain Systems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Go 1.21+](https://img.shields.io/badge/Go-1.21%2B-00ADD8.svg)](https://go.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

> **SynapShard** uses Deep Reinforcement Learning (PPO) combined with Leiden community detection
> to dynamically optimize shard assignments in blockchain sharding systems, minimizing
> cross-shard transaction ratio (CSR) while maintaining load balance.

## Prerequisites

- **Python** ≥ 3.10
- **Go** ≥ 1.21 (for BlockEmulator)
- **CUDA** (optional, for GPU-accelerated training)

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the Experiments

Follow these steps to reproduce the results presented in the paper.

### 1. Data Preparation

First, generate the initial transaction graph and partition the accounts using the Leiden community detection algorithm:

```bash
cd data/preprocessing
python leiden_grouping.py
```

### 2. Train the DRL Agent

Train the PPO agent to optimize cross-shard ratios. This will output a trained model checkpoint in the `checkpoints/` directory.

```bash
python -m drl_agent.train \
    --run-name experiment_01 \
    --steps 2048 \
    --batch-size 64 \
    --val-steps 25000 \
    --seed 42
```

### 3. Run the Evaluation

To evaluate the system, you must run the DRL inference server and the blockchain emulator simultaneously.

**Terminal 1: Start the Inference Server**

```bash
python -m drl_agent.grpc_agent_server \
    --checkpoint checkpoints/experiment_01/best_model.pt \
    --port 50051
```

**Terminal 2: Start the Blockchain Emulator**

```bash
cd simulation/block-emulator
go build -o blockEmulator .
./blockEmulator
```

## Method Overview

SynapShard addresses the dynamic shard assignment problem through three components:

1. **Leiden Community Detection**: Groups Ethereum addresses into 256 communities based on transaction co-occurrence, reducing the search space from millions of addresses to hundreds of groups.

2. **PPO-based Shard Optimizer**: A Proximal Policy Optimization agent observes the current group-to-shard interaction matrix, load distribution, and CSR history to decide group migrations.

3. **gRPC Integration**: The trained policy is deployed as a gRPC server (Python) that communicates with the BlockEmulator (Go) for real-time shard reassignment.

| Feature          | Design Choice                      | Rationale                           |
| ---------------- | ---------------------------------- | ----------------------------------- |
| Action masking   | Binary mask before softmax         | Prevents invalid migrations         |
| Multi-action     | K=5 sequential migrations per step | Amortizes observation cost          |
| Reward shaping   | Potential-based (Ng 1999)          | Level bonus accelerates convergence |
| Temporal context | k=3 history window                 | Captures traffic trends             |
| Architecture     | LayerNorm, separate Actor-Critic   | Stable small-batch RL training      |

For detailed methodology, see [`drl_agent/README_METHOD.md`](drl_agent/README_METHOD.md).

## Testing

```bash
python -m pytest tests/ -v
```

## Acknowledgments

- [BlockEmulator](https://github.com/HuangLab-SYSU/block-emulator) — base blockchain emulator
- [XBlockETH](https://github.com/tczpl/XBlock-ETH) — Ethereum transaction dataset

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
