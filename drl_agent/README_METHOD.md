# DRL Agent – Method Notes

> Summary of key implementation details from `drl_agent/` for the SynapShard paper methodology section.

---

## 1. Problem Overview

SynapShard uses **Deep Reinforcement Learning (DRL)** to solve the **Dynamic Shard Assignment** problem:
migrate Leiden communities across shards to minimize Cross-Shard Transaction Ratio (CSR) while keeping load balanced.

This is a continuing task (no episode boundary) — the partition changes every epoch.

---

## 2. Architecture

```
Blockchain Transactions
        │
        ▼
  Leiden Clustering  →  G community groups
        │
        ▼
  State Extraction   →  Observation vector s_t ∈ R^{DIM_STATE}
        │
        ▼
  PPO Agent (Actor-Critic)
    ├── Actor  → Categorical policy π(a|s)  [G×N + 1 actions]
    └── Critic → State-value V(s)
        │
        ▼
  Migration Action   →  (group_id, target_shard) or No-Op
        │
        ▼
  BlockEmulator (Go) ←── gRPC MigrationPlan
```

---

## 3. State Space

### 3.1. Observation Vector

| Symbol     | Size  | Description                                  |
|------------|-------|----------------------------------------------|
| `M_flat`   | G × N | Group-to-shard interaction matrix (row-normalized) |
| `L`        | G     | Group load fraction                          |
| `C`        | G     | Per-group cross-shard ratio                  |
| `H_local`  | N × k | Per-shard CSR history (k recent epochs)      |
| `H_global` | k     | System-wide CSR history                      |

**Total dim:** `DIM_STATE = G×N + G + G + N×k + k`

With G=256, N=16, k=3 → **DIM_STATE = 4,659**.

### 3.2. Key Properties

- **M_flat:** Row-normalized interaction matrix. Main signal reflecting current traffic patterns.
- **C:** `C[g] = 1 - M[g, home_shard[g]] / sum(M[g,:])`. Measures how "misplaced" each group is.
- **Temporal context:** H_local and H_global provide k=3 steps of history for non-stationary traffic.
- **OOV Handling:** Unknown addresses fall back to group 0 at runtime.

---

## 4. Action Space

### 4.1. Definition

**|A| = G × N + 1**

- Action `a = g × N + s` → migrate group `g` to shard `s`
- Action `a = G × N` → No-Op

### 4.2. Action Masking

Binary mask applied before softmax:

```
mask[g, s] = 0  if:
  1. s == current_shard[g]        (already there)
  2. cooldown_timers[g] > 0       (recently migrated)
  3. shard_load[s] > 1.5 × avg    (target overloaded)

mask[No-Op] = 1  (always valid)
```

Invalid logits set to -1e9 before Categorical sampling.

### 4.3. Multi-Action per Step

Each step: up to K=5 sequential migrations.
- Execute action, update assignment, recompute mask, select next.
- Stop early on No-Op.
- Only first action stored in PPO buffer.

---

## 5. Reward Function

```
R = α · ΔCSR + β · (1 - CSR_after) - δ · CoV²
```

| Component | Formula | Weight | Purpose |
|-----------|---------|--------|---------|
| CSR improvement | `(CSR_before - CSR_after) × 100` | α=1 | Directional signal |
| Level bonus | `(1 - CSR_after) × 5` | β=1 | Potential shaping (Ng 1999) |
| Load balance | `-CoV² × 2` | δ=1 | Penalize imbalance |

CSR measured on **next epoch** traffic after applying migrations.

---

## 6. PPO Algorithm

### 6.1. Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| n_steps | 2048 | Rollout length |
| batch_size | 64 | Mini-batch size |
| n_epochs | 10 | Optimization epochs per update |
| γ | 0.99 | Discount factor |
| λ | 0.95 | GAE smoothing |
| ε | 0.2 | PPO clip range |
| ent_coef | 0.001 | Entropy bonus |
| lr | 3e-4 | Learning rate (Adam) |
| max_grad_norm | 0.5 | Gradient clipping |

### 6.2. GAE

```
δ_t = r_t + γ · V(s_{t+1}) · (1 - done_t) - V(s_t)
Â_t = Σ (γλ)^l · δ_{t+l}
returns_t = Â_t + V(s_t)
```

### 6.3. PPO-Clip Objective

```
L_CLIP = E[ min(ratio · Â, clip(ratio, 1-ε, 1+ε) · Â) ]
L_actor = -L_CLIP - c_ent · H[π]
L_critic = MSE(V_new, returns)
```

Separate optimizers for Actor and Critic.

---

## 7. Network Architecture

### Actor

```
Input (4659) → Linear(4659, 1024) → LayerNorm → ReLU
             → Linear(1024, 1024) → LayerNorm → ReLU
             → Linear(1024, 512)  → ReLU
             → Linear(512, |A|)   → Masking → Categorical
```

### Critic

Same backbone, `Linear(512, 1)` head → scalar V(s).

Uses LayerNorm (not BatchNorm) for stability with small RL batch sizes.
Separate Actor/Critic (no shared trunk) to avoid gradient conflict.

---

## 8. Training Loop

```
while True:
    1. Load epoch from training data (cycling through parquet files)
    2. extract_epoch_state() → observation
    3. Compute CSR_before on next epoch
    4. Execute up to K=5 migrations
    5. Compute CSR_after on next epoch
    6. compute_reward()
    7. Update history
    8. Store transition in RolloutBuffer
    9. If buffer full → PPO update
   10. If val_steps reached → validate → early stopping
   11. Epoch cycle boundary → soft reset (perturb 5% of groups)
```

### Soft Reset
At epoch cycle boundary, randomly reassign ~5% of groups to maintain exploration.

### Cooldown
Each group has 3-step cooldown after migration. Prevents oscillation.

### Early Stopping
Validate every 256 steps with greedy policy. Stop after 10 consecutive non-improvements.

---

## 9. gRPC Deployment

Frozen PPO policy served via gRPC (Python server ↔ Go BlockEmulator):

- **Input:** StateMatrix (interaction_matrix, group_load, assignment, CSR history)
- **Output:** MigrationPlan (list of migrations, predicted CSR)
- **Port:** 0.0.0.0:50051

---

## 10. Mathematical Formulations

### State vector:
$$\mathbf{s}_t = [\hat{M}_t \in \mathbb{R}^{G \times N},\ \mathbf{L} \in \mathbb{R}^G,\ \mathbf{C}_t \in \mathbb{R}^G,\ H^{local}_t \in \mathbb{R}^{N \times k},\ H^{global}_t \in \mathbb{R}^k]$$

### Cross-Shard Ratio per group:
$$C_g = 1 - \frac{M_{g,\, \sigma(g)}}{\sum_{s} M_{g,s}}$$

### Reward:
$$R_t = 100(\text{CSR}^{before}_t - \text{CSR}^{after}_t) + 5(1 - \text{CSR}^{after}_t) - 2 \cdot \text{CoV}^2(\text{load})$$

### PPO-Clip Objective:
$$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right]$$

### GAE:
$$\hat{A}_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l \delta_{t+l},\quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

---

*Compiled from: `drl_agent/config.py`, `networks.py`, `ppo_agent.py`,*
*`state_extraction.py`, `shard_state.py`, `train.py`, `grpc_agent_server.py`*
*— SynapShard, 2026*
