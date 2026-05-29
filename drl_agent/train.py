# train.py - PPO training loop for SynapShard
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from drl_agent.ppo_agent import PPOAgent, PPOConfig
from drl_agent.state_extraction import compute_shard_csr, extract_epoch_state
from drl_agent.config import (
    G, NUM_SHARDS, K_HISTORY, DIM_STATE, NUM_ACTIONS,
    ACTIONS_PER_STEP, COOLDOWN_STEPS, OVERLOAD_FACTOR,
    VAL_EVERY_STEPS, PATIENCE,
    TRAIN_EPOCHS_DIR, VAL_EPOCHS_DIR, CHECKPOINT_DIR,
)
from drl_agent.shard_state import ShardStateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    log.info("seed set to %d", seed)


def _list_epoch_files(directory: str) -> list[str]:
    return sorted(str(p) for p in Path(directory).glob("epoch_*.parquet"))

def _load_epoch(path: str) -> np.ndarray:
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["sender_group", "receiver_group"])
    return np.column_stack(
        [table.column("sender_group").to_numpy(),
         table.column("receiver_group").to_numpy()]
    ).astype(np.int64)


def _load_group_load(registry_path: str | None = None) -> np.ndarray:
    if registry_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        registry_path = os.path.join(base_dir, "data", "grouped", "group_registry.json")
    with open(registry_path, "r") as f:
        registry = json.load(f)
    counts = []
    for g in range(G):
        if str(g) in registry:
            counts.append(registry[str(g)]["tx_count"])
        else:
            counts.append(1.0)
    counts = np.array(counts, dtype=np.float32)
    total = counts.sum()
    return (counts / total).astype(np.float32)


# action masking
def build_action_mask(
    group_to_shard: np.ndarray,
    shard_load: np.ndarray,
    cooldown_timers: np.ndarray,
) -> np.ndarray:
    # 1 = valid, 0 = invalid
    mask = np.ones(NUM_ACTIONS, dtype=np.float32)
    avg_load = shard_load.mean()
    overload_threshold = OVERLOAD_FACTOR * avg_load

    for g in range(G):
        current_shard = group_to_shard[g]
        in_cooldown = cooldown_timers[g] > 0

        for s in range(NUM_SHARDS):
            idx = g * NUM_SHARDS + s
            if s == current_shard:
                mask[idx] = 0.0
            elif in_cooldown:
                mask[idx] = 0.0
            elif shard_load[s] > overload_threshold:
                mask[idx] = 0.0

    # no-op always valid
    mask[-1] = 1.0
    return mask


def decode_action(action: int) -> tuple[int, int] | None:
    if action == G * NUM_SHARDS:
        return None
    group_id = action // NUM_SHARDS
    target_shard = action % NUM_SHARDS
    return group_id, target_shard


def compute_reward(
    csr_before: float,
    csr_after: float,
    shard_load: np.ndarray,
) -> float:
    # R = delta_csr * 100 + level_bonus - load_penalty
    delta_csr = (csr_before - csr_after) * 100.0
    level_bonus = (1.0 - csr_after) * 5.0
    cov = shard_load.std() / (shard_load.mean() + 1e-8)
    balance_penalty = cov ** 2 * 2.0
    return delta_csr + level_bonus - balance_penalty

def compute_shard_load(
    epoch_txs: np.ndarray,
    group_to_shard: np.ndarray,
) -> np.ndarray:
    load = np.zeros(NUM_SHARDS, dtype=np.float32)
    for sg, rg in epoch_txs:
        load[group_to_shard[sg]] += 1
        load[group_to_shard[rg]] += 1
    return load


def validate(
    agent: PPOAgent,
    val_files: list[str],
    group_load: np.ndarray,
) -> float:
    # greedy evaluation on validation set
    agent.eval_mode()

    group_to_shard = np.random.randint(0, NUM_SHARDS, size=G, dtype=np.int32)
    history_local = np.zeros((NUM_SHARDS, K_HISTORY), dtype=np.float32)
    history_global = np.zeros(K_HISTORY, dtype=np.float32)
    cooldown_timers = np.zeros(G, dtype=np.int32)

    csr_values: list[float] = []

    for path in val_files:
        epoch_txs = _load_epoch(path)
        state = extract_epoch_state(
            epoch_txs, group_to_shard, group_load,
            NUM_SHARDS, G, history_local, history_global,
        )
        shard_load = compute_shard_load(epoch_txs, group_to_shard)
        mask = build_action_mask(group_to_shard, shard_load, cooldown_timers)

        s_t = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
        m_t = torch.tensor(mask, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.no_grad():
            dist = agent.actor(s_t, m_t)
            action = dist.probs.argmax(dim=-1).item()

        result = decode_action(action)
        if result is not None:
            gid, target = result
            group_to_shard[gid] = target
            cooldown_timers[gid] = COOLDOWN_STEPS

        cooldown_timers = np.maximum(cooldown_timers - 1, 0)

        per_shard_csr, global_csr = compute_shard_csr(epoch_txs, group_to_shard, NUM_SHARDS)
        csr_values.append(global_csr)

        # update history
        history_local = np.roll(history_local, -1, axis=1)
        history_local[:, -1] = per_shard_csr
        history_global = np.roll(history_global, -1)
        history_global[-1] = global_csr

    agent.train_mode()
    return float(np.mean(csr_values))


def train(run_name: str, steps: int, batch_size: int, val_steps: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("device: %s", device)

    cfg = PPOAgent
    cfg = PPOConfig(n_steps=steps, batch_size=batch_size)
    agent = PPOAgent(DIM_STATE, NUM_ACTIONS, cfg, device)

    train_files = _list_epoch_files(TRAIN_EPOCHS_DIR)
    val_files = _list_epoch_files(VAL_EPOCHS_DIR)
    log.info("train epochs: %d | val epochs: %d", len(train_files), len(val_files))

    group_load = _load_group_load()

    base_dir = Path(__file__).parent.parent
    shard_mgr = ShardStateManager(
        community_map_path = str(base_dir / "data/grouped/community_map.pkl"),
        shard_state_path   = str(base_dir / "data/grouped/shard_state.json"),
        num_groups         = G,
        num_shards         = NUM_SHARDS,
    )

    history_local = np.zeros((NUM_SHARDS, K_HISTORY), dtype=np.float32)
    history_global = np.zeros(K_HISTORY, dtype=np.float32)
    cooldown_timers = np.zeros(G, dtype=np.int32)

    # checkpointing
    current_run_dir = os.path.join(CHECKPOINT_DIR, run_name)
    os.makedirs(current_run_dir, exist_ok=True)
    best_val_csr = float("inf")
    patience_counter = 0

    # save experiment config
    config_snapshot = {
        "run_name": run_name, "n_steps": steps, "batch_size": batch_size,
        "val_steps": val_steps,
        "G": G, "NUM_SHARDS": NUM_SHARDS, "K_HISTORY": K_HISTORY,
        "ACTIONS_PER_STEP": ACTIONS_PER_STEP,
        "device": str(device),
    }
    with open(os.path.join(current_run_dir, "config.json"), "w") as f:
        json.dump(config_snapshot, f, indent=2)

    total_steps = 0
    epoch_idx = 0
    next_val_at = val_steps
    t_start = time.time()
    log.info("starting training...")

    while True:
        path = train_files[epoch_idx % len(train_files)]
        epoch_txs = _load_epoch(path)

        state = extract_epoch_state(
            epoch_txs, shard_mgr.group_to_shard, group_load,
            NUM_SHARDS, G, history_local, history_global,
        )

        # CSR before actions (measured on next epoch)
        next_path = train_files[(epoch_idx + 1) % len(train_files)]
        next_epoch_txs = _load_epoch(next_path)
        _, csr_before = compute_shard_csr(next_epoch_txs, shard_mgr.group_to_shard, NUM_SHARDS)

        # multi-action: up to K migrations per step
        actions_taken = []
        log_probs_taken = []
        values_taken = []
        num_migrations = 0
        first_mask = None

        for _k in range(ACTIONS_PER_STEP):
            shard_load = compute_shard_load(epoch_txs, shard_mgr.group_to_shard)
            mask = build_action_mask(shard_mgr.group_to_shard, shard_load, cooldown_timers)
            if first_mask is None:
                first_mask = mask
            action, lp, value_est = agent.select_action(state, mask)
            actions_taken.append(action)
            log_probs_taken.append(lp)
            values_taken.append(value_est)

            result = decode_action(action)
            if result is not None:
                gid, target = result
                shard_mgr.migrate(gid, target)
                cooldown_timers[gid] = COOLDOWN_STEPS
                num_migrations += 1
            else:
                break

        # use first action's values for PPO buffer
        action = actions_taken[0]
        log_prob = log_probs_taken[0]
        value = values_taken[0]

        cooldown_timers = np.maximum(cooldown_timers - 1, 0)

        # reward: CSR change on next epoch after migrations
        per_shard_csr, csr_after = compute_shard_csr(
            next_epoch_txs, shard_mgr.group_to_shard, NUM_SHARDS
        )
        shard_load_after = compute_shard_load(next_epoch_txs, shard_mgr.group_to_shard)
        reward = compute_reward(csr_before, csr_after, shard_load_after)

        history_local = np.roll(history_local, -1, axis=1)
        history_local[:, -1] = per_shard_csr
        history_global = np.roll(history_global, -1)
        history_global[-1] = csr_after

        done = False
        agent.buffer.add(state, action, reward, done, log_prob, value, first_mask)
        total_steps += 1
        epoch_idx += 1

        # PPO update
        if agent.buffer.full:
            metrics = agent.update()
            elapsed = time.time() - t_start
            log.info(
                "step %7d | actor %.4f | critic %.4f | ent %.4f | csr %.4f | mig %d | R %+.4f | %.0fs",
                total_steps, metrics["actor_loss"], metrics["critic_loss"],
                metrics["entropy"], csr_after, num_migrations, reward, elapsed,
            )

        # validation
        if total_steps >= next_val_at:
            next_val_at += val_steps
            log.info("--- validation at step %d ---", total_steps)
            avg_val_csr = validate(agent, val_files, group_load)
            log.info("val avg CSR = %.6f (best = %.6f)", avg_val_csr, best_val_csr)

            if avg_val_csr < best_val_csr:
                best_val_csr = avg_val_csr
                patience_counter = 0
                ckpt_path = os.path.join(current_run_dir, "best_model.pt")
                agent.save(ckpt_path)
                shard_mgr.save()
                log.info("new best model saved -> %s", ckpt_path)
            else:
                patience_counter += 1
                log.info("no improvement (%d / %d)", patience_counter, PATIENCE)
                if patience_counter >= PATIENCE:
                    log.info("early stopping at step %d", total_steps)
                    break

        # soft reset at epoch cycle boundary
        if epoch_idx > 0 and epoch_idx % len(train_files) == 0:
            n_perturb = max(1, G // 20)
            perturb_ids = np.random.choice(G, size=n_perturb, replace=False)
            random_shards = np.random.randint(0, NUM_SHARDS, size=n_perturb)
            for gid, target_shard in zip(perturb_ids, random_shards):
                shard_mgr.migrate(gid, target_shard)
            cooldown_timers[perturb_ids] = COOLDOWN_STEPS
            log.info("soft reset: perturbed %d groups", n_perturb)

    final_path = os.path.join(current_run_dir, "final_model.pt")
    agent.save(final_path)
    log.info("training complete. best val CSR: %.6f", best_val_csr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO shard optimizer")
    parser.add_argument("--run-name", type=str, default="default")
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-steps", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    train(run_name=args.run_name, steps=args.steps, batch_size=args.batch_size, val_steps=args.val_steps)
