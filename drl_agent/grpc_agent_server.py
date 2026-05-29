# grpc_agent_server.py - serves frozen PPO policy for BlockEmulator

import argparse
import logging
import sys
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np
import torch

DRL_AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT  = DRL_AGENT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DRL_AGENT_DIR))

try:
    from drl_agent.config import (
        NUM_SHARDS, NUM_GROUPS, DIM_STATE, NUM_ACTIONS,
        OVERLOAD_FACTOR, ACTIONS_PER_STEP, K_HISTORY,
    )
    from drl_agent.networks import ActorNetwork
    from drl_agent.state_extraction import compute_shard_csr
except ImportError:
    from config import (
        NUM_SHARDS, NUM_GROUPS, DIM_STATE, NUM_ACTIONS,
        OVERLOAD_FACTOR, ACTIONS_PER_STEP, K_HISTORY,
    )
    from networks import ActorNetwork
    from state_extraction import compute_shard_csr

import shard_optimizer_pb2 as pb
import shard_optimizer_pb2_grpc as pb_grpc

logging.basicConfig(level=logging.INFO, format="%(asctime)s [Agent] %(message)s")
logger = logging.getLogger(__name__)


class ShardOptimizerServicer(pb_grpc.ShardOptimizerServicer):

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        self.actor = ActorNetwork(DIM_STATE, NUM_ACTIONS).to(self.device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        if "actor" in ckpt:
            self.actor.load_state_dict(ckpt["actor"])
        elif "actor_state_dict" in ckpt:
            self.actor.load_state_dict(ckpt["actor_state_dict"])
        else:
            self.actor.load_state_dict(ckpt)

        self.actor.eval()
        logger.info("loaded actor from %s (%d params)",
                     checkpoint_path, sum(p.numel() for p in self.actor.parameters()))

        self.group_to_shard = np.arange(NUM_GROUPS) % NUM_SHARDS

    def Ping(self, request, context):
        return pb.PingReply(status="ok")

    def OptimizeTopology(self, request, context):
        logger.info("OptimizeTopology called (epoch=%d)", request.epoch)

        S = int(request.num_shards)
        G = int(request.num_groups)

        interaction = np.array(request.interaction_matrix, dtype=np.float32).reshape(G, S)
        group_load = np.array(request.group_load, dtype=np.float32)
        current_assignment = np.array(request.current_assignment, dtype=np.int64)
        self.group_to_shard = current_assignment.copy()

        # build observation
        row_sums = interaction.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        M_norm = (interaction / row_sums).flatten()

        total_load = group_load.sum()
        L = group_load / max(total_load, 1)

        # per-group CSR
        C = np.zeros(G, dtype=np.float32)
        for g in range(G):
            home_shard = current_assignment[g]
            home_count = interaction[g, home_shard]
            total_g = interaction[g].sum()
            if total_g > 0:
                C[g] = 1.0 - home_count / total_g

        current_csr = self._compute_csr(interaction, current_assignment, S)

        # history
        shard_csr_hist = np.array(request.shard_csr_history, dtype=np.float32) \
            if len(request.shard_csr_history) == S * K_HISTORY \
            else np.zeros(S * K_HISTORY, dtype=np.float32)
        global_csr_hist = np.array(request.global_csr_history, dtype=np.float32) \
            if len(request.global_csr_history) == K_HISTORY \
            else np.zeros(K_HISTORY, dtype=np.float32)

        obs = np.concatenate([M_norm, L, C, shard_csr_hist, global_csr_hist])

        # pad or trim to match expected dim
        if len(obs) < DIM_STATE:
            obs = np.pad(obs, (0, DIM_STATE - len(obs)))
        elif len(obs) > DIM_STATE:
            obs = obs[:DIM_STATE]

        # action mask
        action_mask = self._build_action_mask(current_assignment, group_load, S)

        # inference loop
        migrations = []
        for step in range(ACTIONS_PER_STEP):
            action_mask = self._build_action_mask(self.group_to_shard, group_load, S)
            if action_mask.sum() <= 1:
                break

            state_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            mask_t = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)

            with torch.no_grad():
                dist = self.actor(state_t, mask_t)
                action = dist.sample().item()

            if action < G * S:
                group_id = action // S
                new_shard = action % S
                old_shard = int(self.group_to_shard[group_id])
                if new_shard != old_shard:
                    migrations.append(pb.Migration(
                        group_id=group_id, from_shard=old_shard, to_shard=new_shard,
                    ))
                    self.group_to_shard[group_id] = new_shard
                    logger.info("  migrate group %d: shard %d -> %d", group_id, old_shard, new_shard)
                else:
                    break
            else:
                break

        predicted_csr = self._compute_csr(interaction, self.group_to_shard, S)
        logger.info("%d migration(s), predicted_csr=%.4f (delta=%.4f)",
                     len(migrations), predicted_csr, current_csr - predicted_csr)

        return pb.MigrationPlan(migrations=migrations, predicted_csr=predicted_csr)

    def _build_action_mask(self, assignment, group_load, S):
        G = len(assignment)
        mask = np.ones(NUM_ACTIONS, dtype=np.float32)

        total_load = group_load.sum()
        if total_load > 0:
            normalized_load = group_load / total_load
        else:
            normalized_load = np.ones(G, dtype=np.float32) / G

        shard_load = np.zeros(S, dtype=np.float32)
        for g in range(G):
            shard_load[assignment[g]] += normalized_load[g]
        avg_load = shard_load.mean()
        overload_threshold = avg_load * OVERLOAD_FACTOR

        for g in range(G):
            for s in range(S):
                idx = g * S + s
                if s == assignment[g]:
                    mask[idx] = 0.0
                elif shard_load[s] > overload_threshold:
                    mask[idx] = 0.0

        mask[-1] = 1.0
        if mask.sum() < 1.0:
            mask[-1] = 1.0
        return mask

    def _compute_csr(self, interaction, assignment, S):
        cross = 0.0
        total = 0.0
        G = len(assignment)
        for g in range(G):
            for s in range(S):
                count = interaction[g, s]
                total += count
                if s != assignment[g]:
                    cross += count
        return cross / max(total, 1)


def serve(checkpoint: str, port: int = 50051):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    servicer = ShardOptimizerServicer(checkpoint)
    pb_grpc.add_ShardOptimizerServicer_to_server(servicer, server)
    server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    logger.info("gRPC server listening on 0.0.0.0:%d", port)
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SynapShard gRPC inference server")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    serve(args.checkpoint, args.port)
