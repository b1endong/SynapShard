# leiden_grouping.py - Leiden community detection on transaction graph
# groups ethereum addresses into 256 communities for shard assignment

import json
import pickle
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import igraph as ig
import leidenalg

from .config import *

# load training data and build edge weights
edge_weight: dict[tuple[str, str], int] = defaultdict(int)
all_addresses: set[str] = set()

for path in sorted(TRAIN_DIR.glob("*.parquet")):
    table = pq.read_table(path, columns=["sender", "receiver"])
    senders   = table.column("sender").to_pylist()
    receivers = table.column("receiver").to_pylist()
    for s, r in zip(senders, receivers):
        if s == r:
            continue
        key = (min(s, r), max(s, r))
        edge_weight[key] += 1
        all_addresses.add(s)
        all_addresses.add(r)
    print(f"  {path.name}: {len(senders)} txs, "
          f"{len(all_addresses)} addresses, {len(edge_weight)} edges")

# build igraph
addr_list = sorted(all_addresses)
addr_to_idx = {a: i for i, a in enumerate(addr_list)}

edges  = []
weights = []
for (u, v), w in edge_weight.items():
    edges.append((addr_to_idx[u], addr_to_idx[v]))
    weights.append(w)

G_graph = ig.Graph(n=len(addr_list), edges=edges, directed=False)
G_graph.es["weight"] = weights
print(f"Graph: {G_graph.vcount():,} vertices, {G_graph.ecount():,} edges")

# run Leiden
partition = leidenalg.find_partition(
    G_graph,
    leidenalg.RBConfigurationVertexPartition,
    weights="weight",
    resolution_parameter=LEIDEN_RESOLUTION,
    n_iterations=LEIDEN_N_ITERATIONS,
    seed=42,
)
membership = partition.membership
n_communities = max(membership) + 1
print(f"Leiden found {n_communities} communities")

# merge small communities with greedy bin-packing (LPT)
size_map = Counter(membership)
sorted_communities = [c for c, _ in size_map.most_common()]

if n_communities > TARGET_NUM_GROUPS:
    print(f"  merging {n_communities} communities into {TARGET_NUM_GROUPS} groups...")

    bin_sizes = np.zeros(TARGET_NUM_GROUPS, dtype=np.int64)
    remap = {}

    for old_comm in sorted_communities:
        comm_size = size_map[old_comm]
        lightest_bin = int(np.argmin(bin_sizes))
        remap[old_comm] = lightest_bin
        bin_sizes[lightest_bin] += comm_size

    membership = [remap[m] for m in membership]
    n_communities = TARGET_NUM_GROUPS
    print(f"  max group: {np.max(bin_sizes):,}, min group: {np.min(bin_sizes):,}")
else:
    remap = {old: new for new, old in enumerate(sorted_communities)}
    membership = [remap[m] for m in membership]

# save community_map: address -> group_id
community_map: dict[str, int] = {
    addr_list[i]: membership[i]
    for i in range(len(addr_list))
}
with open(COMMUNITY_MAP_PATH, "wb") as f:
    pickle.dump(community_map, f)
print(f"saved community_map -> {COMMUNITY_MAP_PATH}")
print(f"  {len(community_map):,} addresses mapped to {n_communities} groups")

# group registry (tx_count per group, used for group_load)
group_tx_count: dict[int, int] = Counter(membership)
registry = {
    str(g): {
        "group_id": g,
        "tx_count": group_tx_count.get(g, 0),
        "address_count": sum(1 for m in membership if m == g),
    }
    for g in range(n_communities)
}
with open(GROUP_REGISTRY_PATH, "w") as f:
    json.dump(registry, f, indent=2)
print(f"saved group_registry -> {GROUP_REGISTRY_PATH}")