# Leiden community detection benchmark
# compares Prefix, Suffix, Louvain, Leiden partitioning methods

import json
import pickle
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import sys

# add project root to path for data module imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

from data.preprocessing.config import *

# override train dir to local splits
TRAIN_DIR_OVERRIDE = Path(__file__).resolve().parent.parent / "data" / "splits" / "train"

RESULTS_DIR = Path(__file__).resolve().parent / "figures" / "leiden"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_graph() -> tuple[ig.Graph, list[str]]:
    # build weighted undirected graph from training parquet files
    edge_weight: dict[tuple[str, str], int] = defaultdict(int)
    all_addresses: set[str] = set()

    for path in sorted(TRAIN_DIR_OVERRIDE.glob("*.parquet")):
        table = pq.read_table(path, columns=["sender", "receiver"])
        senders   = table.column("sender").to_pylist()
        receivers = table.column("receiver").to_pylist()
        for s, r in zip(senders, receivers):
            if s == r:
                continue
            key = (min(s, r), max(s, r))
            edge_weight[key] += 1
            all_addresses.add(s); all_addresses.add(r)

    addr_list   = sorted(all_addresses)
    addr_to_idx = {a: i for i, a in enumerate(addr_list)}

    edges, weights = [], []
    for (u, v), w in edge_weight.items():
        edges.append((addr_to_idx[u], addr_to_idx[v]))
        weights.append(w)

    G = ig.Graph(n=len(addr_list), edges=edges, directed=False)
    G.es["weight"] = weights
    print(f"Graph loaded: {G.vcount():,} vertices, {G.ecount():,} edges")
    return G, addr_list


def method_louvain(G: ig.Graph, addr_list: list[str]) -> list[int]:
    partition = G.community_multilevel(weights="weight")
    return partition.membership

def method_leiden(G: ig.Graph, addr_list: list[str]) -> list[int]:
    partition = leidenalg.find_partition(
        G, leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=LEIDEN_RESOLUTION,
        n_iterations=LEIDEN_N_ITERATIONS,
        seed=42,
    )
    return partition.membership

def method_prefix(G, addr_list, prefix_len=3):
    clean = [a.strip().lower().replace("0x","") for a in addr_list]
    unique = sorted({a[:prefix_len].ljust(prefix_len,'0') for a in clean})
    pid    = {p:i for i,p in enumerate(unique)}
    return [pid[a[:prefix_len].ljust(prefix_len,'0')] for a in clean]


def method_suffix(G: ig.Graph, addr_list: list[str], suffix_len: int = 3) -> list[int]:
    clean = [a.strip().lower().replace("0x", "") for a in addr_list]
    unique = sorted({a[-suffix_len:].rjust(suffix_len, '0') for a in clean})
    sid = {s: i for i, s in enumerate(unique)}
    return [sid[a[-suffix_len:].rjust(suffix_len, '0')] for a in clean]


def compute_modularity(G: ig.Graph, membership: list[int]) -> float:
    vc = ig.VertexClustering(G, membership=membership)
    return float(G.modularity(vc, weights="weight"))


def compute_weighted_intra_ratio(G: ig.Graph, membership: list[int]) -> float:
    # ratio of intra-group edge weight to total weight
    total_w = sum(G.es["weight"])
    if total_w == 0:
        return 0.0
    intra_w = sum(
        e["weight"] for e in G.es
        if membership[e.source] == membership[e.target]
    )
    return float(intra_w / total_w)


def compute_cross_shard_ratio(G: ig.Graph, membership: list[int]) -> float:
    # CSR = 1 - intra ratio
    return 1.0 - compute_weighted_intra_ratio(G, membership)


def _cap_graph_method(membership: list[int]) -> list[int]:
    # for Leiden/Louvain: merge small communities into last group
    size_map = Counter(membership)
    sorted_comm = [c for c, _ in size_map.most_common()]
    remap = {old: new for new, old in enumerate(sorted_comm)}
    membership = [remap[m] for m in membership]
    return [min(m, TARGET_NUM_GROUPS - 1) for m in membership]


def _cap_hash_method(membership: list[int]) -> list[int]:
    return [m % TARGET_NUM_GROUPS for m in membership]


def run_benchmark():
    G, addr_list = load_graph()

    metrics_fn = {
        "Q":      compute_modularity,
        "intra":  compute_weighted_intra_ratio,
        "csr":    compute_cross_shard_ratio,
    }

    method_configs = {
        "Prefix":  (method_prefix,  _cap_hash_method),
        "Suffix":  (method_suffix,  _cap_hash_method),
        "Louvain": (method_louvain, _cap_graph_method),
        "Leiden":  (method_leiden,  _cap_graph_method),
    }

    results = {}
    for name, (fn, cap_fn) in method_configs.items():
        print(f"\n-- Running {name} ...")
        raw_membership = fn(G, addr_list)
        membership     = cap_fn(raw_membership)

        Q      = compute_modularity(G, membership)
        intra  = compute_weighted_intra_ratio(G, membership)
        csr    = 1.0 - intra
        n_grp  = len(set(membership))

        results[name] = {"Q": Q, "intra": intra, "csr": csr, "n_groups": n_grp}
        print(f"   Groups={n_grp}  Q={Q:.4f}  Intra-ratio={intra:.4f}  CSR={csr:.4f}")

    plot_individual_benchmarks(results)

def plot_individual_benchmarks(results: dict):
    labels = list(results.keys())

    Q_vals   = np.array([np.nan_to_num(results[m]["Q"], nan=0.0) for m in labels])
    INTRA_vals   = np.array([np.nan_to_num(results[m]["intra"], nan=0.0) for m in labels])
    CSR_vals = np.array([np.nan_to_num(results[m]["csr"], nan=0.0) for m in labels])

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # larger font sizes for publication
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 14
    })

    print("\n-- Generating separate standalone plots --")

    # Plot 1: Modularity (Q)
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, Q_vals, color=colors)
    plt.axhline(0.6, color='black', linestyle='--', linewidth=1.2, alpha=0.7, label="Good Target (0.6)")

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

    plt.ylabel("Q score")
    plt.ylim(min(Q_vals.min() - 0.05, 0), max(Q_vals.max() * 1.15, 0.9))
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    path_q_png = RESULTS_DIR / "plot_modularity_Q.png"
    path_q_pdf = RESULTS_DIR / "plot_modularity_Q.pdf"
    plt.savefig(path_q_png)
    plt.savefig(path_q_pdf)
    plt.close()
    print(f" [OK] Saved: {path_q_png.name} and {path_q_pdf.name}")

    # Plot 2: intra-group ratio
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, INTRA_vals, color=colors)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (INTRA_vals.max() * 0.02), f'{yval:.4f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

    plt.ylabel("Intra-group Ratio")
    plt.ylim(0, max(INTRA_vals.max() * 1.15, 0.1))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    path_d_png = RESULTS_DIR / "plot_intra.png"
    path_d_pdf = RESULTS_DIR / "plot_intra.pdf"
    plt.savefig(path_d_png)
    plt.savefig(path_d_pdf)
    plt.close()
    print(f" [OK] Saved: {path_d_png.name} and {path_d_pdf.name}")

    # Plot 3: cross-shard ratio (CSR)
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, CSR_vals, color=colors)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.015, f'{yval:.2%}', ha='center', va='bottom', fontsize=16, fontweight='bold')

    plt.ylabel("CSR")
    plt.ylim(0, min(CSR_vals.max() * 1.15, 1.1))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    path_csr_png = RESULTS_DIR / "plot_cross_shard_ratio.png"
    path_csr_pdf = RESULTS_DIR / "plot_cross_shard_ratio.pdf"
    plt.savefig(path_csr_png)
    plt.savefig(path_csr_pdf)
    plt.close()
    print(f" [OK] Saved: {path_csr_png.name} and {path_csr_pdf.name}")

    print(f"\n All 3 publication-ready plots successfully exported to:\n {RESULTS_DIR.resolve()}")

if __name__ == "__main__":
    run_benchmark()