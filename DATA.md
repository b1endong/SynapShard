# Dataset

## Source

The experiments use Ethereum mainnet transaction data from the **XBlockETH** dataset:

> **XBlockETH**: [https://github.com/tczpl/XBlock-ETH](https://github.com/tczpl/XBlock-ETH)

We use **60M transactions** for training and benchmarking (4 block ranges of 250K blocks each).

## Preprocessing

Raw transaction data is processed through Leiden community detection to group addresses into 256 communities. See `data/preprocessing/leiden_grouping.py`.
