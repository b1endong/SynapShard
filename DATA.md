# Dataset

## Source

The experiments use Ethereum mainnet transaction data from the **XBlockETH** dataset:

> **XBlockETH**: [https://github.com/xblock-eth/XBlockETH](https://github.com/xblock-eth/XBlockETH)

We use blocks **15,000,000 – 15,999,999** (4 block ranges of 250K blocks each).

## Preprocessing

Raw transaction data is processed through Leiden community detection to group addresses into 256 communities. See `data/preprocessing/leiden_grouping.py`.

## Reproduction

1. Download raw Ethereum transaction data from XBlockETH
2. Place `.parquet` files in `data/raw_data/`
3. Run `python data/preprocessing/leiden_grouping.py`
