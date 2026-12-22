# Data licence and provenance note

## Primary source (authoritative)

- Dataset: Elliptic Data Set, Kaggle `ellipticco/elliptic-data-set`
- URL: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- Publisher: Elliptic
- Licence reported by Kaggle API: **CC BY-NC-ND 4.0**
- Required citation: Weber M., Domeniconi G., Chen J., Weidele D. K. I., Bellei C., Robinson T., Leiserson C. E. *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD '19 Workshop on Anomaly Detection in Finance, 2019. arXiv:1908.02591.

The machine-readable Kaggle metadata response is archived as `kaggle_dataset_metadata.json`.

## Fallback mirror (engineering only)

- URL: https://hf-mirror.com/datasets/yhoma/elliptic-bitcoin-dataset
- Dataset card declares `license: mit`; archived as `hf_mirror_dataset_card.md`.
- The card conflicts with the authoritative Kaggle licence. **The original CC BY-NC-ND 4.0 terms are treated as binding.** The mirror is used only as a download transport, never as a licence argument.

## Redistribution policy

Raw CSV files are **not** committed to the repository. Only code, configuration, SHA256 manifests, aggregate statistics and licence records are released. Any public release must keep this note and the Kaggle citation.

## Second dataset (pending)

- Elliptic++: `https://github.com/git-disl/EllipticPlusPlus`, KDD'23 paper DOI `10.1145/3580305.3599803`. The repository does not state a clear redistribution licence; authors ask to be notified by email (`yelmougy3@gatech.edu`) when the dataset is used. A public HF mirror exists (`AI4FinTech/ellipticpp`, `license: unknown`). Until the licence is confirmed, only derived aggregate statistics may be reported and no raw address-level CSV may be redistributed.
