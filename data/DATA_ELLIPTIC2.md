# Elliptic2 portability data

Source: Elliptic2, arXiv:2404.19109, KDD MLF Workshop 2024.
Official dataset link: `http://elliptic.co/elliptic2` (currently redirects).
Usable mirror used here: `https://hf-mirror.com/datasets/mendozzzz/elliptic2-data-set`.
License on mirror: `other`; raw data are not redistributed in the TIFS LaTeX package.

Lightweight files used (SHA256):

| file | bytes | SHA256 |
|---|---:|---|
| `nodes.csv` | 7,470,115 | `c39fe3ac90da31b0684ec2c55d52225aa41a8fa1edccff8aff5ae1fd8817de18` |
| `edges.csv` | 11,356,690 | `cd5706110242ddb5505074f65287c45f1ff7dbfb52a0ef1c2e6a45da569e3ad0` |
| `connected_components.csv` | 1,610,070 | `79511c49f76110d0feae7feda7e85279bc442efe31f5e7a9f53b2caf0019062b` |
| `elliptic2_subgraph_embeddings.npy` | 126,682,528 | `b9dd5187d019ccd97acce9f64571d58d1924f1a59d024ba9a42368d2d2c268ed` |
| `elliptic2_subgraph_labels.npy` | 487,368 | `8fa1ccc37ad8564997c55b00660660554853900e9cf4cf9d11d466fa4ae26b1c` |

The pooled embeddings come from the local cache
`D:/Financial Micro-Modelling Project/ccfa-financial-blockchain/data/elliptic2`,
which was produced from the released 43-dimensional background node features by
mean/max/std pooling within each labeled connected component. The 88+ GB background
graph is not used. Run `python download_elliptic2.py` to reconstruct the lightweight
input set and verify hashes.
