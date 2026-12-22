# 可断点续跑的链上 AML 实验管线

## 1. 一键命令（本机 Anaconda Python）

```bash
cd "D:/Financial Micro-Modelling Project/GraphSAGE-Out-of-hours-verification/ccfa_pipeline"

# 数据：有数据直接校验并跳过；无数据自动从 Kaggle REST API 下载；下载失败自动降级 toy
C:/Users/apple/anaconda3/python.exe download_data.py --out data

# 六项泄漏断言单测
C:/Users/apple/anaconda3/python.exe -m pytest tests/test_leakage.py -q

# 快速冒烟（toy，3 epoch）
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite smoke --data-mode auto --device cuda --seeds 0 1

# 完整增补实验矩阵；随时 Ctrl+C，之后同一条命令继续即可（已完成的 exp_id/seed 自动跳过）
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite full --data-mode auto --device cuda --seeds 0 1 2 3 4 5 6 --smoke --n-boot 2000

# 第二轮增补实验 E6-E11：特征来源审计、消融、反事实、显著性、复现性、图统计基线
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite extra --data-mode auto --device cuda --seeds 0 1 2 --smoke --n-boot 2000

# 拿到真实 Elliptic 数据后的正式运行（30 epoch、10000 次 block bootstrap）
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite full --data-mode elliptic --device cuda --seeds 0 1 2 3 4 5 6 7 8 9 --n-boot 10000 --out runs_elliptic
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite extra --data-mode elliptic --device cuda --seeds 0 1 2 3 4 --n-boot 10000 --out runs_elliptic

# 机器填充论文占位符 + 一致性门控（不通过则不能投稿）
C:/Users/apple/anaconda3/python.exe fill_manuscript.py --runs runs_elliptic
C:/Users/apple/anaconda3/python.exe verify_consistency.py --runs runs_elliptic
```

Windows 可直接双击/运行 `run.bat`。

**注意**：toy 验证结果在 `runs/`，真实 Elliptic 结果在 `runs_elliptic/`（通过 `--out` 指定）。两者必须分开，否则相同 `exp_id/seed` 会被误判为已完成。

## 2. 数据下载：命令与降级逻辑

| 情形                      | 行为                                                                                           |
| ----------------------- | -------------------------------------------------------------------------------------------- |
| `data/` 下三个 CSV 均已存在且非空 | 打印 `DATA_PRESENT: skip download`，刷新 `manifest.json`（SHA256），继续训练                             |
| 文件缺失，且配置了 Kaggle 凭据     | 调用 Kaggle 数据集 REST 端点下载 zip、解压、统一文件名、写 manifest                                              |
| 文件缺失且无凭据                | 打印 `NO_KAGGLE_CREDENTIALS` 与手动下载网址，`--data-mode auto` 自动降级 toy，`--data-mode elliptic` 直接报错退出 |

凭据二选一：

```bash
# A. 环境变量
export KAGGLE_USERNAME=your_name
export KAGGLE_KEY=your_key

# B. ~/.kaggle/kaggle.json
{"username":"your_name","key":"your_key"}
```

手动下载：<https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>
把 `elliptic_txs_features.csv`、`elliptic_txs_classes.csv`、`elliptic_txs_edgelist.csv` 放入 `data/` 后重跑任意命令即可自动跳过下载。

**注意**：公开 Elliptic 的特征文件**没有表头**，标签是字符串 `"1"/"2"/"unknown"`。本管线的 loader 已按此实现；原始数据不入库，只存哈希与许可文件。

## 3. 断点续跑机制

- `runs/ledger.jsonl`：append-only 事件账本，记录 start / result / error，带时间戳。
- `runs/ledger.log`：人类可读的时间戳日志，永不清空。
- `runs/<exp_id>/seed_<s>.json`：单个实验单元的最终结果，先写 `.tmp` 再 `os.replace` 原子落盘。
- 只有 `completed=true` 且含 `test_raw_pr_auc` 的结果才算完成；进程被关闭时未完成的单元下次自动重跑。
- `--force` 可强制重算全部单元；否则一律跳过已完成单元。
- 每单位元绑定 `config + seed + data_sha256 + git/git commit（若可用）`。

## 4. 目录说明

| 路径                                                                    | 内容                                                             |
| --------------------------------------------------------------------- | -------------------------------------------------------------- |
| `src/data.py`                                                         | 真实 Elliptic / toy 加载、规范 txId→index、时间切分、特征分组、审计                |
| `src/models.py`                                                       | SAGE / GCN / GAT / MLP / RAC-SAGE（冗余感知门 + 去协方差正则）              |
| `src/engine.py`                                                       | 纯 scipy CSR 多跳采样器（无需 pyg-lib）、训练、基线、实验矩阵、账本、续跑                 |
| `src/evaluate.py`                                                     | PR-AUC/ROC-AUC/P@K/ECE/Brier、Platt/isotonic、按时间步分块配对 bootstrap |
| `download_data.py`                                                    | **Kaggle 匿名下载优先** → 凭据 → HF 镜像；有数据跳过；manifest / 降级             |
| `run_experiments.py`                                                  | CLI：`smoke, E0-E5, full`                                       |
| `tests/test_leakage.py`                                               | 六项泄漏断言 + 续跑测试                                                  |
| `configs/experiment_matrix.yaml`                                      | 预注册实验矩阵                                                        |
| `requirements.lock.txt`                                               | 本机实测锁定版本                                                       |
| `src/evaluate.py`                                                     | PR-AUC 等指标、Platt/isotonic、分块 bootstrap、Wilcoxon/McNemar/Holm   |
| `manuscript/draft_v0.1.md`                                            | 英文论文初稿（结果位为占位符，禁止直接提交）                                         |
| `PREREGISTRATION.md` / `ETHICS.md` / `MODEL_CARD.md` / `CITATION.cff` | 预注册、伦理、模型卡、引用元数据                                               |
| `runs/`                                                               | 账本、逐单元结果、`summary.csv` 及 7 份 `analysis_*.csv`                  |

## 5. 本机实测中修复的关键问题

1. **PyG `NeighborLoader` 缺少 `pyg-lib`/`torch-sparse`** → 用 scipy CSR + numpy 实现 `SimpleNeighborLoader`，保持 `n_id/batch_size/edge_index` 契约，去除可选依赖。
2. **CUDA 索引越界** → PyG 卷积需要 `x[batch.n_id]`（全部采样节点），不是只取 seed 节点；已修正训练与推理路径。
3. **CPU 张量被 CUDA 索引** → `batch.to(device)` 只迁移 `edge_index`，`n_id` 保留 CPU。
4. **优化器跨种子污染** → 每次训练在函数内新建 Adam。
5. **sklearn 概率被二次 sigmoid** → 树模型直接用 `predict_proba`，只把 logit 形式留给 Platt。
6. **实验 ID 冲突导致不同模型互相跳过** → smoke 的 exp_id 加入模型名。
7. **无表头 CSV / 字符串标签 / 节点索引错位 / 2-logit 配 BCE** → 在 `src/data.py` 与 `src/models.py` 中全部修正。
8. **PyG LSTM 聚合器要求 `edge_index` 按目标节点排序** → 采样器输出前稳定排序。
9. **空邻域时 LSTM 聚合器报 `Expected sequence length > 0`** → `SAGEConv` 空边回退到 `lin_l` 自变换。
10. **`SAGEConv` 无 `bias` 属性** → 偏置实际在 `lin_l.bias`，回退路径直接使用 `lin_l`。
11. **E6/E9 分析型套件未注册** → `build_specs` 支持空 cell 的分析套件。
12. **特征来源分析把前向特征误取成前半段** → 第二组特征使用 `AGG_DIM//2` 偏移。

## 6. 结果解读边界

`runs/` 中数据来自**合成 toy 图**（含刻意构造的前向聚合特征泄漏），3 epoch，仅用于验证管线、统计与续跑正确性。**这些数字不能写进论文**。

真实 Elliptic 数据已下载并审计，结果写入 `runs_elliptic/`（用 `--out` 隔离）。本机实际执行预算为 5 种子、最多 10 epoch、patience 5；预注册目标 10 种子 / 30 epoch 需要更长算力。全邻域（`--full-batch`）训练在对称边协议上会 OOM，且短训练下效果差，因此主结果保留采样聚合。

原始 CSV、派生的地址簇信息不得进入开源仓库；只提交代码、配置、哈希与许可存档。伦理边界见主方案文档的 Broader Impact 一节。
