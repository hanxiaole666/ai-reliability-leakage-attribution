# 严格运行顺序（真实数据）

所有命令在 `ccfa_pipeline/` 下执行，解释器固定为 `C:/Users/apple/anaconda3/python.exe`。

**数据源隔离**：toy 验证结果在 `runs/`，真实 Elliptic 结果必须写入 `runs_elliptic/`（`--out runs_elliptic`），否则账本会因相同 `exp_id/seed` 误跳过真实实验。

```bash
# 0. 数据：有文件则跳过；无文件则匿名 Kaggle → 凭据 → HF 镜像
C:/Users/apple/anaconda3/python.exe download_data.py --out data

# 1. E0 数据审计：节点/边/时间步/标签计数/未来边计数
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite E0 --data-mode elliptic --device cuda --out runs_elliptic

# 2. 真实数据 3-epoch 先导：确认 loader、CUDA、时长
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite E1 --data-mode elliptic --device cuda --seeds 0 --epochs 3 --n-boot 200 --out runs_elliptic

# 3. 正式主矩阵（本机实际执行：5 种子、最多 10 epoch、patience 5）
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite full --data-mode elliptic --device cuda --seeds 0 1 2 3 4 --epochs 10 --n-boot 2000 --out runs_elliptic --force

# 3b. 预注册目标（10 种子、30 epoch），需要更长算力预算
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite full --data-mode elliptic --device cuda --seeds 0 1 2 3 4 5 6 7 8 9 --n-boot 10000 --out runs_elliptic --force

# 4. 增补矩阵（5 种子）
C:/Users/apple/anaconda3/python.exe run_experiments.py --suite extra --data-mode elliptic --device cuda --seeds 0 1 2 3 4 --n-boot 10000 --out runs_elliptic

# 5. 机器填充论文 + 一致性门控
C:/Users/apple/anaconda3/python.exe fill_manuscript.py --runs runs_elliptic
C:/Users/apple/anaconda3/python.exe verify_consistency.py --runs runs_elliptic
```

断点续跑：任一命令中断后重跑同一命令即可；已完成的 `(exp_id, seed)` 自动跳过。
强制重算：加 `--force`。

注意：步骤 3 的计算量最大。若单 epoch 实测超过 30 s，应先把 `--epochs` 降到可承受值并在论文 Methods 中如实报告，而不是沿用 toy 阶段的估算。
