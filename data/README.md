# §6.2 · GSE3494 的 CUSP 实验

[real_experiment.py](real_experiment.py) 在与 SRSR、Vanilla 相同的 50 次训练集和测试集划分上运行 CUSP。每次划分使用 PPCA 和标准正态两种原生初始化。脚本生成论文表 5 和表 6 的 CUSP 统计量，可以独立运行，无需安装或导入 SRSR_GS。

## 运行

从 CSP_BFM 根目录执行。使用 Python 3.12 或更高版本。Linux GPU 环境可以沿用 §6.1 的依赖。

```bash
python -m pip install -r simulation_studies/requirements.txt
python -m pip install --no-deps -e .
python -c "import jax; print(jax.__version__, jax.devices())"
```

原始矩阵放在 `data/GSE3494/GSE3494-GPL96_series_matrix.txt.gz`，无需解压。该文件不进入 Git。换机器时请一并复制，或从 [NCBI GEO 下载 GPL96 Series Matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE3nnn/GSE3494/matrix/GSE3494-GPL96_series_matrix.txt.gz)。文件在其他位置时，可给以下命令加上 `--source PATH`。

先用以下命令检查数据和已有断点。该命令只读，不启动采样。

```bash
python data/real_experiment.py --check-only
```

短链测试使用第 1 次划分和两种初始化，每条链运行 200 轮，预热 40 轮，每 20 轮保留一次，共 8 个样本。可在 CPU 上运行，结果单独存放在 `data/results/gse3494_cusp_smoke/`，仅用于检查流程。

```bash
python data/real_experiment.py --smoke
```

正式实验使用以下命令。中断后重复相同命令即可续跑。

```bash
python data/real_experiment.py
```

每条正式链运行 40,000 轮，丢弃前 20,000 轮，保留第 20,020、20,040、…、40,000 轮，共 1,000 个样本。50 次划分一共运行 100 条链。正式实验默认要求 GPU。已有 SRSR、Vanilla 的 §6.2 计时使用 RTX 5090、JAX 0.12.2、NumPy 2.5.5。比较时间时建议匹配这个环境。

| 参数 | 用途 |
|---|---|
| `--max-splits N` | 只处理前 N 次划分，含已经完成的划分。链长不变。去掉此参数即可继续剩余划分 |
| `--results-dir PATH` | 指定持久化结果目录。短链和正式实验请用不同目录 |
| `--source PATH` | 指定原始 GPL96 压缩包 |
| `--allow-cpu` | 显式允许在 CPU 上运行正式长度的链 |

也可以设置 `CUSP_REAL_SOURCE`、`CUSP_REAL_RESULTS_DIR` 和 `CUSP_ALLOW_CPU=1`。

## 数据和初始化

[preprocess.py](preprocess.py) 对照 [splits.json](GSE3494/splits.json) 验证输入。基准取自 SRSR_GS 的 `data/results/gse3494_centered_50splits`，SRSR 与 Vanilla 两套正式记录中的划分、矩阵哈希和种子一致。

- 原始表达矩阵为 251 × 22,283。去掉 68 个 `AFFX-` 对照探针集。按 2025 至 2074 的种子逐次打乱样本，取前 200 个训练、后 51 个测试。
- 每次仅用训练集样本方差选取最高的 1,000 个探针集，方差相同时保持原始顺序。两组数据都减去训练均值，保留原始对数表达尺度，不除以标准差。
- 采样前始终核验原始矩阵和全部 50 对 float64 训练、测试矩阵的 SHA-256，任一不符即停止。即使只跑第一组，也会完成上述检查。
- CUSP 沿用 §6.1 的参数。固定 `H=50`、`alpha=5`、`a_theta=b_theta=2`、`theta_inf=0.002`、`a_sigma=1`、`b_sigma=0.3`。训练矩阵已中心化，直接传给 `GS_CSP`。采样使用 float32 和 JAX 的 `highest` 矩阵乘法精度。
- PPCA 使用 `initialization="ppca"`、`ppca_q=None`、`init_seed=2026`。CUSP 自动选取 `min(H-1, r-1)` 个初始主方向。这里所有训练矩阵的数值秩均为 199，故取 49 个方向。
- 标准正态使用 `initialization="official"`。初始载荷和得分独立抽取，噪声方差和列方差均为 1。每次划分沿用基准记录中的 `init_seed`。
- 两条链分别使用同一划分基准记录中的 `ppca` 和 `standard_normal` 采样种子。三组种子分别来自 `SeedSequence([2026, i, j])`，划分编号 `i` 从 1 开始，`j=0,1,2` 依次用于两条链的采样和标准正态初始化。跳过已完成的链不会改变后续种子。

## 断点与输出

正式结果默认写入 `data/results/gse3494_centered_50splits_cusp/`。同一目录同时只运行一个进程。

- `manifest.json` 记录数据、代码指纹、模型参数、链长和运行环境。续跑时核验这些信息和全部断点。
- 先跑 PPCA，将统计量和后验平均协方差的上三角暂存到 `split_001/cusp_pending.npz`。若第二条链中断，续跑时重跑第二条链。两条链都完成后计算 Dis，写入并校验 `split_001/cusp.json`，删除暂存文件。其余划分类似。
- 每次划分只长期保留 19 个统计量和核验信息。集齐所有划分后写入 `summary.json`，并打印表格。汇总文件单独缺失时，重复运行可从分组记录重建。

### 表 5

对 1,000 个 $\Sigma_s=B_s B_s^\top+\operatorname{diag}(\sigma_s^2)$ 样本，用 float64 分块计算协方差后验均值和单链 Geyer ESS。检查全部 500,500 个上三角元素（含对角线）的 ESS 有效。每条链记录最小值、25% 分位数、中位数、75% 分位数、最大值、均值和总体标准差（`ddof=0`）。两条链共 14 项。

### 表 6

对同一划分下两个后验均值 $A$ 和 $B$，计算一次 $\mathrm{Dis}=2\lVert A-B\rVert_F/(\lVert A\rVert_F+\lVert B\rVert_F)$。每条链另计两项。

- 留出损失为 $(\lVert\hat\Sigma\rVert_F^2-2\operatorname{tr}(\hat\Sigma S_{\rm test}))/1000$。只在此处按测试集自身的均值重新中心化，以 50 为分母计算测试协方差。损失可以为负。
- `sampling_sec` 统计全部 Gibbs 更新的同步执行时间，包含预热，排除初始化、编译、传回主机和统计诊断。

表 6 共 5 项。两张表中的每项都报告 50 次划分的均值和样本标准差（`ddof=1`），分别保存在 `table5_covariance_ess` 和 `table6_summary` 中。
