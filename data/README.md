# §6.2 · TCGA-PANCAN 的 CUSP 实验

[real_experiment.py](real_experiment.py) 在与 SRSR 和 Vanilla 相同的 50 次划分上运行 CUSP。每次划分分别从 PPCA 和标准正态初值出发，正式实验共 100 条链。脚本生成论文表 5 和表 6 的 CUSP 统计量，无需安装 SRSR_GS。

## 准备数据

数据来自 Fiorini（2016）的 [UCI Gene Expression Cancer RNA-Seq](https://archive.ics.uci.edu/dataset/401/gene%2Bexpression%2Bcancer%2Brna%2Bseq)（[DOI](https://doi.org/10.24432/C5R88H)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。将原始压缩包放在 `data/TCGA-PANCAN/TCGA-PANCAN-HiSeq-801x20531.tar.gz`，无需解压。如果从 UCI 网页下载 ZIP，只解开外层 ZIP。已有同一压缩包时，也可直接用 `--source PATH` 指定位置。

脚本直接读取包内的 `data.csv` 和 `labels.csv`。五种癌症的 801 个样本合并使用，标签只用于核查。原始压缩包不进入 Git。下载地址、数据核查记录和 SHA-256 见 [QC.md](TCGA-PANCAN/QC.md)。

## 运行

从 CSP_BFM 根目录执行，使用 Python 3.12 或更高版本。Linux GPU 环境可沿用 §6.1 的依赖。

```bash
python -m pip install -r simulation_studies/requirements.txt
python -m pip install --no-deps -e .
```

先核对数据和已有断点。这一步只读，不启动采样。

```bash
python data/real_experiment.py --check-only
```

短链测试只拟合第 1 次划分，允许使用 CPU。两种初值各运行 200 轮，丢弃前 100 轮，之后每 10 轮保留一次，每条链共 10 个样本。结果写入 `data/results/tcga_pancan_cusp_smoke_v1/`，仅用于检查流程。

```bash
python data/real_experiment.py --smoke
```

正式实验默认要求 GPU。第一条命令可先按正式链长完成第 1 次划分，第二条命令运行或续跑全部 50 次划分。也可直接执行第二条。

```bash
python data/real_experiment.py --max-splits 1
python data/real_experiment.py
```

| 参数 | 用途 |
|---|---|
| `--max-splits N` | 处理前 N 次划分，包含已完成的划分，链长不变 |
| `--source PATH` | 指定原始 UCI 压缩包，也可设置 `CUSP_REAL_SOURCE` |
| `--results-dir PATH` | 指定结果目录，也可设置 `CUSP_REAL_RESULTS_DIR`。短链与正式实验请用不同目录 |
| `--allow-cpu` | 允许在 CPU 上运行正式长度的链，也可设置 `CUSP_ALLOW_CPU=1` |

## 数据划分与采样设置

[preprocess.py](preprocess.py) 在采样前核验原始输入，按 [splits.json](TCGA-PANCAN/splits.json) 核对全部 50 次划分的训练行、测试行、基因列及 100 个中心化矩阵的 SHA-256。使用 `--smoke` 或 `--max-splits` 时也执行全部核验。

- 第 1 至 50 次划分依次使用种子 2025 至 2074。每次随机排列全部样本，取前 400 个训练，余下 401 个测试。
- 仅用训练集样本方差从 20,531 个基因中选取前 2,000 个，并列时保持原始列序。两组数据均从 UCI 发布的表达值中减去训练均值，不除以标准差。
- 将已中心化的训练矩阵直接传给 [GS_CSP](../CSP_JAX/GS_CSP.py)。固定 `H=50`、`alpha=5`、`a_theta=b_theta=2`、`a_sigma=1`、`b_sigma=0.3`。按 §6.2 取尖峰方差 $\theta_\infty=0.00199$，低于 $b_\theta/(a_\theta+p/2)=1/501$。
- 每条正式链运行 20,000 轮，丢弃前 10,000 轮，每 10 轮保留一次，从第 10,010 轮到第 20,000 轮共 1,000 个样本。预处理和诊断用 float64，采样用 float32，JAX 矩阵乘法精度设为 `highest`。

两条链使用 CUSP 原生初始化。PPCA 取 `initialization="ppca"`、`ppca_q=None`、`init_seed=2026`。设训练矩阵的数值秩为 $r$，初始主方向数为 $\min(H-1,r-1)$。标准正态取 `initialization="official"`，载荷和因子得分独立抽取，噪声方差和载荷列方差均从 1 开始。

[种子生成规则](real_experiment.py#L35-L40)与 SRSR_GS 提交 `cd37d63` 的 `data/real_experiment.py` 中的 `_seeds` 一致。对从 1 开始的划分编号 `i`，用 `np.random.SeedSequence([2026, i, j]).generate_state(1)[0]` 生成种子。`j=0` 和 `j=1` 分别用于 PPCA 链和标准正态链的 Gibbs 更新，`j=2` 用于标准正态初始化。跳过已完成的链不会改变后续种子。

## 断点与输出

正式结果默认写入 `data/results/tcga_pancan_centered_50splits_cusp_v1/`。同一目录一次只运行一个进程。中断后重复原命令即可续跑。

- `manifest.json` 记录输入与代码指纹、配置和运行环境。脚本核对已有记录，继续采样前还会检查运行环境。
- 每次划分先运行 PPCA，将其统计量和后验平均协方差的上三角暂存至 `split_001/cusp_pending.npz` 等文件。标准正态链中断时只需重跑该链。两条链完成后，脚本计算初始化差异，写入并校验 `split_001/cusp.json`，再移除暂存文件。
- 每次划分保留 19 个统计量和核验信息。正式实验的 50 次划分全部完成后，脚本写入 `summary.json`，逐项报告跨划分均值和样本标准差（`ddof=1`）。若只缺汇总文件，可重复原命令从完整断点重建。

### 表 5 · 协方差 ESS

[协方差诊断](../simulation_studies/ESS.py)先将保留的样本转为 float64，分块计算 $\Sigma_s=B_sB_s^\top+\operatorname{diag}(\sigma_s^2)$ 的后验均值 $\hat\Sigma$ 和单链 Geyer ESS。全部 2,001,000 个上三角元素（含对角线）的 ESS 都必须有效。每条链记录最小值、25% 分位数、中位数、75% 分位数、最大值、均值和跨元素的总体标准差（`ddof=0`）。两条链共 14 项，汇总至 `table5_covariance_ess`。

### 表 6 · 初始化差异、留出损失和采样时间

[metrics.py](metrics.py) 对每次划分计算一次初始化差异。令 $p=2000$，以两个初值所得的后验平均协方差计算全矩阵的 Frobenius 距离。

$$
\mathrm{Dis}=\frac{\lVert\hat\Sigma_{\mathrm{PPCA}}-\hat\Sigma_{\mathrm{norm}}\rVert_F}{\sqrt p}.
$$

仅在评估损失时，将 401 个测试样本按测试集自身均值重新中心化，用分母 400 计算样本协方差 $S_{\mathrm{test}}$。每条链的留出损失为

$$
\mathcal L(\hat\Sigma)=\frac{\lVert\hat\Sigma\rVert_F^2-2\operatorname{tr}(\hat\Sigma S_{\mathrm{test}})}{p}.
$$

同一划分内损失越小越好。公式省略了只依赖测试集的常数，损失可以为负。每条链还记录 `sampling_sec`，计入包括预热在内的全部 Gibbs 更新的同步执行时间，排除初始化、编译、传回主机和统计诊断。这 5 项汇总至 `table6_summary`。
