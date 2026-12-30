# SHIP-TREND 协方差估计实验 · CUSP

[real_experiment.py](real_experiment.py) 生成论文第 6.2 节表 5 和表 6 的 CUSP 统计量。与 SRSR_GS 共用划分规则、探针顺序、随机数流编号和评价指标。所有命令均在 CSP_BFM 仓库根目录运行，无需安装其他模型仓库。

CUSP 使用原生 `ppca` 和 `official` 初值。后者为标准正态起点。PPCA 维数为 min(49, r−1)，其中 r 是数值秩，辅助初始化种子固定为 2026。取 H=50、α=5、aθ=bθ=2、θ∞=0.002、aσ=1、bσ=0.3。 参数和采样接口见 [_sampler.py](_sampler.py)。

## 数据和固定探针

[GSE36382](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE36382) 包含 991 人的全血表达数据。保留已发布的分位数归一化、log2 变换后的表达值。平台和批次效应见 [Schurmann 等（2012）](https://doi.org/10.1371/journal.pone.0050938)。

[probes.tsv](GSE36382/probes.tsv) 按 [Preininger 等（2013）的 Dataset S1](https://doi.org/10.1371/journal.pgen.1003362.s001) 排名，使用[表 S4](https://doi.org/10.1371/journal.pgen.1003362.s016) 的前七个轴。每个轴取前 175 个探针，第三轴全取 118 个。按首次出现去除重复的探针 ID，保留 1,162 列。不同探针可能对应同一基因。分组只作说明，不用于拟合。

以 GEO 原始样本列序为准，按 `np.random.default_rng(2025).permutation(991)` 一次性划分。前 400 人组成训练池，沿用预实验的开发集。余下 591 人组成固定测试集，探针选择、预处理方案和模型设定均在训练池内确定。

正式实验重复 50 次。每次从训练池等概率无放回抽取 120 人，剩余 280 人不参加该轮拟合或评分。训练矩阵逐列减去这 120 人的均值。测试数据只用于估计协方差，逐列减去固定 591 人自己的均值。两组均保留全部探针，不做方差筛选或标准化。

## 只在训练池内复现预实验

预实验单次划分固定为 120 人训练、280 人内部验证，默认种子 2026。为复现原预实验，保存的两组矩阵都减去训练均值，计算验证协方差时再减去验证均值。若已有独立的 `discovery400.npz`，只需这份文件，无需读取其余 591 人。它应包含 `X_train`、`train_indices` 和 `probe_ids`。也可将下方输入换为原始系列矩阵或下文所述的面板文件。

```bash
python data/preprocess.py --development --source /path/to/discovery400.npz
python data/real_experiment.py --data-path data/GSE36382/development_centered.npz --check-only
```

`--check-only` 只读验证输入、划分和已有断点，不调用采样器。去掉该参数才会拟合。开发集结果默认写入 `data/results/ship_1162_development_cusp_v3/`，不汇入正式结果。

## 准备正式实验

以下命令需要完整的 400 人训练池和 591 人测试集。下载原始压缩文件，保持样本列序不变。若已有文件，可跳过下载。

```bash
curl -fL https://ftp.ncbi.nlm.nih.gov/geo/series/GSE36nnn/GSE36382/matrix/GSE36382_series_matrix.txt.gz \
  -o data/GSE36382/GSE36382_series_matrix.txt.gz
python data/preprocess.py --manifest data/GSE36382/splits.json
python data/real_experiment.py --split-manifest data/GSE36382/splits.json --check-only
```

脚本核对原始压缩文件的 SHA-256，避免发布版本或样本列序变化使训练池与固定测试集混淆。校验值为 `ec0f564b4dbc776b752ff37a9aca1bd1c38c6c979da069692471a35b774dd6a9`。

已有 `SHIP-1162.npz` 时，预处理和批量运行命令都可使用 `--source /path/to/SHIP-1162.npz`。脚本核对 `probe_ids`、`train_indices` 和 `test_indices`，校验 `train_sample_ids` 与 `test_sample_ids` 互不重复，给 `X_train` 和 `X_test` 都加回原文件的 `train_mean`，恢复发布尺度后再按上述方案中心化。不同方法须使用相同来源。此面板文件与下方的单次划分文件用途不同。

### 运行与续跑

使用 Python 3.12 或更高版本，按[项目说明](../README.md)安装本仓库及本机对应的 JAX。预处理和 `--check-only` 只需要 NumPy。正式拟合默认需要 GPU。使用 CPU 时请加 `--allow-cpu`。

若已在 SRSR_GS 中生成清单，建议直接将下列命令的 `--split-manifest` 指向同一份 `splits.json`。所有仓库必须使用相同的原始输入和首个划分种子。以下两条命令先跑第一个划分，再从断点继续，亦可直接执行第二条。

```bash
python data/real_experiment.py --split-manifest data/GSE36382/splits.json --max-splits 1
python data/real_experiment.py --split-manifest data/GSE36382/splits.json
```

- 第 1 至 50 次分别使用种子 2025 至 2074，按 `np.random.default_rng(seed).permutation(400)[:120]` 抽取训练行。不同轮之间允许重复抽到同一人。种子 2026 对应预实验用过的 120 人，正式评分仍使用固定的 591 人。
- 清单的 `sample_ids` 按上述一次性划分顺序排列，`geo_indices` 给出其原始 GEO 列号。索引从零开始，`train_indices` 取自 0 至 399，`test_indices` 始终为 400 至 990。清单含探针顺序及两组中心化矩阵的小端 float64、C 顺序 SHA-256。50 轮的 `X_test_sha256` 相同。
- 每次批量运行先重建全部划分并与指定清单及已有结果目录中的 `splits.json` 核对。也可省略 `--split-manifest`，由脚本在首次运行时将完整清单写入结果目录。其他方法可用 `preprocess.read_matrix` 和 `preprocess.reconstruct_split(*raw, manifest["splits"][i])` 重建同一划分。
- 正式结果写入 `data/results/ship_1162_fixed_test_50splits_cusp_v3/`。每个目录同时只运行一个进程。`--max-splits` 限制本次执行到的划分编号。PPCA 链结束后保存断点，另一条链完成后写入 `split_001/cusp.json` 等配对记录。用相同命令续跑。输入、代码、参数或计算环境不符时拒绝混用断点。
- v3 按论文第 6.2 节计算 Dis 和留出损失。旧版断点使用不同的度量，不能直接续跑。指定 `--results-dir` 时请使用新目录或与当前配置一致的目录。
- 如需单独检查一轮正式划分，可用 `python data/preprocess.py` 后接 `python data/real_experiment.py --data-path data/GSE36382/processed_centered.npz --check-only`。单轮拟合与批量拟合分目录保存。
- `--smoke` 会实际拟合一对短链，每条 200 次迭代，舍弃 100 次后每 10 次保留一次，结果单独存放。使用完整输入时仍会读取测试集。若要保留测试集，请只使用上文的开发集文件。
- 可用 `--results-dir` 指定独立结果目录。预处理的 `--seed` 与批量运行的 `--split-seed` 对应。PPCA 迭代、标准正态迭代和标准正态初始化种子由 `np.random.SeedSequence([2026, i, j]).generate_state(1)[0]` 生成，i 为从 1 开始的划分编号，j 依次为 0、1、2。
- 每条链共 20,000 次迭代，舍弃前 10,000 次，以 10 为间隔保留 1,000 次。使用 float32 采样，矩阵乘法精度设为 `highest`。预处理、逐次协方差计算、后验均值、ESS 和统计汇总均用 float64。

## 输出与核验

每轮使用 PPCA 和标准正态两种初值。50 个划分共 100 条链，全部完成才产生正式的 `summary.json`。跨划分报告均值与样本标准差（分母 49），描述给定训练池和测试集后，训练子样本与蒙特卡洛采样带来的波动。50 轮共用同一个测试集，这些标准差不反映重新抽取测试人群的不确定性。

- 表 5 汇总每条链的 675,703 个上三角协方差元素（含对角线）的 ESS。剔除 ESS 未定义的恒定序列并另记其数量和比例，链内标准差用 `ddof=0`。
- 表 6 用两种初值下的后验均值计算 $\operatorname{Dis}=\|\hat\Sigma_{\mathrm{PPCA}}-\hat\Sigma_{\mathrm{norm}}\|_F/\sqrt{p}$。每个划分、每种采样器各计算一次。
- 对协方差估计 $A$，留出损失为 $\mathcal L(A)=\|A-S_{\mathrm{test}}\|_F^2/p$，越小越好。两项指标均使用完整矩阵，$p=1162$。测试协方差按测试集自己的均值中心化，分母为 590。训练样本协方差分母为 119。预实验内部验证协方差分母为 279。
- `sample_covariance_loss` 为训练样本协方差的损失，`loss_minus_sample_covariance` 汇总逐划分配对差值，负数表示后验均值损失更低。运行时间包含预热，不包含编译和诊断。

使用 `python -m pytest -q data/test_ship.py` 运行合成数据测试，无需真实表达矩阵。
