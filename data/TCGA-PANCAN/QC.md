# TCGA-PANCAN 数据核查

原始数据为 Fiorini（2016）发布的 [UCI Gene Expression Cancer RNA-Seq](https://doi.org/10.24432/C5R88H)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。[下载 UCI 原始压缩包](https://archive.ics.uci.edu/ml/machine-learning-databases/00401/TCGA-PANCAN-HiSeq-801x20531.tar.gz) 后，保留 `TCGA-PANCAN-HiSeq-801x20531.tar.gz`，无需解压。

本目录的 [splits.json](splits.json) 与 SRSR_GS 提交 `cd37d63` 的 `data/TCGA-PANCAN/splits.json` 逐字节相同。以下描述性统计和核查基准来自该版本的 `data/TCGA-PANCAN/QC.md`。在 CSP_BFM 根目录运行以下命令，可核对本地输入、全部 50 次划分和已有断点，不启动采样。其他参数见[实验说明](../README.md)。

```bash
python data/real_experiment.py --check-only
```

## 原始数据

| 核查项 | 参考值 |
|---|---|
| 表达矩阵 | 801 行、20,531 列，801 行互不相同 |
| 样本 ID | `data.csv` 和 `labels.csv` 顺序一致，从 `sample_0` 到 `sample_800` |
| 基因 ID | 从 `gene_0` 到 `gene_20530`，无重复 |
| 癌症标签 | BRCA 300，KIRC 146，LUAD 141，PRAD 136，COAD 78 |
| 表达值 | 全部有限，最小值 0，最大值 20.7788287118 |
| 零值 | 共 16,445,331 个表达值，其中 2,338,124 个为零，267 个基因在所有样本中均为零 |

## 划分与校验方法

每次划分合并五类样本，不按标签分层。[预处理代码](../preprocess.py) 使用种子 2025 至 2074 分别生成 801 个样本的随机排列。前 400 行用于训练，其余 401 行用于测试。基因按训练集样本方差（分母 399）降序排列，并列时按原始列号升序排列。取前 2,000 个基因，两组均减去训练均值，保留原始表达尺度。

清单中行列索引均从 0 开始，不含表头和样本 ID 列。第 1 次划分的首个训练样本为 `sample_295`，首个测试样本为 `sample_419`，方差最大的三个基因依次为 `gene_9176`、`gene_15589`、`gene_9175`。

跨项目复核时，按清单中的行列顺序用 `np.ix_` 取出 C 顺序矩阵，再计算训练均值，保持浮点求和顺序一致。矩阵指纹使用小端 float64 的 C 顺序字节。[source_hash](../preprocess.py#L86-L88) 将原始矩阵、样本 ID 和基因 ID 三个数组的指纹依次编码为紧凑 JSON 数组，再计算其 SHA-256 得到 `input_sha256`。各次划分的训练和测试矩阵指纹均在清单内。

## SHA-256

压缩包的文件哈希可供手动核对。`--check-only` 自动比对划分清单的文件哈希、解包后的 `input_sha256` 和 100 个中心化矩阵的哈希。

| 对象 | 校验值 |
|---|---|
| UCI 原始压缩包（72,856,320 字节） | `e6ea3628f9656efa2d7cf382bf5a403e2cc214df3d90312b1928f5650b43a559` |
| 原始表达矩阵 | `2d473a7e130942660f7c7d6079fd8defb264788028182f2a5c0153f6a96aa583` |
| `input_sha256` | `f9c619bbc83b9ebbe3f35306f3405728d9be2ea9714d65e1540e75c439b18e94` |
| `splits.json` | `ad84a77db6cbde0166d50c7634bc53addd4e9c011361187019efe165fb95ae4b` |
| 第 1 次划分的训练矩阵 | `1642836272e601314d1759912ac45aa6c3d05c8bf66f243360b8844a57fe2d16` |
| 第 1 次划分的测试矩阵 | `898ab55ebcc697a9c5adfe86750ca39e11be50a2f84d39ccea72eabb7cc496a9` |
