> Historical version only: this package uses the old detached-only outcome (39,995 sales). Its presentation drafts are omitted from this archive; run the root project for the final report.

# MSDA7005 · Member 5
## Chicago crime rates and detached-home sale prices, 2022–2025

先打开 [三页演讲提纲与图表草案](presentation/Member5_outline.html)。数据分析入口为 [05_statistical_modelling.ipynb](notebooks/05_statistical_modelling.ipynb)，完整解释见 [research_findings.md](research_findings.md)。

### 复现

本包已包含三个 Member 3 v1.0 输入。不依赖微信缓存路径或原始地块大文件。在本目录新建环境并安装依赖，然后启动 JupyterLab。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

选择本环境的 Python 内核，打开 notebooks 中的 Notebook，重新启动内核并运行全部单元。测试环境为 Python 3.14.6。也可以从本目录运行以下命令（需要与上述环境对应的 python3 Jupyter 内核）。

```bash
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("notebooks/05_statistical_modelling.ipynb")
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, kernel_name="python3", timeout=180).execute(cwd=str(path.parent.resolve()))
nbformat.write(notebook, path)
PY
```

### 输入与口径

- `data/final/` 保存 `community_year_panel.csv`、`variable_dictionary.csv`、`panel_validation_report.csv` 的原始副本。主要输入是 M3 发布的 v1.0。M4 的 `correlation_results.csv` 和 `descriptive_statistics.csv` 用于对照样本与介绍上一节，M4 的案件数相关系数不作为本节回归输入。
- 每行是一个社区年度。价格为名义美元计的独立住宅成交中位数。Loop 四年零成交，价格保留缺失。主样本 304 行；至少 10 笔成交的子样本 278 行。所有行等权。
- M3 的标准犯罪率基于相应 CMAP 发布版的 ACS 五年人口估计。相邻估计期间有四年重叠。失业率为失业人数 / 劳动力人数 × 100。数据字典正式版及 M2 命名口径的交接备注见随附验证报告。
- 固定人口复算采用 M3 面板 2022 发布版的 `population_2020` 按社区锁定。前三个发布版逐社区一致，2025 版有 24 处变化。锁定值合计 2,746,388，与普查全市总人口一致。原面板未被改写。[美国人口普查局](https://www.census.gov/quickfacts/fact/table/chicagocityillinois/POP815224)

### 输出

- `output/tables/regression_results.csv` 包含 M1–M3 全部系数。`beta` 和区间为 log-price 尺度，`cluster_se` 按社区聚类，小样本修正的双侧 t 检验自由度为社区数减一。犯罪率行另列 `price_difference_pct` 和 `pct_ci_low/high`，对应每千居民多 1 起报告案件时模型给出的百分比差异。其他变量留空该百分比字段。
- `output/tables/robustness_results.csv` 提供 M3、至少 10 笔成交、固定 2020 人口三种设定的完整估计。`fixed_2020_population` 下的犯罪率已按锁定分母重算。
- `output/tables/model_diagnostics.csv` 记录拟合度、VIF、异方差筛查、残差与影响点。残差散点和 Q–Q 图保存在已运行的 Notebook 内。
- `output/figures/coefficient_plot.png` 是展示主图，`regression_table.png` 是精简回归表。Notebook 重新生成三份 CSV 和两张 PNG；本次分析的结论文档和提纲按发布结果整理。
- `presentation/Member5_outline.html` 为本地审阅稿，第 2 页读取相邻输出目录的系数图。移动或转发整包可保持所有链接可用。
