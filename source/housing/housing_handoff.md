# M2 · 芝加哥独栋住宅和住宅公寓成交

2022–2025 年共有 **97,052 笔**合格芝加哥成交。按每笔成交的总价计算，全市四年合并中位数为 **318,000 美元**。有可用住宅面积的 **53,481 笔**，逐笔计算后得到 **2,952.41 美元/平方米**的算术平均单价。

## 文件怎么用

| 接收者 / 用途 | 项目内文件 | 一行的含义 |
|---|---|---|
| M3 合并犯罪及社会经济数据 | `data/clean/housing_community_year.csv` | 一个官方社区 × 一年，按整数 `community_area + year` 合并，308 行 |
| M4 计算全市趋势 | `data/clean/housing_transactions_clean.csv` | 一份已确认只涉及一套住宅的契约，97,052 行 |
| 核查房型构成 | `data/clean/housing_community_year_by_type.csv` | 社区 × 年 × 房型，616 行，含零成交组合 |
| 使用四年合并的地图及统计 | `data/clean/housing_community_medians_2022_2025.csv` | 一个社区，77 行，同时给出成交总价中位数和每平方米均价 |
| 引用城市总体及分房型数值 | `data/clean/housing_city_summary.csv` | 一个研究期间 × 一种口径（合计、独栋或公寓），含各年和四年合并 |
| Member 2 演示 | `02_housing_processing.ipynb`、`presentation/Member_2_Housing_Data_4-6.pptx` | 可执行的中文注释 Notebook，以及含英文讲稿的三页幻灯片 |
| 图像与核验 | `output/figures/`、`output/validation/` | 成交价分布、77 区总价中位数地图（PNG/PDF）、清洗与匹配审计、面积质量分布 |

新版研究对象包括两类住房。小组总标题、地图标题和模型中因变量的说明可统一为 **“detached houses and residential condominium units”**。市级比较直接对逐笔数据分组。按社区研究时可以使用分房型表查看价格变化是否伴随公寓成交占比变化。

## 什么是一笔成交

1. 使用 2026-11-25 命名的本地 Parcel Sales 和 Parcel Universe (Current) 快照。按实际销售日期取 2022–2025 四个完整年度，保留 PIN 的前导零。全县原始成交表为 2,691,587 行，日期范围内有 336,263 条地块记录。销售文件内的多行可能代表同一份契约。
2. 根据成交记录当时的物业类别识别独栋（202–209、234、278）和公寓候选（299、399）。公寓还须在同一 PIN、同一税年的官方公寓单元表中确认 `is_parking_space` 与 `is_common_area` 均为 false。前者包括车位、车库和储藏间。按这套规则，芝加哥最终纳入的公寓均来自 299 类。整栋多户租赁楼、联排屋和单售辅助空间不进入住宅样本。
3. 契约号是计数单位。完整契约内须日期、总价一致，观察到的 PIN 数与申报地块数一致，而且只有一套可确认住宅。附属地块限官方标明的停车/储藏/公共空间、201 类住宅车库或 241 类同一所有人相邻附地。整份契约售价至少 10,000 美元，全部相关地块须通过官方契约、低价和同笔重复标记。排除多套住宅合售、信息不完整和含未确认地块的契约。逐步剔除原因按契约只记一次。
4. 97,052 笔中有 13,281 笔为“一套住宅＋可确认附属地块”。对这些契约只记一次完整成交总价。独栋包括旧版的全部 39,995 笔，以及此次恢复的 704 笔附属搭售。另有 56,353 笔已确认住宅公寓，其中 12,577 笔搭售附属地块。
5. 用住宅 PIN 与完整 Current 地块表左连接。2026 当前地块表识别了 96,344 笔芝加哥成交；对待定位者查同年 Historical，补回 708 笔。全县 214,636 笔合格候选中，有 117,583 笔确认市外、1 笔仍无法定位。优先使用官方社区编号，保留 1 笔社区与市政字段不一致的标记。

## 金额和面积怎么读

- `sale_price` 是名义美元契约总价。带附件的契约含附件价款。原始记录没有分列住宅与附件的真实成交价。
- 独栋采用成交年 Assessor 的外墙测量建筑面积 `char_bldg_sf`。筛除多个建筑卡、跨地块面积分摊、类别/用途不符和缺失/非正面积。公寓只采用成交年本单元 `char_unit_sf`。对于确认有多个住宅单元的楼，如本单元面积大于或等于全楼面积，则判定面积冲突。8 笔这类交易仍计入成交总价统计。
- `floor_area_sqm = floor_area_sqft × 0.09290304`；`price_per_sqm = sale_price / floor_area_sqm`。`mean_price_per_sqm` 对每笔可算单价取算术平均，每笔交易权重相同。分母只取住宅面积，搭售附件价格仍在分子中。两类官方面积的测量方式不同。
- `price_per_sqm_count` 是均价实际使用的交易笔数。`area_coverage_rate` 是该笔数除以全部成交数（0 至 1）。缺面积时单价为空，不影响总价中位数和成交笔数。独栋覆盖 **99.3%**，公寓覆盖 **23.2%**；合计均价样本中独栋占约 **75.6%**，全部成交中独栋只占约 **41.9%**。估计全市所有交易的平均单价时需要考虑这种差异。
- 4 笔公寓的官方单元面积仅 90–200 平方英尺，主表保留已发布数值。敏感性核对中若剔除小于 250 平方英尺的公寓，四年全样本有面积者的均价从 2,952.41 降至 2,950.96 美元/平方米。
- `low_sales_flag` 标记仅有 1–9 笔成交的社区年度。`no_sales_flag` 标记零成交。四年每年 77 个社区均有合格成交。Loop 共 3,218 笔，合并中位数为 351,500 美元。

## 用 Python 演示或重建

把完整 ZIP 解压并在项目文件夹运行。首次安装依赖需要联网。表格、地图边界和面积查询快照均已随包提供，课堂 Notebook 默认可离线运行。

```bash
python -m pip install -r requirements.txt
python -m jupyterlab 02_housing_processing.ipynb
```

若要从原始数据全部重建，将两份原始大表放在同一目录。当前用户电脑可运行

```bash
python housing_processing.py --raw-dir "/path/to/raw-housing-data"
```

这会重新输出清洗明细、年度统计、四年汇总、质量报告和图像。`housing_processing.py` 负责按契约清理、两类面积核验和价格统计；`housing_io.py` 包含 ZIP 分块读取、PIN 地理匹配和分布图；`draw_community_map.py` 绘制社区地图。读入逐笔 CSV 时用 `dtype={"pin":"string","sale_document_num":"string","row_id":"string"}` 保留编号。

## 数据来源与可复现快照

- [Cook County Parcel Sales](https://datacatalog.cookcountyil.gov/d/wvhk-k5uv) · 快照文件 SHA-256 为 `12dde890b7bf8837f3af315c68dfee7926f64c64e763ec6b1d6c7f2e93468fac`。
- [Parcel Universe (Current)](https://datacatalog.cookcountyil.gov/d/pabr-t5kh) · 本地 ZIP 的 SHA-256 为 `6feaddcdbad88cafb83c3f5e1b452770a9476b8dc5b46b3b974ba09d7f253969`。历史补查结果保存在 `data/raw/housing/`。[Historical](https://datacatalog.cookcountyil.gov/d/nj4t-kc8j)
- [独栋住宅特征](https://datacatalog.cookcountyil.gov/d/x54s-btds) · [公寓单元特征](https://datacatalog.cookcountyil.gov/d/3r7i-mrz4) · `data/raw/area/` 包含官方字段、查询范围、原始筛选快照及补取脚本。
- [估值办公室物业类代码字典](https://github.com/ccao-data/data-architecture/blob/master/dbt/seeds/ccao/ccao.class_dict.csv) · [估值办公室公寓分户及搭售说明](https://github.com/ccao-data/model-condo-avm#multi-pin-sales) · [芝加哥市官方社区边界](https://data.cityofchicago.org/d/igwz-8jzy)。
