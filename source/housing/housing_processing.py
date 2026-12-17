# 模块说明字符串会显示在命令行帮助中，概括按完整契约计算房价的用途。
"""芝加哥 M2：按契约识别一套独栋或住宅公寓，汇总成交总价与美元/平方米。"""
# 导入命令行参数工具，让运行者能指定存放成交和地块文件的目录。
import argparse
# 导入 JSON 解码器，稍后从社区边界文件读取官方编号和名称。
import json
# 导入系统区域设置工具，以便始终按英文月份解析成交日期。
import locale
# 导入 Path 来组合路径、检查本地文件并创建输出目录。
from pathlib import Path

# 将数值库 NumPy 简写为 np，用于检查价格分母是否有限以及按条件选值。
import numpy as np
# 将 pandas 简写为 pd，用于读表、筛选成交和汇总统计。
import pandas as pd

# 导入共用目录、年份、独立住宅类别和县级成交排除标记的名称。
from housing_io import (CLEAN, FIGURES, RAW, ROOT, VALIDATION, YEARS, DETACHED, FLAGS,
                        # 复用成交列名单、分块读取、PIN 标准化及两种地块匹配函数。
                        SALE_COLS, read_chunks, normalized_pin, match_current, match_historical,
                        # 一并导入绘制逐年成交总价分布图的函数。
                        plot_price_distribution)
# 导入社区地图函数，后续用同一张四年汇总表给地图着色。
from draw_community_map import draw_community_map

# 一国际平方英尺准确等于 0.09290304 平方米。
# 保存平方英尺转平方米的精确系数，逐笔面积乘此数。
SQFT_TO_SQM = 0.09290304
# 将官方建筑与公寓面积的本地缓存目录命名为 AREA。
AREA = ROOT / "data/raw/area"
# 指向官方社区边界 GeoJSON，其中含有绘图形状和编号对应的名称。
BOUNDARIES = ROOT / "data/raw/geo/community_areas.geojson"
# 将契约编号的列名保存为常量；同一契约里的多条地块记录共享这个编号。
DEED = "sale_document_num"
# 把 299、399 两种公寓类别记为集合；后续还会核实单元是不是车位或公共区域。
CONDO = {"299", "399"}


# 定义研究期筛选函数，path 指向县级原始成交文件。
def read_period(path):
    # 函数说明强调此处按时间选行，要保留一份契约上所有类型的地块。
    """逐块读取全县成交，保留完整契约的所有地块，以便识别车位搭售。"""
    # 准备列表，收集每一批次中符合年份要求的行。
    pieces = []
    # 初始化两个计数器，分别用于所有原始行和日期解析失败的行。
    raw_count = invalid_date = 0
    # 分批读取成交文件，每一批只取 SALE_COLS 中列出的列。
    for part in read_chunks(path, SALE_COLS):
        # 将当前批次行数加进原文件总行数。
        raw_count += len(part)
        # 按英文完整月名、日、年解析成交日期，无法解析的文本转为空日期。
        dates = pd.to_datetime(part.sale_date, format="%B %d, %Y", errors="coerce")
        # 统计并累加每批空日期的数量。
        invalid_date += dates.isna().sum()
        # 从日期提取年份，逐行判断是否位于指定的四年范围内。
        window = dates.dt.year.isin(YEARS)
        # 复制目标年份的记录，保留契约上的住宅及附属地块。
        selected = part.loc[window].copy()
        # 将入选行的日期文本替换为已经解析的日期类型。
        selected["sale_date"] = dates.loc[window]
        # 根据成交日期生成整数年份，供按年统计和匹配税年使用。
        selected["year"] = selected.sale_date.dt.year
        # 将当前批次筛选后的子表放进待合并列表。
        pieces.append(selected)
    # 纵向合并各批并重建行号，同时返回全文件行数与坏日期数。
    return pd.concat(pieces, ignore_index=True), raw_count, int(invalid_date)


# 定义公寓特征查询函数，生成以地块编号和年份定位的用途及面积表。
def condo_lookup():
    # 函数说明概括如何使用官方车位和公共区域标记确定单元用途。
    """根据成交年的官方公寓单元标记区分住宅、附属空间及无法确认的用途。"""
    # 读取公寓的地块年度、类别、单元面积和车位标记，供用途判断和面积核验。
    cols = ["pin","year","class","char_unit_sf","is_parking_space","is_common_area",
            # 加读整栋建筑面积、整栋 PIN 数及非住宅单元数量，用于判断单元面积是否误用了整栋面积。
            "char_building_sf","char_building_pins","char_building_non_units"]
    # 从 gzip 压缩 CSV 按字符串读取指定列，避免 PIN 的前导零丢失。
    units = pd.read_csv(AREA / "condo_unit_characteristics.csv.gz", dtype="string", usecols=cols)
    # 将税年从可能带小数点的文本改为数值，再转为整数，与交易年份一致。
    units["year"] = pd.to_numeric(units.year).astype(int)
    # 删除选定字段全部相同的重复行，每种完整记录保留一条。
    units = units.drop_duplicates()
    # 如果完全相同的行去重后，同一地块年度仍有多行，就表示特征存在冲突。
    if units.duplicated(["pin","year"]).any():
        # 抛出异常以停止处理，避免随意选用一个有冲突的公寓面积或用途。
        raise ValueError("Conflicting condominium characteristics for the same PIN and year.")
    # 把车位标记转为小写，统一比较 true 和 false。
    parking = units.is_parking_space.str.lower()
    # 用同样的方式整理公共区域标记。
    common = units.is_common_area.str.lower()
    # 先把每条公寓特征记为用途未知，随后用明确的标志更新。
    units["condo_role"] = "unknown"
    # 两个标志都明确为 false 时，才把该 PIN 年份标为住宅公寓。
    units.loc[parking.eq("false") & common.eq("false"), "condo_role"] = "condo"
    # 如果是车位或公共区域，将该 PIN 记为附属空间。
    units.loc[parking.eq("true") | common.eq("true"), "condo_role"] = "accessory"
    # 将官方公寓单元面积转成数值，不能解析的文本记为空值。
    units["unit_sqft"] = pd.to_numeric(units.char_unit_sf, errors="coerce")
    # 从建筑特征读取整栋面积并转成数值，不能解析的值留空。
    building_size = pd.to_numeric(units.char_building_sf, errors="coerce")
    # 将整栋登记的 PIN 数转成数值，作为估算住宅单元数的起点。
    homes_in_building = (pd.to_numeric(units.char_building_pins, errors="coerce")
                         # 从整栋 PIN 总数扣除登记为非单元的数量，得到用于一致性检查的住宅单元数。
                         - pd.to_numeric(units.char_building_non_units, errors="coerce"))
    # 多户楼的某一住宅单元不可能占满甚至超过整栋楼的建筑面积。
    # 当一栋有多个住宅单元且整栋面积已知为正时，才应用单元与整栋面积的对照。
    units["whole_building_conflict"] = (homes_in_building.gt(1) & building_size.gt(0)
                                        # 比较该单元面积是否大于或等于整栋面积；证据不足时不标记为冲突。
                                        & units.unit_sqft.ge(building_size)).fillna(False)
    # 返回地块年度、单元用途和面积，同时保留整栋与单元面积冲突标记。
    return units[["pin","year","condo_role","unit_sqft","whole_building_conflict"]]


# 定义契约筛选函数，rows 提供成交地块行，units 提供公寓用途和面积。
def select_deeds(rows, units):
    # 函数说明指出一份契约只计一次，整份契约价格归到其中唯一的住宅。
    """只把完整契约计一次，整个契约的总成交价记在唯一住宅单元上。"""
    # 复制输入表，避免后续增加列或改格式影响调用者手中的原始数据。
    rows = rows.copy()
    # 将每条成交地块号整理成可与特征表连接的标准 14 位文本。
    rows["pin"] = normalized_pin(rows.pin)
    # 去掉价格里的美元符号和千位逗号，转为数值；无法解析的记录将留空供筛除。
    rows["sale_price"] = pd.to_numeric(rows.sale_price.str.replace(r"[$,]", "", regex=True), errors="coerce")
    # 将这份契约报告的地块数量转成数值，无法解析的项变为空。
    rows["num_parcels_sale"] = pd.to_numeric(rows.num_parcels_sale, errors="coerce")
    # 按 PIN 和年份左连接公寓特征；允许同一单元有多次交易，但每个 PIN 年只能有一条特征记录。
    rows = rows.merge(units, on=["pin","year"], how="left", validate="many_to_one")
    # 2-01 是住宅车库，2-41 是与相邻住宅同一所有权的空地。
    # 初始把所有地块设为 other，只有被后续规则确认的地块才会改成住宅或附件。
    rows["role"] = "other"
    # 将类别 201 的住宅车库和 241 的同业主相邻空地标记为附属地块。
    rows.loc[rows["class"].isin({"201","241"}), "role"] = "accessory"
    # 县级类别属于独栋代码集合时，给该地块赋 detached 用途。
    rows.loc[rows["class"].isin(DETACHED), "role"] = "detached"
    # 用布尔值标记原成交类别为 299 或 399 的地块，随后用公寓登记进一步判断用途。
    is_condo = rows["class"].isin(CONDO)
    # 只更新公寓候选行的用途，匹配不到官方公寓特征时填 unknown。
    rows.loc[is_condo,"role"] = rows.loc[is_condo,"condo_role"].fillna("unknown")
    # 逐行标记是否为已确认的住宅，供契约内统计住宅数。
    rows["home"] = rows.role.isin(["detached","condo"])
    # 当地块用途为 accessory 时标为真，供统计每份契约有几个附属地块。
    rows["accessory"] = rows.role.eq("accessory")
    # 如果原始类别为公寓或独栋候选，就让该地块参与目标类别识别。
    rows["candidate"] = is_condo | rows["class"].isin(DETACHED)
    # 给仍不能区分住宅和附件的公寓地块打标，以免误计车位交易。
    rows["unknown_condo"] = rows.role.eq("unknown")
    # 检查每行有无有效 PIN，稍后整份契约都必须通过该项。
    rows["has_pin"] = rows.pin.notna()
    # 契约类型为空，或官方契约排除标记不明确为 false 时，将此行标记为契约不合格。
    rows["bad_deed"] = rows.sale_deed_type.fillna("").str.strip().eq("") | rows[FLAGS[2]].str.lower().ne("false").fillna(True)
    # 如果价格缺失或低于一万美元，或官方低价标记不明确为 false，则将此行标记为低价异常。
    rows["bad_low"] = rows.sale_price.lt(10_000).fillna(True) | rows[FLAGS[1]].str.lower().ne("false").fillna(True)
    # 官方同一 PIN 在 365 日内重复同价的标记必须明确为 false，否则进入重复排除检查。
    rows["bad_repeat"] = rows[FLAGS[0]].str.lower().ne("false").fillna(True)
    # 核查多地块一致性的第一种情况：标记为多地块，而且记录的地块数必须大于 1。
    rows["parcel_flag_ok"] = ((rows.is_multisale.str.lower().eq("true") & rows.num_parcels_sale.gt(1))
                              # 另一种合格情况是明确非多地块且地块数为 1；两个条件均无法证实时视为不合格。
                              | (rows.is_multisale.str.lower().eq("false") & rows.num_parcels_sale.eq(1))).fillna(False)
    # 在分组前逐行查找空值或只有空白字符的契约号，防止无法区分不同成交。
    if rows[DEED].isna().any() or rows[DEED].str.strip().eq("").any():
        # 出现缺失契约编号就停止处理，提醒先检查哪些记录无法按契约分组。
        raise ValueError("Missing deed number in period. Inspect before deduplicating.")
    # 按契约编号分组，把同一笔成交的不同地块行汇成一行契约检查指标。
    docs = rows.groupby(DEED).agg(
        # 取每组最小年份作报告标签，同时统计行数、非空 PIN 的不同个数及是否每行都有 PIN。
        year=("year","min"), rows=("pin","size"), unique_pins=("pin","nunique"), all_pins=("has_pin","all"),
        # 记录组内首个申报地块数，并统计出现几种不同申报数，供核对各行口径一致。
        reported=("num_parcels_sale","first"), reported_values=("num_parcels_sale","nunique"),
        # 要求每行的单多地块标志都合理，并统计同一契约中有几种非空总价和成交日期。
        same_flags=("parcel_flag_ok","all"), prices=("sale_price","nunique"), dates=("sale_date","nunique"),
        # 任一地块为目标类别就将契约视为候选；布尔列求和得到住宅数和附属地块数。
        candidate=("candidate","any"), homes=("home","sum"), accessories=("accessory","sum"),
        # 将用途不明、契约类型异常、低价异常三项分别提升到契约级别，任一行触发即标记。
        unknown_condo=("unknown_condo","any"), bad_deed=("bad_deed","any"), bad_low=("bad_low","any"),
        # 只要组内任何一行有同价重复标记，整份契约便记录重复风险。
        bad_repeat=("bad_repeat","any"))
    # 按检查顺序记录第一项排除原因；报告中的契约数互斥，可与原始契约数对账。
    # 按契约编号建立初始状态列，所有契约先记为 eligible，再由规则逐项判定。
    reason = pd.Series("eligible", index=docs.index)
    # 建立有固定执行顺序的“排除原因、触发条件”列表。
    rules = [
        # 整份契约没有独栋或公寓候选类别时，标为不属于目标类别。
        ("outside_target_classes", ~docs.candidate),
        # 给接下来的整组完整性条件统一命名，以便输出排除原因。
        ("invalid_pin_or_incomplete_inconsistent_document",
         # 任一 PIN 缺失、契约内有重复 PIN 或报告的地块数量不唯一时，完整性检查失败。
         ~docs.all_pins | docs.rows.ne(docs.unique_pins) | docs.reported_values.ne(1) |
         # 实际 PIN 数与申报数不一致、单多地块标记矛盾、有多种或没有有效总价或日期，也会失败。
         docs.unique_pins.ne(docs.reported) | ~docs.same_flags | docs.prices.ne(1) | docs.dates.ne(1)),
        # 依次应用低价及不合格契约类型的原因标记。
        ("price_or_low_value_flag", docs.bad_low), ("excluded_deed", docs.bad_deed),
        # 再检查同价重复标记，以及有无公寓用途未能确定。
        ("same_sale_repeat_flag", docs.bad_repeat), ("condo_use_unknown", docs.unknown_condo),
        # 区分完全没有住宅的交易，以及包含多套住宅、无法分拆单套价格的交易。
        ("no_residential_unit", docs.homes.eq(0)), ("multiple_residential_units", docs.homes.gt(1)),
        # 若唯一 PIN 总数不等于住宅数加已核实附件数，说明契约含有未识别地块。
        ("unverified_other_parcel", (docs.homes + docs.accessories).ne(docs.unique_pins))]
    # 按给定次序，从规则表取出一个排除原因及其对应的布尔条件。
    for label, excluded in rules:
        # 只修改目前仍为 eligible 且触发该条件的契约，避免一笔交易被多个原因重复计数。
        reason.loc[reason.eq("eligible") & excluded] = label
    # 把每份契约的最终纳入或排除原因写回契约级检查表。
    docs["disposition"] = reason
    # 回到逐地块表，只取合格契约中的那一行住宅，附件行的总价不会再计一次。
    eligible = rows.loc[rows.home & rows[DEED].isin(docs.index[reason.eq("eligible")])].copy()
    # 将住宅行的用途映射为统一的 detached 或 condo 房型字段。
    eligible["property_type"] = eligible.role.map({"detached":"detached","condo":"condo"})
    # 合格契约有多于一个 PIN，说明除唯一住宅外还一并购买了已核实的附件。
    eligible["bundled_accessory"] = eligible.num_parcels_sale.gt(1)
    # 检查入选契约号唯一，并核对入选住宅行数恰好等于合格契约数。
    assert eligible[DEED].is_unique and len(eligible) == int(reason.eq("eligible").sum())
    # 返回每份合格契约的一行住宅及所有契约的筛选明细。
    return eligible, docs


# 定义地理定位函数，输入是合格住宅成交、当前地块表和社区名称对照表。
def locate(sales, universe, names):
    # 函数说明概括如何先用当前地块、再用成交年份的历史地块定位住宅。
    """以住宅 PIN 匹配社区。保留 Current 左连接状态，另记 Historical 补回笔数。"""
    # 按住宅 PIN 与当前地块表连接，记录是否找到地块及其社区。
    joined = match_current(sales, universe, names)
    # 对定位不明的记录再按 PIN 加成交年份查历史地块，并标记补回来源。
    joined = match_historical(joined, names)
    # 用非空社区号标记最终能定位到芝加哥社区的住宅交易。
    mask = joined.community_area.notna()
    # 准备保留来源行号、地块与契约号、成交时间、房屋类别、契约及价格。
    keep = ["row_id","pin",DEED,"sale_date","year","class","sale_deed_type","property_type","sale_price",
            # 同时保留地块总数、搭售附件标记、社区和地理信息来源。
            "num_parcels_sale","bundled_accessory","community_area","community_name","geo_source",
            # 加入当前匹配状态、市政冲突、公寓单位面积以及面积疑似等于整栋的标记。
            "current_status","current_municipality_conflict","unit_sqft","whole_building_conflict"]
    # 提取市内住宅的指定字段，按年、社区、日期、契约号排序后重建行号。
    tx = joined.loc[mask,keep].sort_values(["year","community_area","sale_date",DEED]).reset_index(drop=True)
    # 同时返回芝加哥成交明细及全县匹配表，后者用于核算匹配率。
    return tx, joined


# 定义面积补充函数，tx 每行代表芝加哥一笔合格住宅成交。
def attach_areas(tx):
    # 函数说明解释缺少面积时只影响单位面积价格，仍可用交易总价。
    """补上同年住宅面积。缺少可靠面积时保留总价，并让单价保持缺失。"""
    # 读取独栋地块年度面积表，指定 PIN 为文本、年份为整数。
    house = pd.read_csv(AREA / "house_area_pin_year.csv", dtype={"pin":"string","year":int})
    # 验证独栋表每组 PIN 加年份只出现一次，避免合并时把一笔成交复制成多行。
    assert not house.duplicated(["pin","year"]).any()
    # 给独栋面积和面积核验状态加上 house 前缀，以与公寓字段区分。
    house = house.rename(columns={"area_sqft":"house_sqft","area_status":"house_area_status"})
    # 选取独栋面积所需四列，按 PIN 与年与成交明细合并。
    tx = tx.merge(house[["pin","year","house_sqft","house_area_status"]], on=["pin","year"],
                  # 使用左连接保留没有面积的交易，many_to_one 保证右侧每个地块年度唯一。
                  how="left", validate="many_to_one")
    # 用布尔列标记哪些成交属于独栋住宅。
    is_house = tx.property_type.eq("detached")
    # 检查每笔独栋是否至少有一条查找结果；即使面积不可用也应有明确状态。
    if tx.loc[is_house, "house_area_status"].isna().any():
        # 若有未被面积提取程序查询过的独栋地块年份，停止运行并提示更新提取文件。
        raise ValueError("House area extract does not cover all required PIN-years. Refresh fetch_house_area.py.")
    # 独栋使用按建筑外墙测量的建筑面积，公寓使用本单元面积。没有用整栋公寓楼的面积作分母。
    # 在独栋行选取建筑面积，公寓行则选取该单元的面积，单位均为平方英尺。
    area = tx.house_sqft.where(is_house, tx.unit_sqft)
    # 将面积转为数值，只保留有限正数；缺失、无穷或非正数不作单价的分母。
    tx["floor_area_sqft"] = pd.to_numeric(area, errors="coerce").where(lambda a: np.isfinite(a) & a.gt(0))
    # 为每笔成交记录面积口径，分别标注外墙测量建筑面积或公寓单元面积。
    tx["area_basis"] = np.where(is_house,"house_exterior_building_sqft","condo_unit_sqft")
    # 独栋沿用源表核验结果，公寓先设为已匹配，后续另标面积不全的公寓。
    tx["area_status"] = tx.house_area_status.where(is_house, "matched")
    # 将没有正数面积的公寓标记为单元面积缺失或无效，供后续报告统计。
    tx.loc[~is_house & tx.floor_area_sqft.isna(), "area_status"] = "missing_or_nonpositive_unit_sqft"
    # 只在公寓成交中查找整栋面积冲突，缺失冲突标记按未标记处理。
    building_conflict = ~is_house & tx.whole_building_conflict.fillna(False)
    # 为这类公寓记录写明面积不能用于算单价的具体原因。
    tx.loc[building_conflict,"area_status"] = "unit_at_least_whole_multihome_building"
    # 将不可信的单元面积置空，保留这笔交易的总价与成交笔数。
    tx.loc[building_conflict,"floor_area_sqft"] = np.nan
    # 将有效平方英尺数乘以精确换算系数，生成平方米面积。
    tx["floor_area_sqm"] = tx.floor_area_sqft * SQFT_TO_SQM
    # 搭售时分子为完整契约价（含附件价值），分母仅用住宅面积。
    # 用整份契约的成交总价除以住宅平方米数，得到每笔美元/平方米；空分母产生空单价。
    tx["price_per_sqm"] = tx.sale_price / tx.floor_area_sqm
    # 检查单价有数值的行是否恰好等于有平方米面积的行。
    assert tx.price_per_sqm.notna().equals(tx.floor_area_sqm.notna())
    # 验证一笔成交仍只有一行，并确认每一行都有面积检查结果。
    assert tx[DEED].is_unique and tx.area_status.notna().all()
    # 返回已整理的交易明细，删除临时公寓面积、独栋面积、原始状态和建筑冲突辅助列。
    return tx.drop(columns=["unit_sqft","house_sqft","house_area_status","whole_building_conflict"])


# 定义通用统计函数；调用处用 keys 决定按社区、年份、房型或其组合分组。
def summary(tx, keys):
    # 函数说明明确单价均值按有面积的逐笔交易等权计算。
    """同一口径用于全市、社区、年份和房型。单价均值中每笔有面积的成交权重相同。"""
    # 按指定键分组，用 as_index=False 让分组键在结果中仍是普通列。
    return tx.groupby(keys, as_index=False).agg(
        # 在各组内分别计算整套住宅成交总价的中位数与算术均值。
        median_sale_price=("sale_price","median"), mean_sale_price=("sale_price","mean"),
        # 用契约行数统计成交笔数，并对房型为 detached 的布尔值求和得到独栋笔数。
        sales_count=(DEED,"size"), detached_sales_count=("property_type",lambda s:s.eq("detached").sum()),
        # 类似地统计每组房型为 condo 的成交笔数。
        condo_sales_count=("property_type",lambda s:s.eq("condo").sum()),
        # 对“搭售附件”为真的行求和，得到含附件契约数。
        accessory_bundle_count=("bundled_accessory","sum"),
        # 对有效逐笔单价求算术平均，count 只统计非空单价，因此可同时看到该均价使用的笔数。
        mean_price_per_sqm=("price_per_sqm","mean"), price_per_sqm_count=("price_per_sqm","count"))


# 定义补齐分组函数：grid 是全部预期组合，metrics 是实际观测到的统计结果。
def on_grid(grid, metrics, keys):
    # 函数说明提醒零成交组合的计数填零，未观测到的价格留空。
    """保留所有社区和年份组合，零成交格仅将计数字段填零，价格保持空白。"""
    # 按键把统计量左连接到完整组合，验证两张表各自每个键都只出现一次。
    result = grid.merge(metrics, on=keys, how="left", validate="one_to_one")
    # 遍历需要填零的成交数、各房型笔数、搭售笔数和有面积笔数列。
    for col in ["sales_count","detached_sales_count","condo_sales_count","accessory_bundle_count","price_per_sqm_count"]:
        # 将这些计数列的缺失值补为零，并把结果转换成整数。
        result[col] = result[col].fillna(0).astype(int)
    # 用有单价的成交数除以成交总数计算面积覆盖率，零成交组合的分母留空。
    result["area_coverage_rate"] = result.price_per_sqm_count.div(result.sales_count.where(result.sales_count.gt(0)))
    # 把成交笔数在 1 至 9 之间的组合标为低成交量。
    result["low_sales_flag"] = result.sales_count.between(1,9)
    # 成交笔数为零的组合另设无成交标记。
    result["no_sales_flag"] = result.sales_count.eq(0)
    # 检查独栋笔数加公寓笔数恰好等于组内总成交数。
    assert (result.detached_sales_count + result.condo_sales_count).equals(result.sales_count)
    # 检查单价均值只在有效单价笔数为零时缺失。
    assert result.mean_price_per_sqm.isna().equals(result.price_per_sqm_count.eq(0))
    # 检查总价中位数只在该组无成交时缺失。
    assert result.median_sale_price.isna().equals(result.no_sales_flag)
    # 返回补齐组合、计数、价格及各类检查标记后的统计表。
    return result


# 定义导出函数，一并接收芝加哥成交、全县匹配结果、契约审计、社区名称及原始行数。
def export_results(tx, joined, docs, names, raw_count, bad_date, period_count):
    # 将范围从全市扩展到社区，固定主键仍为 community_area + year。
    # 将官方编号名称字典排序后转为两列表，使每个社区占一行。
    areas = pd.DataFrame(sorted(names.items()),columns=["community_area","community_name"])
    # 用研究年份建一张单列小表，用来生成完整的社区与年份组合。
    years = pd.DataFrame({"year":YEARS})
    # 用独栋和公寓两个房型建表，供补齐不同房型的统计格。
    types = pd.DataFrame({"property_type":["detached","condo"]})
    # cross 生成社区与年份的所有配对，即 77 × 4 个社区年度。
    grid = areas.merge(years,how="cross")
    # 把社区编号和年份合在一个列表里，作为年度表的联合主键。
    k = ["community_area","year"]
    # 直接从逐笔交易按社区年度汇总，再按完整网格补齐无成交组合。
    annual = on_grid(grid,summary(tx,k),k)
    # 将年度网格和两种房型配对，并按社区、年份、房型三个字段计算统计量。
    facet = on_grid(grid.merge(types,how="cross"),summary(tx,k+["property_type"]),k+["property_type"])
    # 对四年全部逐笔成交按社区重新汇总，得到每个社区一行的四年统计。
    pooled = on_grid(areas,summary(tx,["community_area"]),["community_area"])
    # 在四年汇总表中插入起始年份列，即所选年份中的最小值。
    pooled.insert(2,"period_start",min(YEARS))
    # 插入结束年份列，即所选年份中的最大值。
    pooled.insert(3,"period_end",max(YEARS))
    # 全市表同时显示四个年度及四年合并，分别报告总体、独栋、公寓。
    # 初始化列表，准备暂存各年度及四年合计的全市统计。
    city_rows = []
    # 循环处理四个年度的交易子集，最后再处理包含四年全部交易的子集。
    for label, frame in [(str(y),tx[tx.year.eq(y)]) for y in YEARS]+[("2022–2025",tx)]:
        # 为当前子集临时添加统一的 all 分组，合并计算两种住宅的总体统计。
        both = on_grid(pd.DataFrame({"property_type":["all"]}),summary(frame.assign(property_type_group="all"),["property_type_group"])
                       # 将临时分组列改名为 property_type，与后续房型分表使用同一组列。
                       .rename(columns={"property_type_group":"property_type"}),["property_type"])
        # 对同一个时期再分独栋和公寓统计，补齐两个房型行。
        separate = on_grid(types,summary(frame,["property_type"]),["property_type"])
        # 纵向拼接全房型和分房型的结果，每个时期有三行。
        cd = pd.concat([both,separate],ignore_index=True)
        # 将时期标签放在最左列，区分每年和四年合并结果。
        cd.insert(0,"period",label)
        # 把当前时期的三行统计加入列表。
        city_rows.append(cd)
    # 将各时期的全市统计拼成一张表，重建从零开始的索引。
    city = pd.concat(city_rows,ignore_index=True)
    # 检查年度、按房型拆分的年度、四年社区汇总分别是 308、616、77 行。
    assert len(annual)==308 and len(facet)==616 and len(pooled)==77
    # 将三张不同粒度统计表的总成交数分别与逐笔交易行数核对。
    assert len(tx)==annual.sales_count.sum()==facet.sales_count.sum()==pooled.sales_count.sum()
    # 核验逐笔非空单价数等于所有社区年度有效单价笔数之和。
    assert tx.price_per_sqm.count()==annual.price_per_sqm_count.sum()
    # 逐笔表保留更高面积精度，统计表导出美元至美分；覆盖率保留六位小数。
    # 将逐笔明细写成 CSV，日期使用统一年月日格式，浮点数输出八位小数。
    tx.to_csv(CLEAN/"housing_transactions_clean.csv",index=False,date_format="%Y-%m-%d",float_format="%.8f")
    # 为社区年度表及按房型拆分的年度表指定导出的文件名。
    for result, fname in [(annual,"housing_community_year"),(facet,"housing_community_year_by_type"),
                          # 同一列表还给四年社区汇总及全市统计指定文件名，使四张表可统一导出。
                          (pooled,"housing_community_medians_2022_2025"),(city,"housing_city_summary")]:
        # 逐一选取总价中位数、总价均值和平方米均价列。
        for col in ["median_sale_price","mean_sale_price","mean_price_per_sqm"]:
            # 将上述金额保留到两位小数，供 CSV 使用者直接阅读。
            result[col] = result[col].round(2)
        # 将面积覆盖率保留六位小数，以便小样本的比例仍可区分。
        result.area_coverage_rate = result.area_coverage_rate.round(6)
        # 用当前表对应的文件名写入 clean 目录，CSV 不额外保存行索引。
        result.to_csv(CLEAN/f"{fname}.csv",index=False)
    # 原文件按地块行计数，日期窗内再按契约审计；记录单位可防止把行数误当成交数。
    # 创建清洗报告的起始记录，先按“地块行”计原始总行数与坏日期行数。
    records = [("all","parcel_row","source_records",raw_count),("all","parcel_row","unparsed_date",bad_date),
               # 分别记录时间范围内的地块行数和不同契约数，并用单位列明确两者的区别。
               ("all","parcel_row","within_date_window",period_count),("all","deed","within_date_window",len(docs))]
    # 全县契约表按年份和处理结果分组，逐组取出契约数。
    for (year,status),num in docs.groupby(["year","disposition"]).size().items():
        # 把各年每种排除或纳入结果追加到清洗报告，明确单位是契约。
        records.append((str(year),"deed",status,num))
    # 为清洗记录添加年份、单位、步骤或结果、数量四个表头，并写出清洗报告。
    pd.DataFrame(records,columns=["year","unit","stage_or_disposition","count"]).to_csv(VALIDATION/"housing_cleaning_report.csv",index=False)
    # 建立列表，用于收集每个年份的一行地理匹配核验指标。
    qa=[]
    # 逐年处理全县符合交易条件的契约，f 表示该年份的全县记录。
    for year,f in joined.groupby("year"):
        # 从芝加哥明细中单独截取同一年份，供计算实际市内样本的指标。
        g=tx[tx.year.eq(year)]
        # 统计 Current 左连接标记为 both 的契约，即已找到当前地块 PIN 的契约。
        matched = f["_merge"].eq("both").sum()
        # 保存年份、全县合格契约数、匹配笔数及匹配率，比例保留六位小数。
        row=dict(year=year,eligible_county_deeds=len(f),current_pin_matched=matched,current_pin_match_rate=round(matched/len(f),6))
        # 遍历未匹配、市外、市内缺社区、位置未知及有社区编号这五种 Current 状态。
        for status in ["unmatched_pin","outside_chicago","city_area_missing","unknown_location","chicago_area"]:
            # 分别计算当前状态对应的契约笔数，字段名加上 current_ 前缀。
            row["current_"+status]=f.current_status.eq(status).sum()
        # 在报告行中加入依靠成交年份的历史地块表补回芝加哥社区的笔数。
        row.update(historical_chicago_recovered=g.geo_source.eq("historical_sale_year").sum(),
                   # 统计当前和历史信息综合核对后最终确认为市外的笔数。
                   final_outside_chicago=f.final_status.eq("outside_chicago").sum(),
                   # 统计最终既不能归入芝加哥社区也不能确定为市外的契约笔数。
                   final_unresolved=(~f.final_status.isin(["outside_chicago","chicago_area"])).sum(),
                   # 记录当年最终芝加哥成交数，及至少有一笔成交的不同社区数。
                   chicago_sales=len(g),community_areas_with_sales=g.community_area.nunique(),
                   # 统计最终市内成交中，有社区编号但市政名称存在矛盾的笔数。
                   current_municipality_conflicts=g.current_municipality_conflict.sum())
        # 核对每年的市内、市外、无法定位三类笔数之和等于全县合格契约数。
        assert row["final_outside_chicago"]+row["final_unresolved"]+len(g)==len(f)
        # 收集这一年份的地理匹配统计字典。
        qa.append(row)
    # 把逐年的地理核验指标拼表，并保存为匹配质量 CSV。
    pd.DataFrame(qa).to_csv(VALIDATION/"housing_matching_report.csv",index=False)
    # 按年、房型和面积状态分组，计数后生成命名为 sales_count 的数量列。
    tx.groupby(["year","property_type","area_status"]).size().rename("sales_count").reset_index().to_csv(
        # 将逐年分房型的面积核验笔数写成单独的 CSV，供检查单价分母。
        VALIDATION/"housing_area_quality.csv",index=False)
    # 将四年社区汇总和官方边界传给绘图函数，在图像目录生成社区地图。
    draw_community_map(pooled,BOUNDARIES,FIGURES)
    # 将全市逐笔成交明细传给分布图函数，输出成交总价分布 PNG。
    plot_price_distribution(tx,FIGURES/"housing_price_distribution.png")
    # 将全市统计返回给主程序，用于终端展示。
    return city


# 定义主流程，raw_dir 参数是存放原始县级成交和地块文件的目录。
def main(raw_dir):
    # 从原始文件按顺序重建清洗、地理匹配、面积匹配、价格统计和地图。
    # 固定日期语言环境为 C，以统一识别原始文件中的英文月份名称。
    locale.setlocale(locale.LC_TIME,"C")
    # 遍历住房缓存、清洗结果、核验报告和图片输出目录。
    for folder in (RAW,CLEAN,VALIDATION,FIGURES):
        # 创建这些目录及必要父目录，已存在时跳过创建。
        folder.mkdir(parents=True,exist_ok=True)
    # 在指定原始目录中拼出 20261125 成交 CSV 的文件名。
    sales_path = raw_dir/"Assessor_-_Parcel_Sales_20261125.csv"
    # 如果没有找到普通 CSV，就在下面改找同一版本的压缩包。
    if not sales_path.exists():
        # 通过通配符查找成交 ZIP，单元素解包要求恰好有一个文件匹配。
        (sales_path,) = raw_dir.glob("Assessor_-_Parcel_Sales_20261125*.zip")
    # 在同一目录中拼出当前地块快照 ZIP 的路径。
    universe = raw_dir/"Assessor_-_Parcel_Universe_(Current)_20261125.csv.zip"
    # 从社区要素的属性中选取官方编号转为整数作为字典键，对应的社区名作值。
    names = {int(f["properties"]["area_numbe"]):f["properties"]["community"]
             # 读取并解析 UTF-8 编码的边界 GeoJSON，对其中每个 features 地理要素建立编号名称对应关系。
             for f in json.loads(BOUNDARIES.read_text(encoding="utf-8"))["features"]}
    # 从县级成交文件取得目标时间段全部地块行，以及总行数和坏日期数。
    rows,raw_count,bad_date = read_period(sales_path)
    # 先读取公寓用途特征，再筛选完整契约，分别接收合格住宅和筛选审计表。
    eligible,docs = select_deeds(rows,condo_lookup())
    # 将合格住宅的 PIN 地理匹配到社区，分别保留市内明细与全县匹配结果。
    tx,joined = locate(eligible,universe,names)
    # 先给交易附上面积和单价，再生成各组统计、CSV、核验报告和地图。
    result = export_results(attach_areas(tx),joined,docs,names,raw_count,bad_date,len(rows))
    # 在终端打印时期、房型、成交数、总价中位数、每平方米均价及其有效笔数。
    print(result[["period","property_type","sales_count","median_sale_price","mean_price_per_sqm","price_per_sqm_count"]].to_string(index=False))


# 只有通过命令行直接执行本文件时，才启动下方参数处理和主流程。
if __name__ == "__main__":
    # 创建命令行参数解析器，并使用模块开头的说明字符串作为帮助描述。
    parser = argparse.ArgumentParser(description=__doc__)
    # 定义可选的 --raw-dir，转为路径对象；未指定时采用项目的默认原始数据目录。
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    # 解析实际参数，把用户目录简写 ~ 展开为绝对路径，然后调用主函数。
    main(parser.parse_args().raw_dir.expanduser().resolve())
