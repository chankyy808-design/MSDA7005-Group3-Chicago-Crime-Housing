# 模块说明字符串放在文件开头，可通过 __doc__ 读取；命令行帮助会显示这段任务说明。
"""Member 2 · 从全县住宅成交与地块快照生成芝加哥交易表、社区年度表和核验报告。"""


# 导入 Path，用 / 拼接跨平台文件路径，并检查文件是否存在。
from pathlib import Path
# 导入 contextmanager，让带 yield 的函数可以配合 with 使用并在退出时关闭文件。
from contextlib import contextmanager
# 导入 ZipFile，直接读取压缩包内部的 CSV。
from zipfile import ZipFile
# 导入 SHA-256 算法，计算历史地块查询缓存的文件指纹。
from hashlib import sha256
# 将数值计算库 NumPy 简写为 np，用它检查无穷值、划分价格区间。
import numpy as np
# 将表格处理库 pandas 简写为 pd，用它读 CSV、过滤行、连接表和分组统计。
import pandas as pd

# 导入 StringIO，将服务器返回的 CSV 文本包装成 pandas 可以读取的文件对象。
from io import StringIO
# 导入 urlencode，将查询条件中的空格、引号等编码为合法网址参数。
from urllib.parse import urlencode
# 导入 urlopen，用于向库克县开放数据接口请求历史地块记录。
from urllib.request import urlopen
# 导入绘图库，先设置绘图方式，再加载具体绘图工具。
import matplotlib
# 选择 Agg 图像后端，这样在没有图形界面的终端也可以保存 PNG。
matplotlib.use("Agg")

# 以当前脚本文件所在目录作为项目根目录，resolve() 将其转为完整路径。
ROOT = Path(__file__).resolve().parent
# 拼出原始住房数据目录，历史补查缓存也会保存在这里。
RAW = ROOT / "data" / "raw" / "housing"
# 指定清洗后的逐笔表和社区年度表的输出目录。
CLEAN = ROOT / "data" / "clean"
# 指定存放清洗报告和匹配报告的目录。
VALIDATION = ROOT / "output" / "validation"
# 指定存放成交价格分布图的目录。
FIGURES = ROOT / "output" / "figures"
# 列出分析的四个完整日历年，后续筛选和补齐年度行都用这份列表。
YEARS = [2022, 2023, 2024, 2025]
# range 的终点不包含 210；将 202 至 209 转为字符串，再用集合并集加入 234、278，得到独立住宅类别。
DETACHED = {str(i) for i in range(202, 210)} | {"234", "278"}
# 保存三个需逐个核查的官方排除标记，分别对应 365 天内同价重复、低价和契约类型。
FLAGS = ["sale_filter_same_sale_within_365", "sale_filter_less_than_10k", "sale_filter_deed_type"]
# 成交表先选取地块号、来源行号、类别、日期、总价和契约编号。
SALE_COLS = ["pin", "row_id", "class", "sale_date", "sale_price", "sale_document_num",
             # 加入契约类型、多地块标记和地块数，再用 + 把三个排除标记追加到待读字段列表。
             "sale_deed_type", "is_multisale", "num_parcels_sale"] + FLAGS
# 指定地块表所需的 PIN、税年及芝加哥社区编号和名称。
GEO_COLS = ["pin", "tax_year", "chicago_community_area_num", "chicago_community_area_name",
            # 同时读取社区边界数据年份、市政名称、税务市政名称及评估分区，供地理核验使用。
            "chicago_community_area_data_year", "municipality_name", "tax_municipality_name", "triad_name"]

# 此装饰器让 csv_stream 返回一个可用于 with 语句的文件管理器。
@contextmanager
# 定义统一的 CSV 打开方式，path 是原始文件的路径。
def csv_stream(path):
    # 用小写扩展名判断输入文件是否为 ZIP 压缩包。
    if path.suffix.lower() == ".zip":
        # 以只读方式打开 ZIP，退出 with 时关闭压缩包。
        with ZipFile(path) as archive:
            # 枚举包内文件名并筛出 CSV；(member,) 要求筛选后恰好有一个候选。
            (member,) = [s for s in archive.namelist() if s.lower().endswith(".csv")
                         # 排除 macOS 生成的 __MACOSX 元数据目录和以 ._ 开头的附带文件。
                         and not s.startswith("__MACOSX/") and not Path(s).name.startswith("._")]
            # 在压缩包内打开真正的 CSV 成员，无须把整份 CSV 解压到磁盘。
            with archive.open(member) as stream:
                # 把打开的成员文件流暂交给调用者；调用者退出后回到 with 收尾。
                yield stream
    # 扩展名不是 ZIP 时，将输入视为普通文件。
    else:
        # 用 rb 即二进制只读模式直接打开普通 CSV。
        with path.open("rb") as stream:
            # 把普通文件的流交给调用者，与压缩包分支使用相同接口。
            yield stream

# 定义分批读取函数，columns 是所需字段名列表。
def read_chunks(path, columns):
    # 通过前面的统一接口取得 CSV 文件流，兼容普通 CSV 和 ZIP。
    with csv_stream(path) as stream:
        # usecols 只读指定列，dtype 保留编号前导零，chunksize 每批十万行，yield from 逐批交出表格。
        yield from pd.read_csv(stream, usecols=columns, dtype="string", chunksize=100_000)

# 定义地块编号标准化函数，raw 是 pandas 的一列 PIN 文本。
def normalized_pin(raw):
    # PIN 接受无分隔的 14 位编号或带四个连字符的固定格式；整个过程以文本处理。
    # Official PIN14 or its conventional 2-2-3-3-4 dashed form. Never cast PIN to a number.
    # 去掉每个 PIN 两端的空白，保留前导零和编号内部的字符。
    cleaned = raw.str.strip()
    # 全字符串匹配 14 位数字或 2-2-3-3-4 分段格式；缺失编号的验证结果为 False。
    valid = cleaned.str.fullmatch(r"[0-9]{14}|[0-9]{2}-[0-9]{2}-[0-9]{3}-[0-9]{3}-[0-9]{4}", na=False)
    # where 将格式不合格的 PIN 置为缺失；str.replace 按字面删除合格 PIN 的连字符。
    return cleaned.where(valid).str.replace("-", "", regex=False)




# 用住宅 PIN 将合格成交左连接到完整的当前地块表。
def match_current(sales, universe_path, names):
    # 函数说明字符串指出这里先验证地块键，再保留所有交易的匹配状态。
    """检查 14 位 PIN，左连接完整 Current 地块表，并保留各种匹配状态。"""
    # 分批读取 Current 地块表所需列，随后合并为整张表并重建行索引。
    geo = pd.concat(read_chunks(universe_path, GEO_COLS), ignore_index=True)
    # 对地块表也采用同一套 PIN 清洗规则，使连接的两侧使用相同格式。
    geo["pin"] = normalized_pin(geo.pin)
    # 打印地块总行数、无效 PIN 数及重复 PIN 数，便于发现会影响匹配的问题。
    print("Universe rows", len(geo), "invalid PINs", geo.pin.isna().sum(), "duplicate PINs", geo.pin.duplicated().sum())
    # 要求地块表每一行都有 PIN 且每个 PIN 唯一，否则停止运行。
    assert geo.pin.notna().all() and geo.pin.is_unique
    # 检查地块表中所有已填写的税年均为 2026，并且确实出现该税年。
    assert set(geo.tax_year.dropna()) == {"2026"}
    # 取出原社区编号列，严格转为允许缺失的整数列 community_area；非数字会报错。
    geo["community_area"] = pd.to_numeric(geo.pop("chicago_community_area_num"), errors="raise").astype("Int64")
    # 只选出有编号的社区，提取编号和名称并去掉重复配对。
    areas = geo.loc[geo.community_area.notna(), ["community_area", "chicago_community_area_name"]].drop_duplicates()
    # 验证编号集合与官方对照表相同且共有 77 对，防止少社区或同一编号有多种名称。
    assert set(areas.community_area) == set(names) and len(areas) == 77

    # 定义名称比较函数，输入是一列待核对的社区名。
    def canonical(series):
        # 把名称转成大写，并移除英文字母和数字以外的字符，使空格与标点差异不会影响比较。
        return series.str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)

    # 将地块表实际使用的社区名标准化，转换为数组以逐项比较。
    assert (canonical(areas.chicago_community_area_name).to_numpy()
            # 按编号找到官方名称并作同样处理；.all() 要求全部名称对都一致。
            == canonical(areas.community_area.map(names)).to_numpy()).all()
    # 打印已分配社区的地块使用过哪些边界数据年份，供报告说明其时点。
    print("Community boundary source years", geo.loc[geo.community_area.notna(),"chicago_community_area_data_year"].unique())
    # 以 PIN 左连接保留所有成交；many_to_one 验证每个成交最多匹配一个地块，indicator 记录匹配来源。
    joined = sales.merge(geo, on="pin", how="left", validate="many_to_one", indicator=True)
    # 删除对独立地块大表的引用，后续使用合并表里的字段即可。
    del geo
    # 标记哪些交易从当前地块表获得了可用的社区编号。
    has_area = joined.community_area.notna()
    # 用 | 表示“或”：评估分区为 City 或市政名称为芝加哥时，视作市内证据。
    in_city = (joined.triad_name.eq("City") | joined.municipality_name.eq("CITY OF CHICAGO").fillna(False)
               # 同时把税务市政名称为芝加哥视作市内证据；缺失判断最终按 False 处理。
               | joined.tax_municipality_name.eq("CITY OF CHICAGO").fillna(False)).fillna(False)
    # 检查市政或税务市政名称中是否至少有一个已填写，先作为有市政依据的候选标记。
    outside = joined.municipality_name.notna() | joined.tax_municipality_name.notna()
    # 先将全部交易的初始匹配状态设为位置未知，再按下方证据逐步覆盖。
    joined["current_status"] = "unknown_location"
    # 有市政依据的记录先记为芝加哥市外；有市内证据的行将在下一步重新标记。
    joined.loc[outside, "current_status"] = "outside_chicago"
    # 有市内证据的交易改标为市内但社区待确定，等待进一步检查社区编号。
    joined.loc[in_city, "current_status"] = "city_area_missing"
    # 有官方社区编号的交易优先标为芝加哥社区成交，即使其他位置字段不一致。
    joined.loc[has_area, "current_status"] = "chicago_area"
    # 对完全未在当前地块表找到 PIN 的交易另行标记，使其与位置不明区分。
    joined.loc[joined["_merge"].eq("left_only"), "current_status"] = "unmatched_pin"
    # 准备标记同时具有社区编号和非空市政名称的记录，以查找市政矛盾。
    joined["current_municipality_conflict"] = (has_area & joined.municipality_name.notna()
                                             # 当市政名不是芝加哥却有社区编号时标记冲突；缺少证据记为 False。
                                             & joined.municipality_name.ne("CITY OF CHICAGO")).fillna(False)
    # 返回带有逐笔当前匹配状态及冲突标记的成交表。
    return joined



# 定义历史地块补查函数，参数是首次匹配结果和官方社区对照表。
def match_historical(joined, names):
    # 函数说明字符串指出按交易年份匹配历史记录，已有本地缓存时可离线运行。
    """按成交年的 PIN 查找需补查的地块，优先使用随包提供的官方查询缓存。"""
    # 指定保存县级历史接口查询结果的小型 CSV 缓存路径。
    hist_cache = RAW / "parcel_universe_historical_lookup.csv"
    # 在 Current 的状态中圈出需要补查的三类：PIN 未匹配、位置未知、市内但社区缺失。
    uncertain = joined.current_status.isin(["unmatched_pin", "unknown_location", "city_area_missing"])
    # 提取这些交易的 PIN 和成交年份，去掉重复组合，使同一地块同年只查一次。
    keys = joined.loc[uncertain, ["pin","year"]].drop_duplicates()
    # 指定向历史表请求的五列：地块号、年、评估分区、市政和社区号。
    HIST_COLS = ["pin", "year", "triad_name", "cook_municipality_name", "chicago_community_area_num"]
    # 保存库克县历史地块开放数据 API 的 CSV 接口地址。
    api = "https://datacatalog.cookcountyil.gov/resource/nj4t-kc8j.csv"
    # 仅当本地不存在历史查询缓存时，才发起网络查询。
    if not hist_cache.exists():
        # 准备一个列表来接收不同年份与批次的接口结果。
        retrieved = []
        # 将待查的 PIN－年份对按年分组，同一查询只涉及一个成交年份。
        for yr, group in keys.groupby("year"):
            # 对该年待查 PIN 排序，为分批请求建立稳定次序。
            pins = sorted(group.pin)
            # 以 45 为步长遍历起始位置，控制每批请求的 PIN 数量。
            for start in range(0, len(pins), 45):
                # 切出从 start 开始的至多 45 个 PIN，组成这一批次。
                batch = pins[start:start+45]
                # 以逗号拼接五个查询列名，并将本次响应行数上限设为 1000。
                query = {"$select": ",".join(HIST_COLS), "$limit": 1000,
                         # 构造筛选条件，把同一批带引号的 PIN 放入 IN 列表，同时限定成交年份。
                         "$where": f"year = '{yr}' and pin in (" + ",".join(f"'{p}'" for p in batch) + ")"}
                # 将参数编码后用问号连接到 API 地址，得到完整请求网址。
                url = api + "?" + urlencode(query)
                # 打开该网址，设置 90 秒超时；读完响应后由 with 负责关闭。
                with urlopen(url, timeout=90) as response:
                    # 读取响应的字节内容并按 UTF-8 解码，得到 CSV 文本。
                    data = response.read().decode("utf-8")
                # 将文本包装成类文件对象再读为字符串表格，保留 PIN 的前导零。
                part = pd.read_csv(StringIO(data), dtype="string")
                # 将当前请求得到的表追加到缓存候选列表中。
                retrieved.append(part)
        # 有结果批次就合并成一张表；没有待查批次时建立有相同表头的空表。
        history = pd.concat(retrieved, ignore_index=True) if retrieved else pd.DataFrame(columns=HIST_COLS)
        # 为缓存生成同目录的 .tmp 临时路径，避免直接写坏最终文件。
        hist_cache_tmp = hist_cache.with_suffix(".tmp")
        # 把历史结果先写入临时 CSV，index=False 避免额外导出行索引。
        history.to_csv(hist_cache_tmp, index=False)
        # 完整写入后用临时文件替换目标缓存，使下次可直接读取。
        hist_cache_tmp.replace(hist_cache)
    # 从缓存按文本读入历史记录，首次查询和以后复现走同一读取路径。
    history = pd.read_csv(hist_cache, dtype="string")
    # 将缓存里的年份从文本改为整数，和交易表的年份类型一致。
    history["year"] = pd.to_numeric(history.year, errors="raise").astype(int)
    # 重命名历史社区号与评估分区列，避免和当前地块表字段混淆。
    history = history.rename(columns={"chicago_community_area_num":"historical_area", "triad_name":"historic_triad",
                                      # 同时给历史市政名称列加上 historic 前缀，便于追踪来源。
                                      "cook_municipality_name":"historic_municipality"})
    # 严格将历史社区号转为允许空值的整数，错误格式会引发异常。
    history["historical_area"] = pd.to_numeric(history.historical_area, errors="raise").astype("Int64")
    # 要求所有非空历史社区号都能在官方名称字典中找到。
    assert history.historical_area.dropna().isin(names).all()
    # 验证历史表每个地块每年最多一行，避免一个成交连出多条记录。
    assert not history.duplicated(["pin","year"]).any()
    # 县级历史表可能没有某些 PIN；只采用本次确实请求的地块和年份。
    # The historical portal can omit keys. Only use historical rows for this run's requested keys.
    # 按 PIN 和年份内连接，筛出本轮待查且缓存实际返回的记录，并验证一对一。
    history = keys.merge(history, on=["pin","year"], how="inner", validate="one_to_one")
    # 历史表按 PIN 和年份左连接到成交表，保留所有交易，historical_join 标记是否查到。
    joined = joined.merge(history, how="left", on=["pin","year"], validate="many_to_one", indicator="historical_join")
    # 找出原社区为空、而历史社区有值的交易，这些记录可补回。
    recovered = joined.community_area.isna() & joined.historical_area.notna()
    # 建立与成交表共用行索引的字符串列，以缺失值初始化地理信息来源。
    joined["geo_source"] = pd.Series(pd.NA, index=joined.index, dtype="string")
    # 由 2026 当前地块表直接定位的成交记为 current_2026。
    joined.loc[joined.current_status.eq("chicago_area"), "geo_source"] = "current_2026"
    # 通过历史表补回社区的成交记为 historical_sale_year，便于单独统计。
    joined.loc[recovered, "geo_source"] = "historical_sale_year"
    # 保留已有的当前社区号，只用历史编号填补缺失值。
    joined["community_area"] = joined.community_area.fillna(joined.historical_area)
    # 通过官方编号字典将最终社区号映射为统一的社区名称。
    joined["community_name"] = joined.community_area.map(names)
    # 先复制当前地块匹配状态，作为确定最终结果的起点。
    joined["final_status"] = joined.current_status
    # 将成功补回社区号的交易状态改为已确定芝加哥社区。
    joined.loc[recovered,"final_status"] = "chicago_area"
    # 检查历史市政名有填写且不是芝加哥，作为判定历史市外记录的条件之一。
    hist_outside = (joined.historic_municipality.notna() & joined.historic_municipality.ne("CITY OF CHICAGO")
                    # 还须历史评估分区不是 City；缺失导致的未知结果转为 False。
                    & joined.historic_triad.ne("City")).fillna(False)
    # 对仍没有社区且历史资料支持市外的位置，明确写入最终市外状态。
    joined.loc[hist_outside & joined.community_area.isna(),"final_status"] = "outside_chicago"
    # 打印请求的唯一地块年度数、匹配到的历史行数和该缓存的 SHA-256，供复现核查。
    print("Historical query keys", len(keys), "returned rows", len(history), "SHA-256", sha256(hist_cache.read_bytes()).hexdigest())
    # 返回加入历史匹配信息、最终状态及地理来源的交易表。
    return joined



# 按年份绘制芝加哥独栋和公寓的成交总价分布。
def plot_price_distribution(transactions, destination):
    # 函数说明指出各年份直方图共用价格分箱和坐标尺度，便于比较。
    """Save yearly histograms of individual sale prices with shared bins and axes."""
    # 导入 pyplot 并取简称 plt，用它创建画布、添加子图及关闭图像。
    import matplotlib.pyplot as plt
    # 在此函数内导入 NumPy，下面会用它算中位数、划分价格箱和计数。
    import numpy as np
    # 导入三个刻度工具，分别自定义标签、选择合适的主刻度和取消次刻度。
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

    # 取出全部成交价并转为浮点数组，以统一计算整张图的价格范围。
    prices = transactions["sale_price"].to_numpy(dtype=float)
    # 检查数组是否为空、是否含无穷或缺失，以及是否存在小于等于零的价格。
    if not len(prices) or not np.isfinite(prices).all() or (prices <= 0).any():
        # 任一检查不通过就抛出异常；只有正的有限价格才能全部绘在对数轴上。
        raise ValueError("The chart requires positive, finite prices in all transaction rows.")
    # 按年份排序分组，把每年的组名和数据表保存为可重复遍历的列表。
    groups = list(transactions.groupby("year", sort=True))
    # 取最低价和最高价的常用对数，用于在对数尺度上设置横轴范围。
    lo, hi = np.log10(prices.min()), np.log10(prices.max())
    # 在对数刻度两端各留空白；取跨度的 2.5% 和 0.04 两者中的较大值。
    margin = max(0.04, (hi - lo) * 0.025)
    # 用 10 的幂把左右端点从对数空间还原成美元价格。
    xlim = (10 ** (lo - margin), 10 ** (hi + margin))
    # 按等比间距生成 61 个边界点，即 60 个对数宽度相同的价格区间。
    edges = np.geomspace(*xlim, 61)

    # 每个分箱用当年成交百分比表示，从而可以比较总笔数不同的年份。
    # Percent per bin makes years comparable even when their sample sizes differ.
    # 准备保存各年度的原始价格和分箱百分比，供之后绘制子图。
    years = []
    # 遍历前面按年份排好的每组数据，分别计算当年的价格分布。
    for year, frame in groups:
        # 取该年明细里的成交价，统一为浮点数数组。
        sales = frame["sale_price"].to_numpy(dtype=float)
        # 使用共同的箱边界计算各箱成交数；下划线表示无需再保存函数返回的边界。
        counts, _ = np.histogram(sales, bins=edges)
        # 用分箱笔数除以当年全部成交笔数并乘 100，得到各价格区间的成交占比。
        shares = counts * (100.0 / len(sales))
        # 保存年份、当年价格数组及各箱占比，后面可以直接绘图。
        years.append((year, sales, shares))
    # 在每年的最高分箱占比中再取最大值，确定所有年份共用的纵轴高度。
    peak = max(shares.max() for _, _, shares in years)
    # 根据峰值选择便于阅读的纵轴刻度，以 1、2、2.5、5、10 的倍数作为候选步长。
    y_ticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(0, peak)
    # 为最高柱留 8% 空间，并确保最高选定刻度也能显示。
    y_max = max(peak * 1.08, y_ticks[-1])

    # 定义美元标签格式函数，value 是刻度值，第二个位置参数是绘图库附带的刻度位置。
    def tick_price(value, _=None):
        # 达到一百万美元的刻度进入以百万为单位的分支。
        if value >= 1_000_000:
            # 把美元数除以一百万，加上 $ 和 M；g 格式会省去无用的小数零。
            return f"${value / 1_000_000:g}M"
        # 其余刻度中，达到一千美元的进入千元分支。
        if value >= 1_000:
            # 把美元数除以一千，加上 $ 和 k 作为横轴标签。
            return f"${value / 1_000:g}k"
        # 不足一千美元的刻度直接用美元金额显示。
        return f"${value:g}"

    # 构造主刻度候选列表，每个候选值等于所选系数乘以 10 的整数次幂。
    major_ticks = [factor * 10.0 ** power
                   # 从横轴下限对数向下取整到上限向上取整，遍历可能涉及的每个十倍数量级。
                   for power in range(int(np.floor(lo - margin)), int(np.ceil(hi + margin)) + 1)
                   # 对每个数量级各取 1 倍和 3 倍的位置，例如一万美元和三万美元。
                   for factor in (1, 3)
                   # 仅保留实际横轴左右边界之内的刻度。
                   if xlim[0] <= factor * 10.0 ** power <= xlim[1]]
    # 如果主刻度超过十个，标签会太密，接下来减少刻度个数。
    if len(major_ticks) > 10:
        # 只保留对数近似整数的刻度，即 10 的整数次幂，去掉每个数量级的 3 倍位置。
        major_ticks = [v for v in major_ticks if np.isclose(np.log10(v), round(np.log10(v)))]

    # 将深色文字、辅助文字与网格线的十六进制色值分别命名，保证样式一致。
    ink, muted, grid = "#182E3A", "#455C67", "#CCD8DC"
    # 定义轮廓及端点的蓝绿色、直方图的浅填充色和中位线的橙色。
    teal, fill, orange = "#086E70", "#A6D4D0", "#A34718"
    # 建立一列年度子图，共享横轴；squeeze=False 保证即使只有一年也使用二维子图数组。
    fig, axes = plt.subplots(len(years), 1, sharex=True, squeeze=False,
                             # 指定图宽 11.3 英寸，图高随年份数增加，为每年一行保留空间。
                             figsize=(11.3, 2.75 + 1.05 * len(years)))
    # 调整整张图的四边留白与子图行距，给标题、年份注释和脚注留出位置。
    fig.subplots_adjust(left=0.10, right=0.78, top=0.79, bottom=0.17, hspace=0.30)
    # 在画布比例坐标 (0.065, 0.945) 放置左对齐的全图标题。
    fig.text(0.065, 0.945, "Chicago home sale prices", ha="left",
             # 标题按顶部对齐，以 22 号粗体和深色显示。
             va="top", fontsize=22, fontweight="bold", color=ink)
    # 在画布标题下方写明每个对数分箱所示的是当年成交占比。
    fig.text(0.065, 0.872, "Share of each year’s sales in evenly spaced log-price bins",
             # 为副标题选择较小字号和辅助文字颜色。
             fontsize=11, color=muted)
    # 将子图第一列与各年的数据一一配对，在对应子图里绘制该年分布。
    for ax, (year, sales, shares) in zip(axes[:, 0], years):
        # 计算当前年份所有逐笔成交的中位数，供虚线和注释使用。
        median = np.median(sales)
        # 把本年子图的横轴设为对数尺度。
        ax.set_xscale("log")
        # 将共同价格区间的两个端点传给子图，使每一年横向范围一致。
        ax.set_xlim(*xlim)
        # 纵轴从零到统一的最高百分比，使年度分布高度可直接比较。
        ax.set_ylim(0, y_max)
        # 让刻度和辅助网格绘制在数据图形下方。
        ax.set_axisbelow(True)
        # 只显示从零到当前纵轴上限之间的选定刻度。
        ax.set_yticks([t for t in y_ticks if 0 <= t <= y_max])
        # 给纵轴数值后加百分号；数据已经是百分数，因此无须再乘 100。
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        # 沿纵轴刻度绘制细横线，帮助读出各分箱所占的百分比。
        ax.grid(axis="y", color=grid, linewidth=0.6)
        # 以共同箱边界及该年的占比绘制填充阶梯直方图，并指定填充色与边线。
        ax.stairs(shares, edges, fill=True, facecolor=fill, edgecolor=teal, linewidth=1.1)
        # 在该年的中位成交价处画一条橙色竖线，短划线样式便于辨认。
        ax.axvline(median, color=orange, lw=1.6, ls=(0, (3, 2)))
        # 在水平轴基线的两个位置绘制圆点，分别标出实际最低和最高成交价。
        ax.plot([sales.min(), sales.max()], [0, 0], 'o', ms=4.5, color=teal,
                # 去掉圆点边线并允许它们跨出子图边缘，以免基线上的端点被截掉。
                markeredgewidth=0, clip_on=False)
        # 隐藏左、右和顶部三条边框以减少装饰线。
        ax.spines[["left", "right", "top"]].set_visible(False)
        # 将底部边框设为与网格线一致的浅色。
        ax.spines["bottom"].set_color(grid)
        # 同时设置横纵轴标签大小、颜色和间距，并隐藏刻度短线。
        ax.tick_params(axis="both", labelsize=9, colors=muted, length=0, pad=5)
        # 取消对数横轴默认的细分刻度，只保留手工选定的主刻度。
        ax.xaxis.set_minor_locator(NullLocator())
        # 在子图右侧写年份；transAxes 以子图宽高为 1，横坐标超过 1 表示图外。
        ax.text(1.035, 0.88, str(int(year)), transform=ax.transAxes, color=ink,
                # 将右侧年份改为 14 号粗体，按文字顶部对齐。
                fontsize=14, fontweight="bold", va="top")
        # 在年份下方写出该年成交笔数，并用千位逗号分隔数字。
        ax.text(1.035, 0.52, f"{len(sales):,} sales", transform=ax.transAxes,
                # 将笔数注释设为辅助色、10.5 号字并顶部对齐。
                color=muted, fontsize=10.5, va="top")
        # 在右侧第三行写出中位价，采用美元、千位逗号及零位小数格式。
        ax.text(1.035, 0.20, f"${median:,.0f} median", transform=ax.transAxes,
                # 将中位价注释设为橙色，与子图中的中位虚线对应。
                color=orange, fontsize=10.5, va="top")
    # 取二维子图数组的最后一行第一列，作为统一横轴标签所在位置。
    bottom = axes[-1, 0]
    # 在底部子图设置筛选好的价格主刻度位置。
    bottom.set_xticks(major_ticks)
    # 让底部横轴使用前面定义的美元格式，显示 k、M 等单位。
    bottom.xaxis.set_major_formatter(FuncFormatter(tick_price))
    # 给底部横轴写上标题，说明成交价以名义美元计，并使用对数尺度。
    bottom.set_xlabel("Recorded sale price in nominal US dollars (log scale)",
                      # 设置轴标题的颜色、与刻度标签的距离及字号。
                      color=ink, labelpad=8, fontsize=10.5)
    # 在画布底部添加图注，解释圆点代表成交极值，虚线代表年度中位价。
    fig.text(0.065, 0.045, "Dots mark the lowest and highest qualifying sales. Dashed lines mark yearly medians.",
             # 为图注应用辅助文字颜色和较小字号。
             color=muted, fontsize=9.5)
    # 以 180 dpi 写入图像文件，紧凑裁边时保留 0.22 英寸留白，背景为白色。
    fig.savefig(destination, dpi=180, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    # 保存完成后关闭画布，释放本次绘图占用的资源。
    plt.close(fig)
