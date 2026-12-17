# 原第 1 行　模块说明。这个文件负责把 77 个社区的成交价中位数画成地图，同时在右边列出具体价格。
"""Draw Chicago's 77 community areas and a companion table of median prices."""

# 原第 3 行　导入 Path，用它拼接输出目录和文件名，在 Windows 和 macOS 上都能使用。
from pathlib import Path
# 原第 4 行　导入 json，让程序能够读取记录社区边界的 GeoJSON 文本。
import json

# 原第 6 行　把 Matplotlib 简称为 mpl，后面用来临时设置字体和 PDF 的文字格式。
import matplotlib as mpl
# 原第 7 行　把绘图接口简称为 plt，用它创建和关闭整张图。
import matplotlib.pyplot as plt
# 原第 8 行　导入 Line2D，用于画图中的水平线和地图与表格之间的分隔线。
from matplotlib.lines import Line2D
# 原第 9 行　PathPatch 把一块社区边界变成可填色图形，Rectangle 画图例中的矩形色块。
from matplotlib.patches import PathPatch, Rectangle
# 原第 10 行　这里的 Path 表示绘图路径。改名为 MapPath，以便和上面表示文件路径的 Path 区分。
from matplotlib.path import Path as MapPath
# 原第 11 行　把 NumPy 简称为 np，用它批量计算坐标、距离网格和价格分组。
import numpy as np
# 原第 12 行　把 pandas 简称为 pd，用它处理社区表和检查价格是否缺失。
import pandas as pd
# 原第 13 行　导入距离变换函数，后面用来寻找适合放社区编号的内部位置。
from scipy.ndimage import distance_transform_edt


# 原第 16 行　设定六个美元价格分界点，划出七个价格档。数字中的下划线只方便阅读。
PRICE_CUTOFFS = (150_000, 200_000, 250_000, 300_000, 350_000, 450_000)
# 原第 17 行　给七个价格档分别指定颜色。位置越往后，表示的价格档越高。
PRICE_COLORS = ("#eff5dc", "#d6e8bc", "#a4d5b4", "#70bcb0", "#369b9d", "#216f82", "#17475e")
# 原第 18 行　开始列出图例文字。k 表示千美元，$150k–<200k 表示至少 15 万且低于 20 万美元。
BIN_LABELS = ("< $150k", "$150k–<200k", "$200k–<250k", "$250k–<300k",
              # 原第 19 行　接着列出其余价格档，最后一个标签表示没有符合条件的成交。
              "$300k–<350k", "$350k–<450k", "$450k or more", "No sales")
# 原第 20 行　没有成交的社区统一填灰色。
MISSING_COLOR = "#c0c4c8"
# 原第 21 行　设定标题和主要文字的深色。
INK = "#142d3a"
# 原第 22 行　设定介绍、注释等次要文字的颜色。
MUTED = "#4d656c"
# 原第 23 行　设定社区边界和图例色块轮廓线的颜色。
OUTLINE = "#54676b"


# 原第 26 行　定义坐标转换函数。ring 是围成一圈的经纬度点，通常首尾是同一个点。
def _project_ring(ring):
    # 原第 27 行　这段函数说明指出，转换得到的是以芝加哥纬度估算的局部公里坐标。
    """Convert longitude and latitude to local kilometres at Chicago's latitude."""
    # 原第 28 行　将点列表转成浮点数数组。冒号表示保留全部点，:2 只取经度和纬度两列。
    lon_lat = np.asarray(ring, dtype=float)[:, :2]
    # 原第 29 行　选择芝加哥附近的经纬度作为局部原点，经度在前，纬度在后。
    centre = np.array([-87.75, 41.84])
    # 原第 30 行　计算当地经度和纬度每一度大约对应多少公里。经度长度随纬度变化，因此乘以纬度的余弦。
    km_per_degree = np.array([111.32 * np.cos(np.deg2rad(centre[1])), 111.32])
    # 原第 31 行　各点先减去原点，再逐列乘以换算系数，得到相对原点的东西、南北距离。
    return (lon_lat - centre) * km_per_degree


# 原第 34 行　定义一个函数，为闭合边界计算带正负号的面积，用正负号区分点的排列方向。
def _signed_area(ring):
    # 原第 35 行　转置坐标数组并拆开，x 存所有横坐标，y 存所有纵坐标。
    x, y = ring.T
    # 原第 36 行　按相邻顶点用鞋带公式累加得到面积。点顺序反过来，面积的符号也会反转。
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


# 原第 39 行　定义函数，给一个可能包含几块分离地块的社区寻找编号放置点。
def _interior_label_point(polygons):
    # 原第 40 行　函数说明指出，应在最大的一块内部找留白充足的位置。
    """Find an interior point with room for a label on the largest polygon."""
    # 原第 41 行　比较每块地的外圈面积绝对值，选出最大的一块，避免把编号放在小飞地上。
    largest = max(polygons, key=lambda poly: abs(_signed_area(poly[0])))
    # 原第 42 行　取出这块地的外边界。其余边界圈表示内部的孔洞。
    outer = largest[0]
    # 原第 43 行　分别取最小横纵坐标，再向外多留 0.08 公里，作为搜索框起点。
    minimum = outer.min(axis=0) - 0.08
    # 原第 44 行　分别取最大横纵坐标，向外留同样的余量，作为搜索框终点。
    maximum = outer.max(axis=0) + 0.08
    # 原第 45 行　每隔 0.05 公里取一个横坐标，构成约 50 米间距的搜索网格。
    x = np.arange(minimum[0], maximum[0] + 0.05, 0.05)
    # 原第 46 行　用同样的间距取一列纵坐标。
    y = np.arange(minimum[1], maximum[1] + 0.05, 0.05)
    # 原第 47 行　将横、纵坐标配对成二维网格，xx 和 yy 分别保存各网格点的横、纵坐标。
    xx, yy = np.meshgrid(x, y)
    # 原第 48 行　将网格铺平成一维序列，再把横纵坐标合成两列，每行对应一个待检查的位置。
    points = np.column_stack((xx.ravel(), yy.ravel()))
    # 原第 49 行　测试每个位置是否在外边界里面，得到一组 True 或 False。
    inside = MapPath(outer).contains_points(points)
    # 原第 50 行　依次处理这块地内部的每一个孔洞。
    for hole in largest[1:]:
        # 原第 51 行　波浪号将孔洞内外的真假值反转，&= 只保留位于边界内且不在该孔洞中的点。
        inside &= ~MapPath(hole).contains_points(points)
    # 原第 52 行　把真假值恢复成网格形状，计算每个内部点到最近外部网格点的距离。
    distances = distance_transform_edt(inside.reshape(xx.shape))
    # 原第 53 行　先找距离最大的那个点，再把它的一维位置换成网格的行号、列号。
    row, column = np.unravel_index(np.argmax(distances), distances.shape)
    # 原第 54 行　用列号查横坐标，用行号查纵坐标，返回编号放置点。
    return x[column], y[row]


# 原第 57 行　定义函数，将一个多边形、填充颜色和缺价标记组合成 Matplotlib 的图形对象。
def _polygon_patch(polygon, color, missing):
    # 原第 58 行　下方的英文说明解释，为了让孔洞保持空白，外圈和内圈的顶点排列方向要相反。
    # Opposite winding of exterior and interior rings leaves holes unfilled.
    # 原第 59 行　建立空列表，准备保存这个多边形的外圈和内圈绘图路径。
    paths = []
    # 原第 60 行　遍历每个圈。同时得到圈的位置 index 和构成这个圈的坐标 ring。
    for index, ring in enumerate(polygon):
        # 原第 61 行　检查圈的方向。第一个圈是外圈，应为正面积，其余内圈应为负面积。
        if (_signed_area(ring) > 0) != (index == 0):
            # 原第 62 行　发现方向不合预期时，倒序读取顶点，翻转这个圈的方向。
            ring = ring[::-1]
        # 原第 63 行　给顶点配上绘图指令。先移动到起点，再用直线连接中间各点，最后闭合图形。
        codes = [MapPath.MOVETO] + [MapPath.LINETO] * (len(ring) - 2) + [MapPath.CLOSEPOLY]
        # 原第 64 行　把坐标和这些指令组成一条路径，加入列表。
        paths.append(MapPath(ring, codes))
    # 原第 65 行　把各圈拼成一个多边形图形，开始设定其外观，并使用传入的社区填充色。
    return PathPatch(MapPath.make_compound_path(*paths), facecolor=color,
                     # 原第 66 行　接着设置边界线颜色、粗细和圆形接角，使地图轮廓清晰。
                     edgecolor=OUTLINE, linewidth=0.45, joinstyle="round",
                     # 原第 67 行　如果缺少中位数，在该区加斜线纹理；有价格时只保留普通填充。
                     hatch="////" if missing else None)


# 原第 70 行　定义函数，在画布 fig 上根据边界 features 和社区汇总表 areas 绘制分区地图。
def _draw_boundaries(fig, features, areas):
    # 原第 71 行　在整张图的左侧开辟地图区域。四个数依次指定左边距、下边距、宽度和高度，均占整图的相应比例。
    ax = fig.add_axes([0.018, 0.185, 0.32, 0.657])
    # 原第 72 行　设置横纵方向使用相同的比例尺，避免图形被压扁或拉长。
    ax.set_aspect("equal")
    # 原第 73 行　隐藏地图坐标轴、刻度和外框。
    ax.axis("off")
    # 原第 74 行　列出空间较窄的几个社区编号，画数字时会为它们使用较小的字号。
    small_labels = {33, 34, 36, 37, 47}
    # 原第 75 行　每次取出 GeoJSON 中一个社区的边界记录。
    for feature in features:
        # 原第 76 行　提取官方编号 area_numbe 并转成整数，以便和社区表的整数编号匹配。
        area_id = int(feature["properties"]["area_numbe"])
        # 原第 77 行　用当前社区编号直接查表，取得它的成交价中位数。
        price = areas.at[area_id, "median_sale_price"]
        # 原第 78 行　标记中位数是否缺失，后续用它决定是否显示灰色斜线。
        missing = pd.isna(price)
        # 原第 79 行　查出房价所在的价格档。等于门槛时进入较高档，缺价时用 -1 作标记。
        bin_index = -1 if missing else np.searchsorted(PRICE_CUTOFFS, price, side="right")
        # 原第 80 行　缺价就取灰色，否则按价格档从配色列表中取出一种颜色。
        color = MISSING_COLOR if missing else PRICE_COLORS[bin_index]
        # 原第 81 行　提取这条社区记录的几何信息，其中有边界类型和顶点坐标。
        geometry = feature["geometry"]
        # 原第 82 行　从几何信息中取出实际的坐标序列。
        coordinates = geometry["coordinates"]
        # 原第 83 行　判断社区边界是否只有一个多边形。
        if geometry["type"] == "Polygon":
            # 原第 84 行　只有一块时，在外面包一层列表，使后续循环也可以像处理多块边界那样处理它。
            coordinates = [coordinates]
        # 原第 85 行　如果既不是单个多边形，也不是多个多边形的集合，就进入错误处理。
        elif geometry["type"] != "MultiPolygon":
            # 原第 86 行　提示哪一个社区的边界类型不适合用这段程序绘制。
            raise ValueError(f"Expected a polygon boundary for area {area_id}.")
        # 原第 87 行　遍历每一块边界的每一个闭合圈，将其中经纬度转换为局部公里坐标。
        polygons = [[_project_ring(ring) for ring in polygon] for polygon in coordinates]
        # 原第 88 行　如果社区有多块分离的地，逐块绘制。
        for polygon in polygons:
            # 原第 89 行　使用刚才选择的颜色和缺价状态制作图形，然后加到地图坐标区。
            ax.add_patch(_polygon_patch(polygon, color, missing))
        # 原第 90 行　从社区的所有地块中选出一个放官方编号的内部坐标。
        x, y = _interior_label_point(polygons)
        # 原第 91 行　把社区编号写在该位置，文字水平和垂直居中，字体加粗。
        ax.text(x, y, str(area_id), ha="center", va="center", fontweight="bold",
                # 原第 92 行　深色的两个最高价格档用白字，其他区域用深色字，使编号容易看清。
                color="white" if bin_index >= 5 else "#142e35",
                # 原第 93 行　给较窄社区使用 8 号字，其他社区使用 9 号字；较高的绘制层级使文字盖在色块上方。
                fontsize=8 if area_id in small_labels else 9, zorder=3)
    # 原第 94 行　根据已经画出的所有边界，自动计算能容纳整座城市的显示范围。
    ax.autoscale_view()
    # 原第 95 行　在四周补充少量空隙，使边界与地图边缘略有距离。
    ax.margins(0.008)


# 原第 98 行　定义写文字的通用函数。可指定位置、内容、字号，也可更改默认颜色、粗细和对齐方向。
def _text(fig, x, y, text, size, color=INK, bold=False, align="left"):
    # 原第 99 行　在整张图上的指定位置写入文字，传入字号、颜色与水平对齐方式。
    fig.text(x, y, text, fontsize=size, color=color, ha=align,
             # 原第 100 行　继续设置字体粗细，并用整张画布的相对坐标定位，左下角是 (0, 0)，右上角是 (1, 1)。
             fontweight="bold" if bold else "normal", transform=fig.transFigure)


# 原第 103 行　定义画水平分隔线的函数，起止横坐标各自指定，两端共用一个纵坐标。
def _line(fig, x1, x2, y, color, width=0.65):
    # 原第 104 行　创建一条给定颜色和线宽的水平线，并按整张画布的相对坐标放到图里。
    fig.add_artist(Line2D([x1, x2], [y, y], c=color, lw=width, transform=fig.transFigure))


# 原第 107 行　定义图例函数，用价格说明和色块帮助读图。
def _draw_legend(fig):
    # 原第 108 行　在地图下方写入加粗的图例标题“成交价中位数”。
    _text(fig, 0.029, 0.147, "Median sale price", 12, bold=True)
    # 原第 109 行　按图例顺序遍历八个标签，同时取得从 0 开始的位置编号。
    for index, label in enumerate(BIN_LABELS):
        # 原第 110 行　除以 4 的余数决定色块位于哪一列，每行最多放四个。
        x = 0.029 + (index % 4) * 0.079
        # 原第 111 行　整除 4 的结果决定色块位于第一行还是第二行。
        y = 0.111 - (index // 4) * 0.033
        # 原第 112 行　最后一个标签的位置等于七种价格颜色的数量，单独标记它代表无成交。
        missing = index == len(PRICE_COLORS)
        # 原第 113 行　在整张画布的相对坐标 (x, y) 处建立矩形，并指定色块宽度和高度。
        fig.add_artist(Rectangle((x, y), 0.009, 0.015, transform=fig.transFigure,
                                 # 原第 114 行　用 fc 设置矩形内部颜色，最后一个矩形为灰色，其余矩形按价格档取色。
                                 fc=MISSING_COLOR if missing else PRICE_COLORS[index],
                                 # 原第 115 行　设置色块边框和线宽，只给无成交色块加上与地图一致的斜线纹理。
                                 ec=OUTLINE, lw=0.5, hatch="////" if missing else None))
        # 原第 116 行　在色块右侧留一点间隔，写出它的价格范围或无成交说明。
        _text(fig, x + 0.012, y + 0.001, label, 8.9)


# 原第 119 行　定义函数，把社区名称转换为适合展示的大小写。
def _display_name(area_id, name):
    # 原第 120 行　为 McKinley Park 和 O’Hare 单独保留惯用拼写，其他社区名按单词首字母大写处理。
    return {59: "McKinley Park", 76: "O’Hare"}.get(area_id, name.title())


# 原第 123 行　定义地图右侧的价格对照表，按编号列出所有社区。
def _draw_price_table(fig, areas):
    # 原第 124 行　画一条横坐标相同的竖线，隔开左边地图和右边表格，并设定颜色与粗细。
    fig.add_artist(Line2D([0.351, 0.351], [0.072, 0.835], c="#cedbdb", lw=0.8,
                          # 原第 125 行　指定这条竖线的位置采用整张画布的相对坐标。
                          transform=fig.transFigure))
    # 原第 126 行　在右侧表格上方写入“各社区成交价中位数”的标题。
    _text(fig, 0.364, 0.824, "Median price by community area", 18, bold=True)
    # 原第 127 行　在表格右上角写明社区编号和地图编号一致，文字向右对齐。
    _text(fig, 0.974, 0.825, "Numbers correspond to map labels", 11, MUTED, align="right")
    # 原第 128 行　表格分成三栏，依次取得每栏的序号和左侧起点。
    for column, start in enumerate((0.364, 0.572, 0.78)):
        # 原第 129 行　当前栏的右边缘位于起点右侧 0.195 个图宽，金额将在此对齐。
        end = start + 0.195
        # 原第 130 行　在当前一栏左侧写上社区编号的表头 ID。
        _text(fig, start, 0.781, "ID", 10, MUTED, bold=True)
        # 原第 131 行　向右留出编号的位置，再写社区名的表头。
        _text(fig, start + 0.022, 0.781, "Community", 10, MUTED, bold=True)
        # 原第 132 行　在本栏右端写上美元中位数的表头并向右对齐。
        _text(fig, end, 0.781, "Median (USD)", 10, MUTED, bold=True, align="right")
        # 原第 133 行　在这一栏的表头下方画一条分隔线。
        _line(fig, start, end, 0.77, "#8ca7a9")
        # 原第 134 行　根据栏目编号按位置截取最多 26 行，77 个社区依次分为 26、26、25 行。
        entries = areas.iloc[26 * column:26 * (column + 1)]
        # 原第 135 行　遍历该栏的记录，同时取得栏内行号、社区编号和该行的其他数据。
        for row, (area_id, entry) in enumerate(entries.iterrows()):
            # 原第 136 行　按行号向下移动，计算这条记录应放置的高度。
            y = 0.746 - row * 0.0261
            # 原第 137 行　在该行左侧写出官方编号，供读者回到地图上查找。
            _text(fig, start, y, str(area_id), 10, "#647a7f")
            # 原第 138 行　把社区名转换为规范的展示拼写，写在编号右侧。
            _text(fig, start + 0.022, y, _display_name(area_id, entry.community_name), 11.2)
            # 原第 139 行　取出这条记录的中位数供本行显示。
            price = entry.median_sale_price
            # 原第 140 行　缺价时显示 No sales，否则显示带美元符号、千位逗号和零位小数的价格。
            value = "No sales" if pd.isna(price) else f"${price:,.0f}"
            # 原第 141 行　把结果放在金额列并右对齐，缺价文字用灰色，数值用主文字色。
            _text(fig, end, y, value, 11.2, "#6c7375" if pd.isna(price) else INK, align="right")
            # 原第 142 行　每填完五行就考虑加入分隔线，并避免在第 26 行末尾另加一条线。
            if (row + 1) % 5 == 0 and row != 25:
                # 原第 143 行　在该组数据下方画浅细线，方便视线横向对齐名称与价格。
                _line(fig, start, end, y - 0.007, "#dce5e4", 0.53)


# 原第 146 行　定义函数，从汇总表中读取统一的统计年份；缺少年份列时可以使用给定默认值。
def _period_year(areas, field, default):
    # 原第 147 行　检查汇总表是否包含指定年份列。
    if field not in areas:
        # 原第 148 行　没有该列时直接返回默认年份。
        return default
    # 原第 149 行　有该列时将所有值转换为数字，遇到不能转换的内容就报错。
    values = pd.to_numeric(areas[field], errors="raise")
    # 原第 150 行　检查年份列是否含空值、是否混有多个年份，以及该年是否为整数。
    if values.isna().any() or values.nunique() != 1 or values.iloc[0] % 1 != 0:
        # 原第 151 行　如果整张表无法确定一个统一的整数年份，就指出具体是哪一列有问题。
        raise ValueError(f"{field} must specify one whole year for the pooled sample.")
    # 原第 152 行　通过检查后，将这一列的首个值转成整数，作为整张表的年份。
    return int(values.iloc[0])


# 原第 155 行　定义函数，生成图底部的样本总量和无成交社区说明。
def _coverage_note(areas, start, end):
    # 原第 156 行　汇总所有社区的成交套数，并用千位分隔符显示总数。
    note = f"{areas.sales_count.sum():,} qualifying sales."
    # 原第 157 行　只取成交次数等于零的社区，保留它们的名称和编号。
    empty = areas.loc[areas.sales_count == 0]
    # 原第 158 行　检查是否每个社区至少有一笔成交。
    if len(empty) == 0:
        # 原第 159 行　如果全部都有成交，返回说明全市 77 个社区都有观察值的文字。
        return note + " All 77 areas had qualifying sales."
    # 原第 160 行　判断是否恰好只有一个社区没有成交。
    if len(empty) == 1:
        # 原第 161 行　从索引读取这个零成交社区的官方编号。
        area_id = empty.index[0]
        # 原第 162 行　从该行取社区名，再用展示函数处理专名拼写。
        name = _display_name(area_id, empty.iloc[0].community_name)
        # 原第 163 行　将总成交数、无成交社区编号和名称以及统计起止年份组合成图注。
        return note + f" Area {area_id} ({name}) had no qualifying sales in {start}–{end}."
    # 原第 164 行　如果多个社区都没有成交，只写出这些社区的数量和统计期间。
    return note + f" {len(empty)} areas had no qualifying sales in {start}–{end}."


# 原第 167 行　定义对外使用的绘图入口，三个参数分别是社区价格汇总表、社区边界文件路径和输出目录。
def draw_community_map(summary, geojson_path, output_dir):
    # 原第 168 行　函数说明的开头交代用途，生成地图的 PNG 和 PDF 后会返回两个文件路径。
    # 原第 170 行　说明汇总表一行对应一个社区，包含社区名称和成交价中位数。
    # 原第 171 行　说明还需要成交次数，未观察到成交的社区填 0 次，并将价格留空。
    # 原第 172 行　说明可以用两个可选年份列指定统计期，默认展示 2022–2025 年。
    # 原第 173 行　说明边界记录需要使用芝加哥市提供的 area_numbe 属性存放编号。
    # 原第 174 行　三个引号结束上面的多行函数说明。
    """Save and return PNG and PDF paths for the citywide median-price map.

    Provide one row per community_area with community_name, median_sale_price
    and sales_count. Use zero sales and a missing median for unobserved areas.
    Optional period_start and period_end columns override the 2022–2025 title.
    Boundaries must use the City of Chicago's area_numbe feature property.
    """
    # 原第 175 行　复制传入的汇总表，以免后续转换类型、设置索引时改动调用者手中的原表。
    areas = summary.copy()
    # 原第 176 行　将社区编号转成数值，遇到不能转换的内容就报错。
    ids = pd.to_numeric(areas["community_area"], errors="raise")
    # 原第 177 行　同时检查行数是 77，且编号集合正好是 1 到 77，这样可发现漏区或重复行。
    if len(ids) != 77 or set(ids) != set(range(1, 78)):
        # 原第 178 行　遇到漏区、重复或多余编号时停止，并说明输入必须每个社区恰好一行。
        raise ValueError("Expected exactly one row for each community area ID from 1 through 77.")
    # 原第 179 行　将已经检查过的社区编号转换成整数并存回这一列。
    areas["community_area"] = ids.astype(int)
    # 原第 180 行　把社区编号设成索引并按编号排序，方便按编号查价和按顺序排列表格。
    areas = areas.set_index("community_area").sort_index()
    # 原第 181 行　检查是否有社区缺少名称。
    if areas.community_name.isna().any():
        # 原第 182 行　缺少名称时停止，避免对照表出现空名。
        raise ValueError("Each area needs a community name.")
    # 原第 183 行　将成交次数字段转换成数值，不能转换时抛出错误。
    counts = pd.to_numeric(areas.sales_count, errors="raise")
    # 原第 184 行　成交次数必须全部有限、非负且没有小数部分，依次检查这些条件。
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
        # 原第 185 行　遇到无效的成交次数时，提示应填写零或正整数。
        raise ValueError("Sales counts must be nonnegative whole numbers.")
    # 原第 186 行　将通过检查的成交次数统一存为整数。
    areas["sales_count"] = counts.astype(int)
    # 原第 187 行　把中位数列转换成数值，使后面能够比较价格门槛。
    prices = pd.to_numeric(areas.median_sale_price, errors="raise")
    # 原第 188 行　检查空价格是否与零成交逐行对应，同时确认有成交的价格均为有限正数。
    if not prices.isna().equals(counts.eq(0)) or not np.isfinite(prices.dropna()).all() or (prices.dropna() <= 0).any():
        # 原第 189 行　发现价格与成交量矛盾或数值不合法时，提示应如何填写。
        raise ValueError("Provide a positive, finite median for each area with sales and leave other medians blank.")
    # 原第 190 行　将经过检查的数值价格放回结果表。
    areas["median_sale_price"] = prices
    # 原第 191 行　读取统计起始年份，缺少可选列时使用 2022。
    start = _period_year(areas, "period_start", 2022)
    # 原第 192 行　读取统计结束年份，缺少可选列时使用 2025。
    end = _period_year(areas, "period_end", 2025)
    # 原第 193 行　检查统计期是否把起止年份颠倒了。
    if start > end:
        # 原第 194 行　结束年份早于起始年份时停止，避免图上的时间范围不正确。
        raise ValueError("The period must start on or before its ending year.")

    # 原第 196 行　按 UTF-8 读取边界文件，用 JSON 解析，再取出 features 列表里的社区图形记录。
    features = json.loads(Path(geojson_path).read_text(encoding="utf-8"))["features"]
    # 原第 197 行　检查图形有 77 个，并核对其编号集合与价格表的索引完全一致。
    if len(features) != 77 or {int(f["properties"]["area_numbe"]) for f in features} != set(areas.index):
        # 原第 198 行　匹配失败时停止，避免把一条社区的房价误画到另一个社区上。
        raise ValueError("The boundary file must contain one feature for each of the same 77 area IDs.")

    # 原第 200 行　把输出目录参数变成文件路径对象。
    output_dir = Path(output_dir)
    # 原第 201 行　创建输出目录，必要时连同上级目录一起创建，已有目录可直接使用。
    output_dir.mkdir(parents=True, exist_ok=True)
    # 原第 202 行　用统计起止年份生成公共文件名，使不同时间段的地图容易区分。
    stem = f"chicago_77_community_median_prices_{start}_{end}"
    # 原第 203 行　将输出目录、基本文件名和 .png 拼成位图保存路径。
    png = output_dir / f"{stem}.png"
    # 原第 204 行　以同样方式生成 .pdf 路径，用于保存可缩放的版本。
    pdf = output_dir / f"{stem}.pdf"
    # 原第 205 行　在此代码块中临时设置字体、PDF TrueType 字体格式和负号显示，离开代码块后恢复原设置。
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False}):
        # 原第 206 行　新建一张 20.8 英寸宽、12 英寸高的白底画布。
        fig = plt.figure(figsize=(20.8, 12), facecolor="white")
        # 原第 207 行　开始绘制和保存，后面的 finally 确保结束时关闭画布。
        try:
            # 原第 208 行　在左上方写出地图标题，指出研究对象为芝加哥 77 个社区的独立住宅成交价。
            _text(fig, 0.026, 0.933, "Chicago home sale prices across 77 community areas", 32, bold=True)
            # 原第 209 行　在标题下写时间范围、社区内按逐笔成交取中位数的算法，以及名义美元单位。
            _text(fig, 0.027, 0.889, f"{start}–{end}   •   Detached houses and residential condos   •   Nominal US dollars", 16, MUTED)
            # 原第 210 行　在标题与地图主体之间画一条细线。
            _line(fig, 0.027, 0.977, 0.866, "#91afb0")
            # 原第 211 行　绘制所有社区的边界、价格颜色和编号。
            _draw_boundaries(fig, features, areas)
            # 原第 212 行　绘制对应价格档位与无成交状态的图例。
            _draw_legend(fig)
            # 原第 213 行　在图右侧列出每个社区的名称及成交价中位数。
            _draw_price_table(fig, areas)
            # 原第 214 行　在图的底部画一条细线，把图注与主体分开。
            _line(fig, 0.027, 0.977, 0.058, "#91afb0")
            # 原第 215 行　根据实际成交次数生成图注，写在左下角。
            _text(fig, 0.027, 0.028, _coverage_note(areas, start, end), 11, MUTED)
            # 原第 216 行　在右下角列出成交数据和地块数据的县级来源以及社区边界的市级来源。
            _text(fig, 0.975, 0.028, "Sources: Cook County Assessor, Parcel Sales and Parcel Universe  ·  City of Chicago, Community Areas", 10, MUTED, align="right")
            # 原第 217 行　按每英寸 190 个像素将整张画布保存为 PNG 文件。
            fig.savefig(png, dpi=190)
            # 原第 218 行　将同一张画布保存为 PDF，方便缩放查看社区边界和文字。
            fig.savefig(pdf)
        # 原第 219 行　无论保存成功还是发生异常，都进入这个收尾代码块。
        finally:
            # 原第 220 行　关闭这张画布，释放内存，方便演示时重复绘图。
            plt.close(fig)
    # 原第 221 行　将两个路径按 PNG、PDF 的顺序交还给调用者。
    return png, pdf
