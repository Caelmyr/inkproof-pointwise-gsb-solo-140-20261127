from dataclasses import dataclass, field
import json

from . import chromatic, comparison_sheet, diagnostics, drift, film_tests, reproduction
from . import calibrate, compare, film, impose, inventory, press, register, retouch, routes, screen, separation, tone, trap
from .models import PressError, flag, integer, mapping, number, trimmed


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    kind: str
    default: object = None
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    options: dict = field(default_factory=dict)
    hint: str = ""
    hidden: bool = False

    def public(self):
        return {
            "name": self.name, "label": self.label, "kind": self.kind, "default": self.default,
            "min": self.minimum, "max": self.maximum, "step": self.step, "options": self.options, "hint": self.hint,
            "hidden": self.hidden,
        }

    def parse(self, value):
        if self.kind == "num":
            return number(value, self.label, self.minimum, self.maximum)
        if self.kind == "int":
            return integer(value, self.label, self.minimum, self.maximum)
        if self.kind == "bool":
            return flag(value, self.label)
        if self.kind == "select":
            if not isinstance(value, str) or value not in self.options:
                raise PressError(f"{self.label}超出可选范围。")
            return value
        if self.kind in {"json", "points"}:
            try:
                packed = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except (ValueError, TypeError):
                raise PressError(f"{self.label}含无效值。") from None
            if len(packed) > 16000:
                raise PressError(f"{self.label}内容过大。")
            return value
        return trimmed(value, self.label, 72)


@dataclass(frozen=True)
class Tool:
    key: str
    category: str
    title: str
    description: str
    inputs_min: int
    inputs_max: int
    work: object
    fields: tuple[Field, ...]

    def public(self):
        return {
            "key": self.key, "category": self.category, "title": self.title, "description": self.description,
            "minInputs": self.inputs_min, "maxInputs": self.inputs_max, "fields": [entry.public() for entry in self.fields],
        }

    def parse(self, value):
        value = mapping(value, "操作设置")
        known = {entry.name: entry for entry in self.fields}
        extra = set(value) - set(known)
        if extra:
            label = ", ".join(sorted(extra))[:130]
            raise PressError(f"这项工具不识别以下设置：{label}")
        return {key: known[key].parse(current) for key, current in value.items()}

    def check_count(self, amount):
        if not self.inputs_min <= amount <= self.inputs_max:
            raise PressError(f"「{self.title}」须选 {self.inputs_min}–{self.inputs_max} 张图稿。")


CATEGORIES = {
    "art": "原稿与取材",
    "plates": "分色与制版",
    "press": "套印与试样",
    "output": "拼版与出片",
}


def numeric(name, label, minimum, maximum, default=None, step=0.01, hint=""):
    return Field(name, label, "num", default, minimum, maximum, step, hint=hint)


def integer_field(name, label, minimum, maximum, default=None, hint=""):
    return Field(name, label, "int", default, minimum, maximum, 1, hint=hint)


def option(name, label, options, default, hint=""):
    return Field(name, label, "select", default, options=options, hint=hint)


def switch(name, label, default=False):
    return Field(name, label, "bool", default)


def structured(name, label, default=None, hint="", kind="json"):
    return Field(name, label, kind, default, hint=hint)


def hidden_alias(name, kind="json"):
    if kind == "int":
        return Field(name, name, "int", None, 0, 100000, 1, hidden=True)
    if kind == "num":
        return Field(name, name, "num", None, -1.0, 100000.0, 0.1, hidden=True)
    return Field(name, name, kind, None, hidden=True)


DUAL_ROUTE_FIELDS = (
    Field("inkPoints", "墨桥要连的两点", "points", None,
          hint="点“在图上点两点”，依次点上下两块实墨上的位置。"),
    Field("whitePoints", "白槽要通的两点", "points", None,
          hint="点“在图上点两点”，依次点左右白槽上的位置。"),
    structured("arena", "能动的灰边范围", None,
               "点“在图上圈灰边”后，在图上拖出椭圆圈；只有圈内灰格可改。", kind="points"),
    integer_field("inkDetour", "墨桥最多能绕多长 px（比原线多绕）", 0, 4000, 12),
    integer_field("whiteDetour", "白槽最多能绕多长 px（比原线多绕）", 0, 4000, 12),
    numeric("inkWidth", "出片复核用墨桥最小宽 px", 0.25, 200, 2, 0.25),
    numeric("whiteWidth", "出片复核用白槽最小宽 px", 0.25, 200, 2, 0.25),
    numeric("inkCut", "已定实墨门槛（覆盖率）", 0.3, 0.99, 0.8, 0.01,
            hint="高于此值算不可动的实墨；中间灰阶才算可动灰边。"),
    numeric("whiteCut", "已定白底门槛（覆盖率）", 0.01, 0.7, 0.18, 0.01,
            hint="低于此值算不可动的白底。"),
    integer_field("snap", "端点吸附半径 px", 0, 40, 4),
    hidden_alias("inkPair"), hidden_alias("bridgePoints"), hidden_alias("bridgePair"),
    hidden_alias("pairA"), hidden_alias("pointsA"),
    hidden_alias("whitePair"), hidden_alias("channelPoints"), hidden_alias("channelPair"),
    hidden_alias("pairB"), hidden_alias("pointsB"),
    hidden_alias("pairs"), hidden_alias("endpoints"),
    hidden_alias("circle"), hidden_alias("region"), hidden_alias("repairArea"),
    hidden_alias("grayArea"), hidden_alias("editableArea"), hidden_alias("scope"),
    hidden_alias("inkMaxDetour", "int"), hidden_alias("maxInkDetour", "int"),
    hidden_alias("bridgeDetour", "int"), hidden_alias("inkExtra", "int"), hidden_alias("detourA", "int"),
    hidden_alias("whiteMaxDetour", "int"), hidden_alias("maxWhiteDetour", "int"),
    hidden_alias("channelDetour", "int"), hidden_alias("whiteExtra", "int"), hidden_alias("detourB", "int"),
    hidden_alias("minBridgeWidth", "num"), hidden_alias("bridgeMinWidth", "num"),
    hidden_alias("minChannelWidth", "num"), hidden_alias("channelMinWidth", "num"),
    hidden_alias("inkMin", "num"), hidden_alias("whiteMin", "num"), hidden_alias("slotWidth", "num"),
)


MATERIAL_SOURCE = {
    "dark": "暗为有墨", "light": "亮为有墨", "alpha": "用透明度", "chroma": "任一颜色分量暗",
}
FIT_METHODS = {"equal": "同尺寸", "fit": "居中留边", "stretch": "拉伸", "crop": "居中裁满"}
INSPECTION_SOURCE = {"density": "视觉墨密", "alpha": "透明度", "light": "线性亮度"}
PRESS_METHOD = {"opaque": "半遮盖，有先后", "transparent": "透色吸收"}
FROM_IMAGE = option("inkFrom", "原版墨层", MATERIAL_SOURCE, "dark")
FIT = option("fit", "不同尺寸的处理", FIT_METHODS, "equal")
CHANNEL = integer_field("inkIndex", "工单中的墨色（从 0 起）", 0, 5, 0)
OFFSET = structured("offsets", "各版 [横移, 纵移] px", hint="按上面的原稿顺序。留空时位移为 0。")
INK_SEQUENCE = structured("inkMap", "各版墨色编号", hint="例如 [0, 2]。留空按工单的专色顺序。")
DOT_GAIN = numeric("gain", "网点扩张", -0.35, 0.5, hint="留空使用工单纸张的默认值。")
READING = option("reading", "读数方式", INSPECTION_SOURCE, "density")
TRACE = structured("points", "走线位置", hint="打开图上标定后逐点点击。", kind="points")
DPI = numeric("dpi", "输出 DPI", 36, 2400, 300, 1)
THRESHOLD = numeric("threshold", "墨层门槛", 0.01, 0.99, 0.5)
PLANE_FIELDS = (FROM_IMAGE, FIT, OFFSET, INK_SEQUENCE)


TOOLS_LIST = [
    Tool("swatches", "art", "从图取样色", "按工作区从稿件中提取可参考的一组原色。", 1, 1, separation.sampler, (
        integer_field("count", "色样数", 2, 12, 5), numeric("alpha", "最低不透明度", 0, 1, 0.3),
        option("variant", "取色方式", {"representative": "代表色", "frequent": "高频原色"}, "representative"),
    )),
    Tool("paper-cleanup", "art", "去除扫描纸底", "靠近纸色的响应变透明，可用保护区保住浅色笔迹。", 1, 1, retouch.paper_cleanup, (
        option("key", "背底取样", {"paper": "工单纸色", "corners": "四角中值", "custom": "指定色值"}, "corners"),
        Field("color", "指定色值", "text", "#ffffff"),
        numeric("tolerance", "背景色差容许", 0, 80, 7, 0.1),
        numeric("soft", "过渡色差", 0, 70, 10, 0.1), switch("borderOnly", "只去与边界相连的纸底", True),
    )),
    Tool("tonal-curve", "art", "调子曲线", "在保护区之外微调明暗，校对前后分布并保存可复作曲线。", 1, 1, tone.tonal_curve, (
        option("mode", "作用分量", {"luma": "线性亮度", "rgb": "三个色通道", "ink": "灰度墨层"}, "luma"),
        option("method", "曲线插值", {"linear": "直线", "soft": "平滑且单调"}, "soft"),
        structured("control", "输入、输出控制点", [[0, 0.02], [0.28, 0.22], [0.72, 0.82], [1, 1]]),
        numeric("strength", "曲线强度", 0, 1, 1), numeric("feather", "选区羽化 px", 0, 50, 0, 0.5),
    )),
    Tool("edge-focus", "art", "细节明暗增强", "围绕原有笔迹调亮或压暗，同时设噪声保留量。", 1, 1, tone.edge_focus, (
        option("mode", "增强区域", {"both": "明暗", "dark": "暗端", "light": "亮端"}, "both"),
        numeric("radius", "明暗窗口 px", 0.45, 50, 4, 0.05), numeric("strength", "边缘加重", 0, 4, 1),
        numeric("noise", "不处理噪声差", 0, 0.7, 0.035, 0.005), numeric("feather", "区边羽化 px", 0, 32, 2, 0.5),
    )),
    Tool("exposure", "art", "亮暗读数与裁边", "读可见原稿的亮暗尾端和失去灰阶的像素。", 1, 1, compare.exposure_reading, (
        option("space", "统计分量", {"luma": "目视亮度", "rgb": "三原通道", "linear": "线性亮度"}, "luma"),
        integer_field("bins", "直方图分格", 16, 256, 128), numeric("cut", "尾端占比", 0.001, 0.25, 0.025, 0.001),
        numeric("alpha", "最低不透明度", 0.001, 1, 0.1, 0.001),
    )),
    Tool("revision-diff", "art", "两稿差异", "同处查看改稿前后，把超过色差或透明度门槛的区域圈出。", 2, 2, compare.revision_diff, (
        FIT, option("mode", "差异指标", {"color": "感知色差", "alpha": "透明度差", "light": "亮度差", "edge": "轮廓差"}, "color"),
        option("preview", "原稿叠读", {"split": "左右分割", "checker": "棋盘交替", "average": "并置平均"}, "split"),
        numeric("threshold", "变化阈值", 0, 1.5, 0.08), integer_field("minArea", "忽略小区 px", 1, 20000, 5),
        numeric("lightness", "亮度权重", 0, 4, 1), numeric("sigma", "看边平滑", 0, 10, 1, 0.1),
    )),
    Tool("separation", "plates", "专色分版", "依工单里可用墨色将原稿拆成墨版，查看合色误差和分版墨量。", 1, 1, separation.separations, (
        option("mode", "专色选法", {"nearest": "单色近似", "mix": "多色混墨", "pairs": "最多两色"}, "nearest"),
        numeric("limit", "墨层上限", 0.1, 6, hint="留空采用工单与现有墨版数量允许的上限。"),
        numeric("smooth", "抑制小颗粒", 0, 4, 0, 0.1), numeric("penalty", "节省墨量", 0, 0.3, 0.015, 0.005),
    )),
    Tool("black", "plates", "抽取黑版", "由中性暗调做黑版，并查看从各彩版减出的墨量。", 1, 1, separation.black_plate, (
        numeric("neutral", "中性色范围", 0.01, 1, 0.45), numeric("floor", "亮部保留", 0, 0.95, 0.12),
        numeric("withdrawal", "彩墨减量", 0, 1, 0.65), numeric("strength", "黑版强度", 0.1, 3, 1),
    )),
    Tool("retouch", "plates", "网版清边", "清除孤立墨点、补小孔，或按修版针的宽度开闭边缘；也可以点两对端点、圈灰边，一次修出墨桥与白槽两条同时能通的四向线路。", 1, 1, retouch.boundary_retouch, (
        FROM_IMAGE, CHANNEL, THRESHOLD,
        option("mode", "清边方法", {"specks": "清颗粒", "pinholes": "补孔", "opening": "清细突出", "closing": "补窄缺口", "dual": "双线保通：墨桥+白槽同时修"}, "specks"),
        option("kernel", "修版针", {"disk": "圆针", "diamond": "斜方针", "square": "方针"}, "disk"),
        integer_field("size", "斑点像素上限", 1, 8000, 30), integer_field("radius", "针半径 px", 1, 15, 2),
        switch("diagonal", "对角相连算同一斑点"), numeric("soft", "补点柔度", 0, 30, 0, 0.25),
        *DUAL_ROUTE_FIELDS,
    )),
    Tool("route-repair", "plates", "清边双线保通", "点两对要连的地方、圈能动的灰边，分别给墨桥和白槽最多多绕的像素，修出两条不共格、四向同时能通的线，并可直接带入出片前细线检查。", 1, 1, routes.dual_route_repair, (
        FROM_IMAGE, CHANNEL,
        *DUAL_ROUTE_FIELDS,
    )),
    Tool("combine", "plates", "合并底片", "按所选运算合成两张成套墨版，显示哪些地方改了墨量。", 2, 2, retouch.combine_masks, (
        FROM_IMAGE, FIT, option("mode", "合版", {"subtract": "前版扣后版", "union": "任一着色", "intersection": "两版共同", "xor": "不同处", "multiply": "两版相乘"}, "subtract"),
        numeric("strength", "第二版影响", 0, 1, 1),
    )),
    Tool("halftone", "plates", "灰度稿加网", "将连续墨量变网点并生成可下载的黑白墨版。", 1, 1, screen.halftone, (
        FROM_IMAGE, CHANNEL, DPI, option("mode", "加网方式", {"clustered": "调幅", "bayer": "有序", "diffusion": "误差扩散", "stochastic": "随机网点"}, "clustered"),
        numeric("pitch", "网格周期 px", 2, 100, 9, 0.25), numeric("angle", "网角 °", -180, 180, 22.5, 0.25),
        option("shape", "调幅网点形状", {"round": "圆", "square": "方", "diamond": "菱", "line": "线"}, "round"),
        structured("phase", "网格 [横, 纵] 起点", [0, 0]), integer_field("seed", "随机种子", 0, 100000, 235),
        numeric("gamma", "调幅曲线", 0.25, 4, 1), numeric("gain", "物料预补偿", -0.35, 0.5, 0), switch("invert", "反版"),
    )),
    Tool("film-detail", "plates", "细端和孤点", "在单张已排版网片上找出弱边和小块独立的着墨区。", 1, 1, compare.film_detail, (
        FROM_IMAGE, THRESHOLD, numeric("width", "最弱边宽 px", 0.5, 30, 1.5, 0.5), integer_field("area", "孤点面积上限 px", 1, 10000, 40),
    )),
    Tool("register", "press", "图版对位", "按手填、纹理估算或对版点将第二稿对到第一稿。", 2, 2, register.registration, (
        option("mode", "估位方式", {"manual": "手填位移", "auto": "纹理估位", "translation": "选点平移", "similarity": "选点旋转缩放", "affine": "选点仿射"}, "manual"),
        option("preview", "看图方式", {"tint": "双色", "split": "左右", "multiply": "叠色"}, "tint"),
        numeric("dx", "水平移位 px", -1800, 1800, 0, 0.05), numeric("dy", "垂直移位 px", -1800, 1800, 0, 0.05),
        numeric("radius", "自动搜索半径", 1, 300, 40, 1), structured("marks", "对版点", hint="每项填 reference 和 movable 各含两个归一化坐标。"),
    )),
    Tool("trap", "press", "套色扩缩墨", "在两版相邻处扩展或收缩墨层，遵守接缝墨层与保护区。", 2, 2, trap.trap_pair, (
        FROM_IMAGE, FIT, option("mode", "处理版", {"spread-first": "扩第一版", "spread-second": "扩第二版", "split": "两版分摊扩墨", "choke-first": "缩第一版", "choke-second": "缩第二版"}, "spread-first"),
        numeric("width", "套色扩展 px", 0, 40, 2, 0.25), numeric("soft", "边缘柔度 px", 0, 10, 0.8, 0.1),
        numeric("limit", "接缝总墨上限", 0, 2),
    )),
    Tool("seam-radar", "press", "套色缺口", "查两版贴邻处的露纸和重叠，记录可见接缝位置。", 2, 2, trap.seam_radar, (
        FROM_IMAGE, numeric("threshold", "有效墨层", 0.01, 1, 0.35), numeric("radius", "查缝半径 px", 1, 80, 5, 0.5),
        integer_field("minArea", "最小区 px", 1, 3000, 2),
    )),
    Tool("proof", "press", "叠印校样", "在当前纸张上按墨序、版位与扩张量预览真实成色。", 1, 6, press.press_proof, (
        *PLANE_FIELDS, option("method", "墨层模拟", PRESS_METHOD, "opaque"), DOT_GAIN,
    )),
    Tool("inspect", "press", "试印放行线", "沿试印图上的路径读墨密，标出越界段和无法取样的地方。", 1, 1, press.press_check, (
        READING, TRACE, numeric("low", "可接受下限", 0, 1, 0.15), numeric("high", "可接受上限", 0, 1, 0.95),
        numeric("maxBad", "最长允许越界 px", 0, 1800, 3, 0.25), numeric("pixelMm", "比例 mm/px", 0.001, 50, 0.15, 0.001),
    )),
    Tool("swatch-measure", "press", "分区墨密", "画面按指定工作区统计亮暗端和中位墨密。", 1, 1, press.swatch_measure, (READING,)),
    Tool("knockouts", "press", "面墨扣空", "按叠印顺序从底墨扣去上层所在区域，照看底墨余量。", 2, 6, film.proof_knockouts, (
        *PLANE_FIELDS, structured("order", "由底到面版号", hint="从 0 起且每版使用一次。留空按源图顺序。"),
        numeric("reserve", "为面墨扣空强度", 0, 1, 1), numeric("guard", "底墨保留比例", 0, 1, 0),
    )),
    Tool("ink-supply", "press", "印程备料", "依据实际覆盖比例和压印数量估计需要准备多少墨。", 1, 6, inventory.supply_plan, (
        *PLANE_FIELDS, DOT_GAIN, integer_field("copies", "印量", 1, 100000, 50),
        numeric("waste", "备份损耗", 0, 0.95, 0.12), numeric("supply", "实地墨量 ml/m²", 0.03, 300, 13.8),
        numeric("width", "可印宽 mm", 1, 1500, step=0.1), numeric("height", "可印高 mm", 1, 1500, step=0.1),
        numeric("floor", "低墨忽略下限", 0, 0.2, 0.001, 0.001),
    )),
    Tool("overlap", "press", "多版重叠", "读各版有效墨的两两重叠比例及画面的版数分布。", 2, 6, inventory.overlap_report, (
        *PLANE_FIELDS, numeric("threshold", "参与叠墨的下限", 0.01, 1, 0.3),
    )),
    Tool("grade", "press", "试墨阶梯校准", "由阶梯印样的实际读值导出单调的墨量补偿曲线。", 1, 1, calibrate.gain_test, (
        FROM_IMAGE, option("interpolation", "反查插值", {"linear": "线性", "smooth": "平滑"}, "linear"),
        structured("patches", "样点 [目标, x, y, 半径]", calibrate.axis_default_patch()), integer_field("minimum", "样点最少像素", 1, 8000, 5),
    )),
    Tool("gauge", "press", "实物线宽", "在量线与阶调相交的位置读尺寸，并按输入的刻度换算成毫米。", 1, 1, calibrate.line_gauge, (
        TRACE, option("measure", "读数分量", {"dark": "暗为墨", "light": "亮为墨", "alpha": "透明度"}, "dark"), THRESHOLD,
        numeric("pixelLength", "实物刻度像素", 1, 1000000, 100, 0.1), numeric("lengthMm", "实物刻度毫米", 0.005, 5000, 10, 0.005),
        numeric("step", "取样间隔 px", 0.15, 6, 0.4, 0.05), integer_field("maxSegments", "展示段数", 5, 300, 100),
    )),
    Tool("control-strip", "output", "墨量控制条", "按预定阶梯做可打印试样及下一步可重用的取样坐标。", 0, 0, calibrate.make_reference_strip, (
        CHANNEL, integer_field("count", "阶梯步数", 3, 21, 9), integer_field("width", "控制条宽 px", 160, 1700, 660),
        integer_field("height", "控制条高 px", 45, 410, 136), numeric("dpi", "印制 DPI", 36, 900, 240, 1),
        option("tone", "阶梯重心", {"linear": "均布", "light": "偏亮", "dark": "偏暗"}, "linear"), switch("invert", "反向排列"),
        numeric("margin", "留白比例", 0.01, 0.25, 0.08),
    )),
    Tool("sheet", "output", "成品重复拼版", "按成品物理尺寸重复图版，算实际印位、标记和坐标。", 1, 1, impose.imposition, (
        numeric("width", "纸宽 mm", 25, 900, step=0.1), numeric("height", "纸高 mm", 25, 900, step=0.1),
        numeric("marginX", "左右留边 mm", 0, 449.5, 8, 0.1), numeric("marginY", "上下留边 mm", 0, 449.5, 8, 0.1),
        numeric("gapX", "横向版距 mm", 0, 100, 3, 0.1), numeric("gapY", "纵向版距 mm", 0, 100, 3, 0.1),
        numeric("pieceWidth", "图样宽 mm", 1, 800, 53, 0.1), numeric("pieceHeight", "图样高 mm", 1, 800, step=0.1),
        integer_field("copies", "需求印位", 1, 120, 6), numeric("dpi", "拼版 DPI", 36, 600, 100, 1),
        option("orientation", "朝向", {"native": "原朝向", "turned": "旋转 90°", "best": "最多印位"}, "best"),
        option("placement", "放纸方式", {"center": "居中", "top-left": "从左上"}, "center"),
        option("fit", "对格尺寸", {"contain": "完整", "crop": "裁满", "stretch": "拉伸"}, "contain"),
        option("marks", "边角", {"none": "无", "trim": "裁切线", "register": "套印十字"}, "trim"), switch("paper", "带纸面颜色", True),
    )),
    Tool("tiles", "output", "大画面分张", "把放大的图按相同 DPI 分到有衔接重叠量的多张小纸。", 1, 1, impose.sheet_tiles, (
        numeric("width", "纸宽 mm", 25, 900, step=0.1), numeric("height", "纸高 mm", 25, 900, step=0.1),
        numeric("marginX", "左右留边 mm", 0, 449.5, 8, 0.1), numeric("marginY", "上下留边 mm", 0, 449.5, 8, 0.1),
        numeric("finalWidth", "拼接总宽 mm", 5, 2500, 350, 0.5), numeric("overlap", "相邻纸重叠 mm", 0, 900, 8, 0.1),
        numeric("dpi", "分张 DPI", 36, 300, 75, 1), switch("transparent", "输出透明底"),
    )),
    Tool("film-preflight", "output", "出片前细线检查", "从整叠印版筛出缺少足够宽实地的细弱位置；填入墨桥、白槽端点和本次出片最小宽后，进一步判断够宽的四向通路是否仍连得住。", 1, 6, inventory.film_limits, (
        FROM_IMAGE, THRESHOLD, structured("lineWidths", "过细、实地的宽度 px", [1, 2.5]),
        numeric("inkMinWidth", "墨桥最小宽 px", 0.25, 200, 2, 0.25,
                hint="本次出片要求的墨桥宽度；端点用下面的墨桥两点。"),
        numeric("whiteMinWidth", "白槽最小宽 px", 0.25, 200, 2, 0.25,
                hint="本次出片要求的白槽（留白通道）宽度。"),
        Field("inkPoints", "墨桥要复核的两点", "points", None, hint="由双线修版“带入”时自动填好，也可自行在图上点两点。"),
        Field("whitePoints", "白槽要复核的两点", "points", None),
        integer_field("snap", "端点吸附半径 px", 0, 40, 4),
        hidden_alias("inkWidth", "num"), hidden_alias("bridgeWidth", "num"), hidden_alias("minInkWidth", "num"),
        hidden_alias("whiteWidth", "num"), hidden_alias("channelWidth", "num"), hidden_alias("minWhiteWidth", "num"),
        hidden_alias("bridgeMinWidth", "num"), hidden_alias("minBridgeWidth", "num"), hidden_alias("inkMin", "num"),
        hidden_alias("channelMinWidth", "num"), hidden_alias("minChannelWidth", "num"),
        hidden_alias("slotWidth", "num"), hidden_alias("whiteMin", "num"),
        hidden_alias("inkPair"), hidden_alias("bridgePoints"),
        hidden_alias("whitePair"), hidden_alias("channelPoints"),
        hidden_alias("pairs"), hidden_alias("endpoints"),
    )),
    Tool("film-export", "output", "黑白出片", "校对片向、正负和片角标，交付有 DPI 的一位深胶片 PNG。", 1, 6, film.export_films, (
        FROM_IMAGE, THRESHOLD, DPI, numeric("frame", "边框 mm", 0, 40, 4, 0.1),
        option("frameStyle", "边框标记", {"now": "无", "marks": "套准十字", "rim": "黑框"}, "marks"),
        option("orientation", "片向", {"right": "正向", "mirror": "镜像", "flip": "倒置", "rotate": "旋转 180°"}, "right"),
        option("polarity", "胶片正负", {"positive": "正片", "negative": "负片"}, "positive"),
    )),
]
TOOLS_LIST += [
    Tool("flatfield", "art", "参考白校平", "用另拍的空纸图校正原稿光照和偏色。", 2, 2, reproduction.flatfield, (
        FIT, numeric("kernel", "参考平滑尺度", 4, 110, 27, 1),
        structured("neutral", "目标 [R, G, B]", [0.92, 0.92, 0.92]), structured("factor", "最少、最多增益", [0.70, 1.60]),
        option("reference", "目标参考", {"sampled": "空纸四分位值", "flat": "指定目标白", "balanced": "图中灰亮度"}, "sampled"),
        numeric("strength", "校平强度", 0, 1.8, 0.7), switch("mono", "只校正亮度"),
    )),
    Tool("clean-grain", "art", "扫描微粒清除", "在原稿中找出独立微粒，清掉灰尘并保留高彩细节。", 1, 1, reproduction.clean_grain, (
        integer_field("area", "微粒最大像素", 1, 3000, 24), numeric("threshold", "颗粒反差", 0.02, 0.99, 0.22),
        option("target", "查找方向", {"dark": "深色", "light": "浅色", "both": "都查"}, "dark"),
        integer_field("radius", "上下文半径 px", 1, 8, 2), numeric("strength", "去除强度", 0.01, 1, 1),
        numeric("chromaProtect", "保护高彩局部", 0, 1, 0.52), numeric("feather", "修正边缘羽化", 0, 10, 0, 0.25),
    )),
    Tool("square", "art", "拍稿四角拉正", "标出斜拍纸稿的四角，生成有原稿位置参照的平面图。", 1, 1, reproduction.square_document, (
        structured("corners", "纸角（从左上顺时针）", [[0.10, 0.12], [0.93, 0.08], [0.88, 0.90], [0.12, 0.94]], kind="points"),
        integer_field("width", "目标宽 px", 12, 1800), integer_field("height", "目标高 px", 12, 1800),
        option("sample", "透视采样", {"bicubic": "双三次", "bilinear": "双线性"}, "bicubic"),
    )),
    Tool("content-fit", "art", "按内容裁版", "按图像自身的墨量或透明度定位含内容的范围，再留合适的边。", 1, 1, comparison_sheet.fit_content, (
        option("criterion", "内容信号", {"dark": "暗细节", "light": "亮细节", "coverage": "透明度"}, "dark"),
        numeric("below", "内容信号下限", 0, 1, 0.18), numeric("above", "内容信号上限", 0, 1, 1),
        numeric("coverage", "一轴最小有效比例", 0, 0.9, 0.009, 0.001), integer_field("margin", "留边 px", 0, 500, 8),
    )),
    Tool("duo-proof", "plates", "双色阶调墨版", "从明暗稿中做两张有交接幅度的专色底片。", 1, 1, chromatic.duo_proof, (
        integer_field("pale", "亮调用墨号", 0, 5, 1), integer_field("shade", "暗调用墨号", 0, 5, 0),
        numeric("span", "两墨交接幅度", 0, 0.98, 0.26), numeric("edge", "两墨交接点", 0.01, 0.99, 0.51),
        numeric("under", "暗端墨量", 0.05, 3, 1.1), numeric("over", "亮端墨量", 0.05, 3, 1.15),
        numeric("darkGamma", "暗端出墨曲线", 0.15, 4, 1), numeric("lightGamma", "亮端出墨曲线", 0.15, 4, 0.8),
        option("mode", "成色", {"gamut": "颜料吸收", "opaque": "前后遮盖"}, "gamut"),
    )),
    Tool("color-mask", "plates", "按色取墨区", "以原稿上的色相和色差抽出一张连续墨层。", 1, 1, chromatic.color_mask, (
        Field("color", "参照色", "text", "#c25446"), numeric("threshold", "目标色差", 0.25, 100, 14, 0.25),
        numeric("feather", "色差过渡", 0, 75, 6, 0.25), numeric("light", "亮度分量权重", 0, 3, 0.64),
        option("components", "同色块处理", {"all": "全部", "largest": "最主要几个色块"}, "all"),
        integer_field("count", "保留色块数", 1, 100, 2), switch("invert", "取指定色之外"),
    )),
    Tool("mixing-chart", "press", "双色叠墨阶梯", "在同一张色表里核对两种墨的多个配比输出。", 0, 0, chromatic.mixing_chart, (
        integer_field("a", "第一色（纵向）", 0, 5, 0), integer_field("b", "第二色（横向）", 0, 5, 1),
        integer_field("bands", "各墨量阶梯", 3, 13, 6),
    )),
    Tool("screen-period", "press", "网纹周期读数", "从印样中查看重复纹理的周期、方向和有效样本区。", 1, 1, diagnostics.track_screen, (
        numeric("minPeriod", "最短周期 px", 2, 150, 3, 0.1), numeric("maxPeriod", "最长周期 px", 2, 400, 60, 0.1),
        integer_field("peaks", "报告峰数", 1, 18, 7), integer_field("spacing", "峰间距格", 1, 18, 4),
        option("window", "边缘窗", {"hann": "汉宁", "hamming": "汉明", "none": "不加窗"}, "hann"),
        numeric("mm", "换算 mm/px", 0.0001, 25, 0.1, 0.0001), switch("crop", "按选区裁切", True),
    )),
    Tool("streaks", "press", "试样条痕", "按横向或竖向平均的墨密或亮度找出异常条带。", 1, 1, diagnostics.measure_streaks, (
        option("axis", "条带方向", {"along": "纵条", "across": "横条"}, "along"),
        option("reading", "读取分量", {"light": "线性亮度", "density": "墨密"}, "light"),
        numeric("radius", "背景变化尺度 px", 2, 110, 14, 0.5),
        numeric("valid", "最少行覆盖", 0.005, 1, 0.15, 0.005), numeric("threshold", "条痕差门槛", 0.005, 1, 0.055, 0.005),
    )),
    Tool("comparison-sheet", "output", "多图并列校样", "将工单内多个稿件放入带图号的校样页，下载 PDF 和图号表。", 2, 6, comparison_sheet.create_contact_sheet, (
        Field("label", "校样页主题", "text", "INKPROOF / APPROVAL"),
        numeric("width", "纸宽 mm", 35, 460, step=0.1), numeric("height", "纸高 mm", 35, 460, step=0.1),
        numeric("dpi", "校样纸 DPI", 48, 240, 120, 1), numeric("margin", "留边 mm", 2, 115, 8, 0.25), numeric("gap", "格间距 mm", 0, 25, 3, 0.25),
        integer_field("columns", "每页列数", 1, 4, 2), integer_field("rows", "每页行数", 1, 4, 2),
        switch("paper", "带纸面颜色", True), switch("captions", "备注图号和源尺寸", True),
        option("scaling", "缩放", {"independent": "每格尽量放大", "uniform": "全书一致放大率", "original": "原比例优先"}, "independent"),
    )),
]
TOOLS_LIST += [
    Tool("transfer", "press", "墨版转印核对", "用已经对位的底片和实印稿分辨漏墨、溢墨、墨薄和纸底沾色。", 2, 2, film_tests.inspect_transfer, (
        FROM_IMAGE, FIT, option("scanFrom", "实印的墨层取法", MATERIAL_SOURCE, "dark"), THRESHOLD,
        numeric("observation", "实印墨层门槛", 0.01, 0.99, 0.55), numeric("maxClear", "纸底最高墨密", 0, 1, 0.08),
        numeric("minInk", "实地最低墨密", 0, 1, 0.80), integer_field("minArea", "最小报告像素", 1, 5000, 4),
    )),
    Tool("local-limit", "plates", "局部限墨", "对指定画材易洇的局部查看并削减超量墨，不限制整张稿。", 1, 1, film_tests.wet_limit, (
        FROM_IMAGE, numeric("threshold", "保护区最大墨量", 0, 1, 0.55),
        numeric("distance", "保护区边缘缓冲 px", 0, 35, 3, 0.1), numeric("fade", "缓冲衰减 px", 0, 35, 0, 0.1),
        option("action", "超墨处理", {"choke": "削减覆盖", "visual": "只标出位置"}, "choke"),
    )),
]
TOOLS_LIST.append(
    Tool("drift", "press", "形变复核", "从定位点估算纸面整体偏移，再在独立样点上读局部变化。", 2, 2, drift.material_drift, (
        option("mode", "扣除的整体走位", {"translation": "平移", "similarity": "旋转缩放", "affine": "仿射"}, "translation"),
        structured("reference", "定位参照点", drift.default_reference()), structured("checks", "独立复核点", drift.default_checks()),
        numeric("tolerance", "允许余差 px", 0, 250, 2), numeric("radius", "示意图影响半径 px", 2, 450, 45),
        numeric("boost", "矢量显示倍率", 0.1, 30, 2), numeric("pixelMm", "实际尺度 mm/px", 0.001, 50, 0.15, 0.001),
    ))
)
TOOLS = {tool.key: tool for tool in TOOLS_LIST}
# 不改 UI 列表的操作键别名，兼容不同命名习惯直接调 API。
for _alias in ("dual-route", "dual-routes", "route", "bridge-routes", "ink-bridge",
               "edge-routes", "clear-routes", "crossing", "bridge-channel", "two-lines"):
    TOOLS.setdefault(_alias, TOOLS["route-repair"])
