"""双刀序拼版：两种成品小票的断头切（guillotine）排样与像素级刀线预检。

这个模块只做几何与数值，不碰 Flask 与文件系统，方便独立测试。

术语
----
* 断头切：每一刀都在「当时手里那一片纸」上从一边直走到另一边（贯穿切）。
* 保护区：每张成品小票自身的成品矩形，刀线任何时候都不能切进去。
* 原朝向 / 转向：小票按录入宽高排，或转 90° 排。
* 空隙：相邻成品之间的留白通道，刀线从通道正中走；纸张四周边距也是可切的空白。

排样用一棵切分树表示：每个内部节点是一条贯穿切（竖切 V 或横切 H），
叶子要么空、要么放一张票。下刀后留在手里的是右/下子片，左/上子片先被切离，
因此刀序按「先下父刀、再走手里子片、最后处理已切离子片」生成，每一刀都严格
落在当时手里那一片纸的空白通道上，绝不切进任一成品保护区。

全部几何在「安全区坐标」内进行，原点在安全区左上角；纸张边距由上层加回。
"""

from dataclasses import dataclass, field
import math

from .models import PressError

EPS = 1e-6
MM_QUANT = 4
MAX_DPI = 2400
MIN_DPI = 36
# 搜索护栏：小票印张实际印位有限，超出即拒绝而不是无限递归。
MAX_STRIP_NODES = 200_000


def qmm(value):
    """毫米坐标量化，避免浮点尾数让同一矩形变成不同缓存键。"""
    return round(float(value), MM_QUANT)


@dataclass(frozen=True)
class TicketKind:
    kind: int
    name: str
    width: float          # 原朝向成品宽 mm
    height: float         # 原朝向成品高 mm
    turnable: bool

    def orientations(self):
        options = [OrientedType(self.kind, False, self.width, self.height)]
        if self.turnable and abs(self.width - self.height) > EPS:
            options.append(OrientedType(self.kind, True, self.height, self.width))
        return options


@dataclass(frozen=True)
class OrientedType:
    kind: int
    turned: bool
    width: float
    height: float


@dataclass(frozen=True)
class Ticket:
    """排样结果里的一张成品（安全区坐标，毫米）。"""
    index: int
    kind: int
    name: str
    x: float
    y: float
    width: float
    height: float
    turned: bool

    def box(self):
        return self.x, self.y, self.x + self.width, self.y + self.height


@dataclass(frozen=True)
class Cut:
    """一刀。direction 为 V 表示竖直刀线（沿 y 方向走刀），H 表示水平刀线。"""
    order: int
    direction: str
    position_mm: float
    piece_left: float
    piece_top: float
    piece_right: float
    piece_bottom: float
    first_box: tuple = (0.0, 0.0, 0.0, 0.0)
    second_box: tuple = (0.0, 0.0, 0.0, 0.0)

    def mm_report(self):
        return {
            "刀序": self.order,
            "刀向": "竖切" if self.direction == "V" else "横切",
            "刀位 mm": qmm(self.position_mm),
            "该刀纸域 左 mm": qmm(self.piece_left),
            "该刀纸域 上 mm": qmm(self.piece_top),
            "该刀纸域 右 mm": qmm(self.piece_right),
            "该刀纸域 下 mm": qmm(self.piece_bottom),
        }


# --------------------------------------------------------------------------- #
# 切分树（相对父矩形的坐标，根矩形即安全区）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Leaf:
    ot: int | None = None     # None 表示空叶子


@dataclass(frozen=True)
class Split:
    direction: str            # V / H
    at: float                 # 左/上子片的宽/高（相对父矩形）
    first: object
    second: object


def _tree_key(node):
    if isinstance(node, Leaf):
        return ("L", node.ot if node.ot is not None else -1)
    return ("S", node.direction, qmm(node.at), _tree_key(node.first), _tree_key(node.second))


def _tally(node, type_count):
    if isinstance(node, Leaf):
        result = [0] * type_count
        if node.ot is not None:
            result[node.ot] = 1
        return tuple(result)
    a = _tally(node.first, type_count)
    b = _tally(node.second, type_count)
    return tuple(a[i] + b[i] for i in range(type_count))


class GuillotinePacker:
    """条带式断头切排样（两种票、各带朝向）。

    布局是「横条 → 竖列」两级切分：先用贯穿横刀把安全区切成若干全宽横条，每
    条高度取其中票的高度；再在每条内用贯穿竖刀切成列，每列放同朝向的一摞票。
    所有刀都贯穿当时手里那片纸，刀序由切分树前序遍历天然给出。

    余量按「票种」记账，原朝向与转向共享该票种配额。目标字典序：
    ① 票种需求缺额最小；② 总片数最多（配额满足后尽量填满）；③ 转向最少。
    """

    def __init__(self, types, kind_demands, gap_x, gap_y):
        self.types = types                      # 拍平的朝向列表
        self.kind_demands = tuple(kind_demands)
        self.gap_x = gap_x
        self.gap_y = gap_y
        self.kind_count = len(kind_demands)
        self.best_node = Leaf(None)
        self.best_obj = None
        self.best_placed = [0] * self.kind_count
        self.nodes = 0
        self._fill_memo = {}

    @property
    def best_deficits(self):
        return self.best_obj[0] if self.best_obj else None

    @staticmethod
    def _is_empty(node):
        return isinstance(node, Leaf) and node.ot is None

    def _tick(self):
        self.nodes += 1
        if self.nodes > MAX_STRIP_NODES:
            raise PressError("排样搜索超出计算护栏。请减少份数或换更大的成品尺寸。")

    def _objective(self, node, kind_used):
        # 先逐票种比较缺额（按票种序号固定字典序），保证任一必需票种的满足度
        # 都不会被另一票种多排的富余份数盖过；全部票种缺额相同后再比总片数与转向。
        deficits = tuple(max(0, self.kind_demands[k] - kind_used[k]) for k in range(self.kind_count))
        total = sum(kind_used)
        turned = self._turned_count(node)
        return (deficits, -total, turned, _tree_key(node))

    def _turned_count(self, node):
        if isinstance(node, Leaf):
            return 0 if node.ot is None else int(self.types[node.ot].turned)
        return self._turned_count(node.first) + self._turned_count(node.second)

    def _adopt(self, node, kind_used):
        obj = self._objective(node, kind_used)
        if self.best_obj is None or obj < self.best_obj:
            self.best_node = node
            self.best_obj = obj
            self.best_placed = list(kind_used)

    def _node_size(self, node):
        """由叶子成品尺寸与空隙回推子树实际占用宽/高（毫米）。"""
        if isinstance(node, Leaf):
            if node.ot is None:
                return 0.0, 0.0
            ot = self.types[node.ot]
            return ot.width, ot.height
        if node.direction == "V":
            lw, lh = self._node_size(node.first)
            rw, rh = self._node_size(node.second)
            return qmm(lw + self.gap_x + rw), max(lh, rh)
        lw, lh = self._node_size(node.first)
        rw, rh = self._node_size(node.second)
        return max(lw, rw), qmm(lh + self.gap_y + rh)

    # ------------------------------------------------------------------ #
    # 外层：全宽横条（记忆化 DP + 可行性剪枝）
    # ------------------------------------------------------------------ #
    def solve(self, width, height):
        self._fill_memo = {}
        node, _ = self._fill(qmm(width), qmm(height), self.kind_demands)
        if self.best_obj is None or self.best_obj[1] == 0:
            raise PressError("安全区连一张最小成品都放不下，检查成品尺寸、留边与纸张。")
        return self.best_node

    def _fill(self, w, h, remaining):
        """返回在 (w,h) 矩形、给定余量下的最优 (子树, 各票种用量)。"""
        self._tick()
        key = (qmm(w), qmm(h), remaining)
        if key in self._fill_memo:
            return self._fill_memo[key]
        best_node, best_used = Leaf(None), tuple(0 for _ in range(self.kind_count))
        self._adopt(best_node, best_used)
        if sum(remaining) <= 0 or h <= EPS:
            self._fill_memo[key] = (best_node, best_used)
            return best_node, best_used
        if not self._feasible(w, h, remaining, (0,) * self.kind_count):
            self._fill_memo[key] = (best_node, best_used)
            return best_node, best_used
        # 配额优先：先排仍有缺额且放得下的票种，避免小票把高度吃光。
        unmet_kinds = [
            k for k in range(self.kind_count)
            if remaining[k] > 0 and any(ot.kind == k and ot.height <= h + EPS for ot in self.types)
        ]
        ordered = [ot for ot in self.types if ot.kind in unmet_kinds and ot.height <= h + EPS] \
            if unmet_kinds else [ot for ot in self.types if remaining[ot.kind] > 0 and ot.height <= h + EPS]
        for ot in ordered:
            if remaining[ot.kind] <= 0 or ot.height > h + EPS:
                continue
            strip_h = ot.height
            strip_node, strip_used = self._best_strip(w, strip_h, remaining, ot)
            if strip_node is None:
                continue
            rest_h = qmm(h - strip_h - self.gap_y)
            if rest_h <= EPS:
                candidate, candidate_used = strip_node, strip_used
            else:
                after = tuple(remaining[k] - strip_used[k] for k in range(self.kind_count))
                lower_node, lower_used = self._fill(w, rest_h, after)
                if self._is_empty(lower_node):
                    candidate, candidate_used = strip_node, strip_used
                else:
                    candidate = self._stack_h(strip_node, lower_node)
                    candidate_used = tuple(strip_used[k] + lower_used[k] for k in range(self.kind_count))
            if self._candidate_better(candidate, candidate_used, best_node, best_used):
                best_node, best_used = candidate, candidate_used
            self._adopt(candidate, candidate_used)
        self._fill_memo[key] = (best_node, best_used)
        return best_node, best_used

    def _candidate_better(self, node, used, best_node, best_used):
        return self._objective(node, used) < self._objective(best_node, best_used)

    def _feasible(self, w, h, remaining, placed):
        """剩余矩形是否还能容下「超过当前最优解」所需的最小面积下界。

        remaining 是还没排的配额，placed 是本分支已排各票种数量。若本分支在每个
        票种上都不可能比当前最优多排（面积不够补齐到最优水平），就剪掉。富余份数
        不参与，避免把注定装不满的需求误判为不可行。
        """
        needed_area = 0.0
        for k, need in enumerate(remaining):
            if need <= 0:
                continue
            gap = self.best_placed[k] - placed[k]
            if gap <= 0:
                continue  # 该票种本分支已不少于当前最优，不构成约束。
            min_area = min(ot.width * ot.height for ot in self.types if ot.kind == k)
            needed_area += min(need, gap) * min_area
        return needed_area <= w * h + EPS

    def _stack_h(self, top, bottom):
        _, top_h = self._node_size(top)
        return Split("H", qmm(top_h), top, bottom)

    # ------------------------------------------------------------------ #
    # 内层：一条横带内的竖列（记忆化 DFS，余量按票种记账）
    # ------------------------------------------------------------------ #
    def _best_strip(self, w, strip_h, remaining, forced):
        memo = {}

        def columns(x, rem, first):
            self._tick()
            key = (qmm(x), rem, forced.kind if first else -1, forced.turned if first else -1, qmm(strip_h))
            if key in memo:
                return memo[key]
            best_node, best_kind_used = Leaf(None), tuple(0 for _ in range(self.kind_count))
            best_obj = None
            order = (forced,) if first else self.types
            for ot in order:
                if rem[ot.kind] <= 0 or ot.height > strip_h + EPS or x + ot.width > w + EPS:
                    continue
                stack_max = max(1, int((strip_h + self.gap_y + EPS) // (ot.height + self.gap_y)))
                stack_max = min(stack_max, rem[ot.kind])
                for stack in range(stack_max, 0, -1):
                    col = self._column_node(ot, stack)
                    col_kind_used = [0] * self.kind_count
                    col_kind_used[ot.kind] = stack
                    col_kind_used = tuple(col_kind_used)
                    next_x = qmm(x + ot.width + self.gap_x)
                    next_rem = tuple(rem[k] - col_kind_used[k] for k in range(self.kind_count))
                    tail, tail_kind_used = columns(next_x, next_rem, False)
                    if self._is_empty(tail):
                        node, kind_used = col, col_kind_used
                    else:
                        node = Split("V", ot.width, col, tail)
                        kind_used = tuple(col_kind_used[k] + tail_kind_used[k] for k in range(self.kind_count))
                    total = sum(kind_used)
                    turned = stack * int(ot.turned) + (
                        0 if self._is_empty(tail) else self._turned_count(tail)
                    )
                    obj = (-total, turned, _tree_key(node))
                    if best_obj is None or obj < best_obj:
                        best_node, best_kind_used, best_obj = node, kind_used, obj
            memo[key] = (best_node, best_kind_used)
            return memo[key]

        node, kind_used = columns(0.0, remaining, True)
        if self._is_empty(node):
            return None, tuple(0 for _ in range(self.kind_count))
        return node, kind_used

    def _column_node(self, ot, stack):
        node = Leaf(self._ot_index(ot))
        for _ in range(stack - 1):
            node = Split("H", ot.height, node, Leaf(self._ot_index(ot)))
        return node

    def _ot_index(self, ot):
        return next(i for i, candidate in enumerate(self.types) if candidate == ot)



def _subtree_size(node, types, gap_x, gap_y):
    """由叶子成品尺寸与空隙回推子树实际占用宽/高（毫米）。"""
    if isinstance(node, Leaf):
        if node.ot is None:
            return 0.0, 0.0
        ot = types[node.ot]
        return ot.width, ot.height
    if node.direction == "V":
        lw, lh = _subtree_size(node.first, types, gap_x, gap_y)
        rw, rh = _subtree_size(node.second, types, gap_x, gap_y)
        return qmm(lw + gap_x + rw), max(lh, rh)
    lw, lh = _subtree_size(node.first, types, gap_x, gap_y)
    rw, rh = _subtree_size(node.second, types, gap_x, gap_y)
    return max(lw, rw), qmm(lh + gap_y + rh)


def materialize(node, types, safe_w, safe_h, gap_x, gap_y):
    """把切分树展开成安全区坐标下的成品清单与有序刀线。

    每个内部节点处，两子树之间留出一个空隙，刀线落在空隙正中；纸域严格按
    子树实际尺寸递归给出，保证每刀都贯穿当时手里那一片纸。
    """
    tickets, cuts = [], []

    def walk(current, x, y, w, h):
        if isinstance(current, Leaf):
            if current.ot is not None:
                ot = types[current.ot]
                tickets.append(Ticket(
                    len(tickets) + 1, ot.kind, f"票种 {ot.kind + 1}",
                    qmm(x), qmm(y), qmm(ot.width), qmm(ot.height), ot.turned,
                ))
            return
        # 先下当前这一刀（贯穿手里这片纸）。刀后留在手里的是 second（右/下子片），
        # first（左/上子片）已被切离；因此先继续 second 的刀序，最后再处理 first，
        # 保证每条刀线都落在当时确实还在手里的那片纸上。
        if current.direction == "V":
            first_w, _ = _subtree_size(current.first, types, gap_x, gap_y)
            second_w, _ = _subtree_size(current.second, types, gap_x, gap_y)
            line = qmm(x + first_w + gap_x / 2)
            right_x = qmm(x + first_w + gap_x)
            cuts.append(Cut(
                len(cuts) + 1, "V", line, qmm(x), qmm(y), qmm(x + w), qmm(y + h),
                (qmm(x), qmm(y), qmm(x + first_w), qmm(y + h)),
                (qmm(right_x), qmm(y), qmm(right_x + second_w), qmm(y + h)),
            ))
            walk(current.second, right_x, y, second_w, h)
            walk(current.first, x, y, first_w, h)
        else:
            _, first_h = _subtree_size(current.first, types, gap_x, gap_y)
            _, second_h = _subtree_size(current.second, types, gap_x, gap_y)
            line = qmm(y + first_h + gap_y / 2)
            bottom_y = qmm(y + first_h + gap_y)
            cuts.append(Cut(
                len(cuts) + 1, "H", line, qmm(x), qmm(y), qmm(x + w), qmm(y + h),
                (qmm(x), qmm(y), qmm(x + w), qmm(y + first_h)),
                (qmm(x), qmm(bottom_y), qmm(x + w), qmm(bottom_y + second_h)),
            ))
            walk(current.second, x, bottom_y, w, second_h)
            walk(current.first, x, y, w, first_h)

    root_w, root_h = _subtree_size(node, types, gap_x, gap_y)
    if root_w > safe_w + EPS or root_h > safe_h + EPS:
        raise PressError("排样结果超出安全区，这是排样内部错误，请缩小成品或份数。")
    walk(node, 0.0, 0.0, root_w, root_h)
    return tickets, cuts


def plan(types, kind_demands, safe_w, safe_h, gap_x, gap_y):
    """排样主入口。

    types 是拍平的朝向列表（每个票种 1–2 个 OrientedType）；kind_demands 按
    票种给需求上限，同一票种的原朝向与转向共享配额。
    返回 (树, 票清单, 刀线, 各票种用量, 搜索节点数)。
    """
    packer = GuillotinePacker(types, tuple(kind_demands), gap_x, gap_y)
    tree = packer.solve(safe_w, safe_h)
    tickets, cuts = materialize(tree, types, safe_w, safe_h, gap_x, gap_y)
    orientation_used = _tally(tree, len(types))
    kind_count = max(ot.kind for ot in types) + 1
    used = [0] * kind_count
    for ot_index, amount in enumerate(orientation_used):
        used[types[ot_index].kind] += amount
    return tree, tickets, cuts, tuple(used), packer.nodes


# --------------------------------------------------------------------------- #
# 像素级刀线预检
# --------------------------------------------------------------------------- #
def round_half_up(value):
    return int(math.floor(value + 0.5))


@dataclass
class PixelTicket:
    ticket: Ticket
    px_left: int
    px_top: int
    px_right: int
    px_bottom: int
    actual_w_mm: float
    actual_h_mm: float
    size_error: bool


@dataclass
class CutCheck:
    cut: Cut
    px_position: int
    safe: bool
    violations: list = field(default_factory=list)
    safe_dpi: int | None = None


@dataclass
class Preflight:
    dpi: float
    scale: float
    canvas_w_px: int
    canvas_h_px: int
    pixel_tickets: list
    checks: list
    passed: bool
    recommended_dpi: int | None
    bad_cut_orders: list


def _overlap_1d(lo, hi, plo, phi):
    return hi > plo + EPS and lo < phi - EPS


def _cut_safe_at(cut, tickets, scale):
    """按指定像素比例把刀线和保护区都舍入后，判断这条贯穿刀是否切进任何成品。

    刀位落在保护区边界上也算不安全：真实刀刃有厚度，零宽通道没有避让余量。
    """
    px = round_half_up(cut.position_mm * scale)
    piece_l = round_half_up(cut.piece_left * scale)
    piece_r = round_half_up(cut.piece_right * scale)
    piece_t = round_half_up(cut.piece_top * scale)
    piece_b = round_half_up(cut.piece_bottom * scale)
    for ticket in tickets:
        left, top, right, bottom = ticket.box()
        if not _overlap_1d(left, right, cut.piece_left, cut.piece_right):
            continue
        if not _overlap_1d(top, bottom, cut.piece_top, cut.piece_bottom):
            continue
        pl, pr = round_half_up(left * scale), round_half_up(right * scale)
        pt, pb = round_half_up(top * scale), round_half_up(bottom * scale)
        if cut.direction == "V":
            # 刀位像素与保护区像素列重合即视为切入（含边界列）。
            if piece_l <= px < piece_r and pl <= px <= pr and pt < piece_b and pb > piece_t:
                return False
        else:
            if piece_t <= px < piece_b and pt <= px <= pb and pl < piece_r and pr > piece_l:
                return False
    return True


def _cut_clear_channel_mm(cut, tickets):
    """该刀在其纸域内、垂直刀线方向上离最近保护区的空白通道宽度（毫米）。"""
    clearance = None
    for ticket in tickets:
        left, top, right, bottom = ticket.box()
        if not _overlap_1d(left, right, cut.piece_left, cut.piece_right):
            continue
        if not _overlap_1d(top, bottom, cut.piece_top, cut.piece_bottom):
            continue
        if cut.direction == "V":
            if right <= cut.position_mm + EPS:
                gap = cut.position_mm - right
            elif left >= cut.position_mm - EPS:
                gap = left - cut.position_mm
            else:
                gap = 0.0
        else:
            if bottom <= cut.position_mm + EPS:
                gap = cut.position_mm - bottom
            elif top >= cut.position_mm - EPS:
                gap = top - cut.position_mm
            else:
                gap = 0.0
        clearance = gap if clearance is None else min(clearance, gap)
    return clearance


def _min_safe_dpi(cut, tickets):
    """找到让这一刀舍入后仍不进保护区的最小整数 DPI；2400 仍不行则返回 None。"""
    clearance = _cut_clear_channel_mm(cut, tickets)
    if clearance is None:
        return MIN_DPI  # 刀域内没有任何票，任何 DPI 都安全。
    if clearance <= 0:
        return None
    for dpi in range(MIN_DPI, MAX_DPI + 1):
        if _cut_safe_at(cut, tickets, dpi / 25.4):
            return dpi
    return None


def run_preflight(cuts, tickets, sheet_w_mm, sheet_h_mm, dpi, *, size_tolerance=0.005):
    scale = dpi / 25.4
    canvas_w = max(1, round_half_up(sheet_w_mm * scale))
    canvas_h = max(1, round_half_up(sheet_h_mm * scale))
    pixel_tickets = []
    for ticket in tickets:
        pl = round_half_up(ticket.x * scale)
        pt = round_half_up(ticket.y * scale)
        pr = round_half_up((ticket.x + ticket.width) * scale)
        pb = round_half_up((ticket.y + ticket.height) * scale)
        actual_w = (pr - pl) * 25.4 / dpi
        actual_h = (pb - pt) * 25.4 / dpi
        err = max(abs(actual_w - ticket.width) / ticket.width, abs(actual_h - ticket.height) / ticket.height)
        pixel_tickets.append(PixelTicket(ticket, pl, pt, pr, pb, actual_w, actual_h, err > size_tolerance))
    checks, bad_orders, recommended = [], [], []
    px_for = lambda mm: round_half_up(mm * scale)
    for cut in cuts:
        safe = _cut_safe_at(cut, tickets, scale)
        safe_dpi = _min_safe_dpi(cut, tickets)
        violations = []
        if not safe:
            bad_orders.append(cut.order)
            knife = px_for(cut.position_mm)
            for item in pixel_tickets:
                t = item.ticket
                in_y = item.px_top < px_for(cut.piece_bottom) and item.px_bottom > px_for(cut.piece_top)
                in_x = item.px_left < px_for(cut.piece_right) and item.px_right > px_for(cut.piece_left)
                if cut.direction == "V" and in_y and in_x and item.px_left <= knife < item.px_right:
                    violations.append(t.index)
                if cut.direction == "H" and in_x and in_y and item.px_top <= knife < item.px_bottom:
                    violations.append(t.index)
        if safe_dpi is not None:
            recommended.append(safe_dpi)
        checks.append(CutCheck(cut, knife if not safe else px_for(cut.position_mm), safe, violations, safe_dpi))
    # 各刀单独的最小安全 DPI 取 max 仍可能在组合舍入下失败，因此对「整套刀线」
    # 从小到大找第一个让所有刀同时安全的整数 DPI，作为可直接采用的建议值。
    recommended_dpi = _min_safe_dpi_for_all(cuts, tickets)
    return Preflight(
        dpi, scale, canvas_w, canvas_h, pixel_tickets, checks,
        not bad_orders, recommended_dpi, bad_orders,
    )


def _min_safe_dpi_for_all(cuts, tickets):
    """整套刀线同时不进保护区的最小整数 DPI；2400 内无解返回 None。"""
    for dpi in range(MIN_DPI, MAX_DPI + 1):
        scale = dpi / 25.4
        if all(_cut_safe_at(cut, tickets, scale) for cut in cuts):
            return dpi
    return None
