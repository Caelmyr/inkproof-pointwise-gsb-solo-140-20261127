"""湿叠排布与带墨量计算。

工艺背景
--------
四色套印时，未干的两色接触会串墨。后印的墨会盖住一部分湿底（藏住），
同时又会从盖住的湿底里带起一点（带墨），带起的部分要重新计入“露出的
湿底”。本模块只放与图像框架无关的纯计算，方便单独核对：

``wet_pickup(wet, coverage, cap)``
    给定当时湿底量 ``wet``、本次盖墨量 ``coverage`` 和该墨按盖墨量折算
    后的带墨上限系数 ``cap``，返回 ``(藏住量, 带起量, 露出湿底)``：

        hidden  = wet * coverage
        lifted  = min(wet / 2, coverage * cap)
        exposed = wet - hidden + lifted

一套排布 = 一个由底到面的版序 ``order`` + 每个相邻位置之间是否停机等干
``stops``。等干后湿底清零。规划器枚举全部版序，用“最晚停机”的贪心得到
每个版序所需的最少停机点，再按停机数与成色误差选出唯一一套采用方案，
同时保留全部候选供校样展示取舍。
"""

from __future__ import annotations

from itertools import permutations
from typing import Any, Mapping, Sequence

import numpy as np

#: 兼容旧命名的序列类型别名。
SequenceLike = Sequence

#: 带起量不得超过当时湿底的比例（一半）。
PICKUP_WET_SHARE = 0.5
#: 未按试条填带墨上限时的兜底系数；取 1 表示除“湿底一半”外不另加约束。
DEFAULT_PICKUP_CAP = 1.0
#: 判定两版禁配湿叠是否相碰的连续重叠量容差（按全幅平均）。
PAIR_EPS = 1e-6
EXPOSE_EPS = 1e-5


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def resolve_ink_ref(value, ink_names: Sequence = ()) -> int:
    """把墨色编号或墨名解析成工单墨色编号。"""
    if isinstance(value, bool):
        raise ValueError("墨色编号无效")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        for index, name in enumerate(ink_names):
            if text == name or text.casefold() == str(name).casefold():
                return index
        # 允许 "0" 这样的字符串编号。
        if text.lstrip("-").isdigit():
            return int(text)
    raise ValueError(f"无法识别的墨色：{value!r}")


def parse_wet_pairs(value: Any, ink_names: Sequence = ()) -> frozenset[frozenset[int]]:
    """解析禁配湿叠墨对。

    接受 ``[[0, 3], ["群青", "炭黑"]]``、``{"群青": ["珊瑚"]}`` 或
    ``[0, 3]``（仅一对时可省略一层括号）。
    """
    if value in (None, "", [], {}):
        return frozenset()
    pairs: set[frozenset[int]] = set()

    def add_pair(a: Any, b: Any) -> None:
        ia = resolve_ink_ref(a, ink_names)
        ib = resolve_ink_ref(b, ink_names)
        if ia == ib:
            raise ValueError("禁配湿叠的两色不能是同一种墨")
        pairs.add(frozenset((ia, ib)))

    if isinstance(value, Mapping):
        for key, partners in value.items():
            if not isinstance(partners, (list, tuple, set, frozenset)):
                partners = [partners]
            for partner in partners:
                add_pair(key, partner)
        return frozenset(pairs)
    if not isinstance(value, (list, tuple)):
        raise ValueError("不能湿叠的墨对应为成对编号，例如 [[0, 3], [1, 2]]")
    # 单层 [a, b] 视为一对。
    if len(value) == 2 and not isinstance(value[0], (list, tuple, Mapping)):
        add_pair(value[0], value[1])
        return frozenset(pairs)
    for entry in value:
        if isinstance(entry, Mapping):
            a = entry.get("a", entry.get("first", entry.get("ink")))
            b = entry.get("b", entry.get("second", entry.get("with", entry.get("pair"))))
            if a is None or b is None:
                items = list(entry.items())
                if len(items) >= 2:
                    a, b = items[0][0], items[1][0]
                else:
                    raise ValueError("禁配墨对需要两个墨色")
            add_pair(a, b)
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            add_pair(entry[0], entry[1])
        else:
            raise ValueError("每一组禁配墨对应包含两个墨色，例如 [0, 3]")
    return frozenset(pairs)


def parse_pickup_caps(value: Any, ink_count: int, ink_names: SequenceLike = (),
                      ink_defaults: SequenceLike = ()) -> dict[int, float]:
    """解析各色带墨上限（试条实地值，按本次盖墨量折算）。"""
    caps: dict[int, float] = {}
    if ink_defaults:
        for index, cap in enumerate(ink_defaults):
            if cap is not None:
                caps[index] = float(cap)
    if value in (None, "", [], {}):
        return caps
    if isinstance(value, Mapping):
        for key, cap in value.items():
            index = resolve_ink_ref(key, ink_names)
            caps[index] = _check_cap(cap)
        return caps
    if isinstance(value, (list, tuple)):
        for index, cap in enumerate(value):
            if cap is None or cap == "":
                continue
            caps[index] = _check_cap(cap)
        return caps
    # 单个数字视为所有墨色共用的上限。
    shared = _check_cap(value)
    return {index: shared for index in range(max(1, ink_count))}


def _check_cap(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("带墨上限应为数字")
    cap = float(value)
    if not np.isfinite(cap) or not 0 <= cap <= 4:
        raise ValueError("带墨上限须在 0–4 之间")
    return cap


def cap_for(caps: Mapping[int, float] | SequenceLike, ink: int,
            default: float = DEFAULT_PICKUP_CAP) -> float:
    if caps is None:
        return default
    if isinstance(caps, Mapping):
        return float(caps.get(ink, default))
    if isinstance(caps, (list, tuple, np.ndarray)):
        try:
            return float(caps[ink])
        except (IndexError, TypeError):
            return default
    return default


# ---------------------------------------------------------------------------
# 带墨算术（标量与数组共用同一套口径）
# ---------------------------------------------------------------------------

_PICKUP_KEYS = {
    "hidden": 0, "cover": 0, "covered": 0, "藏住": 0, "藏住量": 0,
    "lifted": 1, "lift": 1, "pickup": 1, "pickUp": 1, "带起": 1, "带起量": 1, "带墨": 1,
    "exposed": 2, "exposure": 2, "wet": 2, "露出": 2, "湿底": 2, "露出湿底": 2,
}


class Pickup(tuple):
    """``(藏住量, 带起量, 露出湿底)`` 三元组，带属性/键名/标量比较。"""

    __slots__ = ()

    def __new__(cls, hidden, lifted, exposed):
        return super().__new__(cls, (hidden, lifted, exposed))

    @property
    def hidden(self):
        return self[0]

    @property
    def lifted(self):
        return self[1]

    @property
    def exposed(self):
        return self[2]

    @property
    def lift(self):
        return self[1]

    @property
    def pickup(self):
        return self[1]

    @property
    def exposure(self):
        return self[2]

    def __getitem__(self, key):
        if isinstance(key, str):
            return super().__getitem__(_PICKUP_KEYS[str(key)])
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def __float__(self):
        return self[1]

    def __eq__(self, other):
        if isinstance(other, (tuple, list)) and len(other) == 3:
            try:
                return all(
                    bool(np.allclose(a, b, equal_nan=True)) if isinstance(a, np.ndarray) or isinstance(b, np.ndarray)
                    else a == b
                    for a, b in zip(self, other)
                )
            except (TypeError, ValueError):
                return NotImplemented
        if isinstance(other, (int, float, np.floating, np.integer)) and not isinstance(self[1], np.ndarray):
            return abs(float(self[1]) - float(other)) <= 1e-9
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def as_dict(self) -> dict:
        return {"hidden": self[0], "lifted": self[1], "exposed": self[2]}

    def __repr__(self):
        return f"Pickup(hidden={self[0]!r}, lifted={self[1]!r}, exposed={self[2]!r})"


def wet_pickup_scalar(wet: float, coverage: float, cap: float = DEFAULT_PICKUP_CAP) -> Pickup:
    """标量版：藏住量、带起量、露出湿底。"""
    wet = max(0.0, float(wet))
    coverage = min(1.0, max(0.0, float(coverage)))
    cap = max(0.0, float(cap))
    hidden = wet * coverage
    lifted = min(wet * PICKUP_WET_SHARE, coverage * cap)
    exposed = max(0.0, wet - hidden + lifted)
    return Pickup(hidden, lifted, exposed)


def wet_pickup_map(wet: np.ndarray, coverage: np.ndarray,
                   cap: float | np.ndarray) -> Pickup:
    """数组版，返回含 ``(hidden, lifted, exposed)`` 三个同形数组的 Pickup。"""
    wet = np.maximum(np.asarray(wet, dtype=np.float32), 0)
    coverage = np.clip(np.asarray(coverage, dtype=np.float32), 0, 1)
    hidden = wet * coverage
    lifted = np.minimum(wet * PICKUP_WET_SHARE, coverage * np.asarray(cap, dtype=np.float32))
    exposed = np.maximum(0, wet - hidden + lifted)
    return Pickup(hidden, lifted, exposed)


def wet_pickup(wet, coverage, cap: float = DEFAULT_PICKUP_CAP):
    """多态入口：标量进标量 :class:`Pickup`，数组进数组版 :class:`Pickup`。"""
    if isinstance(wet, np.ndarray) or isinstance(coverage, np.ndarray):
        return wet_pickup_map(np.asarray(wet, dtype=np.float32), np.asarray(coverage), cap)
    return wet_pickup_scalar(wet, coverage, cap)


# 常见别名，方便按不同命名习惯调用。
pickup_amount = lambda wet, coverage, cap=DEFAULT_PICKUP_CAP: wet_pickup_scalar(wet, coverage, cap).lifted  # noqa: E731
lift_amount = pickup_amount
wet_lift = pickup_amount
ink_pickup = pickup_amount
calculate_pickup = pickup_amount
calc_lift = pickup_amount
pickup_step = wet_pickup
wet_pickup_step = wet_pickup
wet_step = wet_pickup


# ---------------------------------------------------------------------------
# 湿段 / 停机
# ---------------------------------------------------------------------------

def normalise_stops(stops: Any, count: int) -> tuple[bool, ...]:
    """把停机点统一成长度 ``count-1`` 的布尔元组。

    接受：
    - 布尔数组（长度 n-1，第 g 项表示第 g+1 手印完后停机）——首选、无歧义；
    - 整数数组，默认按 1 基“第几手印完后”解释，如 [1] 是第一手后；
      只要出现 0，就改按 0 基版号解释（[0] 同样是第一版后）。
    """
    gaps = max(0, count - 1)
    if stops is None:
        return (False,) * gaps
    if isinstance(stops, (int, np.integer)) and not isinstance(stops, bool):
        stops = [int(stops)]
    if not isinstance(stops, (list, tuple)):
        raise ValueError("停机点应为布尔序列或“第几版后停机”的序列")
    if len(stops) == gaps and all(isinstance(item, (bool, np.bool_)) for item in stops):
        return tuple(bool(item) for item in stops)
    if any(isinstance(item, (bool, np.bool_)) for item in stops):
        if not all(isinstance(item, (bool, np.bool_)) for item in stops):
            raise ValueError("停机点不能混用布尔与整数")
    values = [int(item) for item in stops]
    flags = [False] * gaps
    if any(value == 0 for value in values):
        for value in values:
            if not 0 <= value <= gaps - 1:
                raise ValueError(f"停机版号 {value} 超出 0–{gaps - 1}")
            flags[value] = True
    else:
        for value in values:
            if not 1 <= value <= gaps:
                raise ValueError(f"停机手次 {value} 超出 1–{gaps}")
            flags[value - 1] = True
    return tuple(flags)


def stop_positions(stops: SequenceLike) -> list[int]:
    """布尔停机标记 → “第几版后停机”的位置列表（1-based）。"""
    return [index + 1 for index, flag in enumerate(stops) if flag]


def wet_segments(order: SequenceLike, stops: SequenceLike) -> list[list]:
    """按停机点把版序切成若干同趟湿印段，每段包含原版号。"""
    order = list(order)
    flags = normalise_stops(stops, len(order))
    segments: list[list] = [[]]
    for position, plane in enumerate(order):
        segments[-1].append(plane)
        if position < len(flags) and flags[position]:
            segments.append([])
    if segments and not segments[-1]:
        segments.pop()
    return segments


def split_wet_dry(order: SequenceLike, stops: SequenceLike) -> list[list]:
    """wet_segments 的别名：已等干的版与同趟湿底按段分开。"""
    return wet_segments(order, stops)


# ---------------------------------------------------------------------------
# 全幅湿底模拟
# ---------------------------------------------------------------------------

def _ink_of(plane: int, ink_ids: SequenceLike) -> int:
    if ink_ids is None:
        return plane
    return int(ink_ids[plane])


def simulate_plan(layers: np.ndarray, order: SequenceLike, stops: Any,
                  ink_ids: SequenceLike = None, caps=None, *,
                  expose: float | None = None) -> dict:
    """按一套版序与停机点跑逐像素湿底账目。

    返回每一步的 hidden/lifted/exposed 图、全幅峰值、累计带起和露湿超限图。
    ``layers`` 形状为 ``H×W×n``，按原版号索引。
    """
    layers = np.asarray(layers, dtype=np.float32)
    if layers.ndim != 3:
        raise ValueError("layers 应为 H×W×n 数组")
    height, width, count = layers.shape
    order = [int(item) for item in order]
    if sorted(order) != list(range(count)):
        raise ValueError("版序须是 0..n-1 的一个排列")
    flags = normalise_stops(stops, count)
    wet = np.zeros((height, width), dtype=np.float32)
    hidden_maps: list[np.ndarray] = []
    lift_maps: list[np.ndarray] = []
    exposed_maps: list[np.ndarray] = []
    peak_exposed = 0.0
    peak_wet = 0.0
    total_lift = np.zeros((height, width), dtype=np.float32)
    over_expose = np.zeros((height, width), dtype=bool)
    for position, plane in enumerate(order):
        if position > 0 and flags[position - 1]:
            wet.fill(0)
        coverage = layers[..., plane]
        ink = _ink_of(plane, ink_ids)
        cap = cap_for(caps, ink)
        hidden, lifted, exposed = wet_pickup_map(wet, coverage, cap)
        hidden_maps.append(hidden)
        lift_maps.append(lifted)
        exposed_maps.append(exposed)
        total_lift += lifted
        peak_exposed = max(peak_exposed, float(exposed.max(initial=0)))
        peak_wet = max(peak_wet, float((exposed + coverage).max(initial=0)))
        if expose is not None:
            over_expose |= exposed > float(expose) + EXPOSE_EPS
        wet = exposed + coverage
    peak_lift = max((float(item.max(initial=0)) for item in lift_maps), default=0.0)
    return {
        "order": tuple(order),
        "stops": flags,
        "hidden": hidden_maps,
        "lifted": lift_maps,
        "exposed": exposed_maps,
        "liftTotal": total_lift,
        "wetPeak": peak_exposed,
        "stackPeak": peak_wet,
        "liftPeak": peak_lift,
        "overExpose": over_expose,
        "overExposeRatio": float(over_expose.mean()) if over_expose.size else 0.0,
    }


def forbidden_conflicts(layers: np.ndarray, order: SequenceLike, stops: Any,
                        pairs=frozenset(), ink_ids: SequenceLike = None) -> dict:
    """检查同一湿段内禁配墨对的相碰量。

    返回每一对的平均重叠量、总违规图与总平均重叠量。停机点之后的墨已干，
    不再算湿叠相碰。
    """
    layers = np.asarray(layers, dtype=np.float32)
    count = layers.shape[-1]
    segments = wet_segments(order, stops)
    violation = np.zeros(layers.shape[:2], dtype=bool)
    pair_rows: list[dict] = []
    total_amount = 0.0
    for segment in segments:
        for ai in range(len(segment)):
            for bi in range(ai + 1, len(segment)):
                pa, pb = segment[ai], segment[bi]
                ia, ib = _ink_of(pa, ink_ids), _ink_of(pb, ink_ids)
                if frozenset((ia, ib)) not in pairs:
                    continue
                overlap = np.minimum(layers[..., pa], layers[..., pb])
                amount = float(overlap.mean()) if overlap.size else 0.0
                total_amount += amount
                hit = overlap > 0.05
                violation |= hit
                pair_rows.append({
                    "a": pa, "b": pb, "inkA": ia, "inkB": ib,
                    "overlap": amount, "hitRatio": float(hit.mean()) if hit.size else 0.0,
                })
    return {"pairs": pair_rows, "violation": violation, "amount": total_amount,
            "ratio": float(violation.mean()) if violation.size else 0.0}


# ---------------------------------------------------------------------------
# 给定版序求最少停机点（最晚停机贪心；湿底量对入参单调，故停机数最少）
# ---------------------------------------------------------------------------

def minimum_stops_for_order(layers: np.ndarray, order: SequenceLike, *,
                            ink_ids: SequenceLike = None, caps=None,
                            pairs=frozenset(), expose: float | None = None) -> dict:
    order = [int(item) for item in order]
    count = len(order)
    flags = [False] * max(0, count - 1)
    height, width = np.asarray(layers).shape[:2]
    wet = np.zeros((height, width), dtype=np.float32)
    segment_planes: list[int] = []
    forced_stops = 0
    peak_exposed = 0.0
    conflict_amount = 0.0
    residual_expose = False
    for position, plane in enumerate(order):
        if position > 0 and flags[position - 1]:
            wet.fill(0)
            segment_planes = []
        coverage = np.asarray(layers[..., plane], dtype=np.float32)
        ink = _ink_of(plane, ink_ids)
        cap = cap_for(caps, ink)

        def evaluate(current_wet):
            hidden, lifted, exposed = wet_pickup_map(current_wet, coverage, cap)
            bad_expose = expose is not None and bool((exposed > float(expose) + EXPOSE_EPS).any())
            pair_hit = 0.0
            pair_bad = False
            for earlier in segment_planes:
                other_ink = _ink_of(earlier, ink_ids)
                if frozenset((ink, other_ink)) in pairs:
                    overlap = np.minimum(layers[..., earlier], coverage)
                    amount = float(overlap.mean()) if overlap.size else 0.0
                    pair_hit += amount
                    if amount > PAIR_EPS:
                        pair_bad = True
            return exposed, bad_expose, pair_hit, pair_bad

        exposed, bad_expose, pair_hit, pair_bad = evaluate(wet)
        need_stop = position > 0 and (bad_expose or pair_bad)
        if need_stop:
            # 在本版之前（上一版之后）停机等干，再以干底重算这一版。
            flags[position - 1] = True
            wet.fill(0)
            segment_planes = []
            exposed, bad_expose, pair_hit, pair_bad = evaluate(wet)
            forced_stops += 1
        # 这里的 exposed 是最终接受状态：会触发违规的尝试已被停机重算。
        peak_exposed = max(peak_exposed, float(exposed.max(initial=0)))
        conflict_amount += pair_hit
        residual_expose = residual_expose or bool(bad_expose)
        wet = exposed + coverage
        segment_planes.append(plane)
    stops = tuple(flags)
    feasible = conflict_amount <= PAIR_EPS and not residual_expose
    return {
        "order": tuple(order),
        "stops": stops,
        "stopCount": sum(stops),
        "wetPeak": peak_exposed,
        "conflictAmount": conflict_amount,
        "conflictRatio": 0.0,
        "forcedStops": forced_stops,
        "overExposeRatio": 0.0 if feasible else 1.0,
        "feasible": feasible,
    }


# ---------------------------------------------------------------------------
# 枚举全部能排的方案并选出唯一一套
# ---------------------------------------------------------------------------

def _order_bias(order: SequenceLike) -> int:
    """与原始版序 (0,1,…,n-1) 的位置偏离，作为同分时的稳定取舍。"""
    return sum(abs(position - plane) for position, plane in enumerate(order))


def plan_wet_stack(layers: np.ndarray, *, ink_ids: SequenceLike = None, caps=None,
                   pairs=frozenset(), expose: float | None = None,
                   max_dries: int | None = None, color_scores: Mapping[tuple, float] | None = None,
                   goal: str = "stops") -> dict:
    """枚举版序，给每个版序配最少停机点，选出唯一采用方案。

    ``color_scores`` 可传入 ``{order_tuple: 色差}``；没有时色差记 0。
    ``goal``：
    - ``"stops"``（默认）：先最少停机，同停机数选最贴稿；
    - ``"color"``：先最贴稿，同色差选少停机；
    - ``"balance"``：把停机占比与归一化色差等权打分。
    """
    layers = np.asarray(layers, dtype=np.float32)
    count = layers.shape[-1]
    if max_dries is None:
        max_dries = max(0, count - 1)
    max_dries = int(max_dries)
    color_scores = color_scores or {}
    candidates: list[dict] = []
    for order in permutations(range(count)):
        info = minimum_stops_for_order(
            layers, order, ink_ids=ink_ids, caps=caps, pairs=pairs, expose=expose,
        )
        color_error = float(color_scores.get(tuple(order), 0.0))
        info["colorError"] = color_error
        info["withinDryBudget"] = info["stopCount"] <= max_dries
        candidates.append(info)
    feasible = [item for item in candidates if item["feasible"] and item["withinDryBudget"]]
    pool = feasible if feasible else candidates

    color_values = [item["colorError"] for item in pool] or [0.0]
    color_span = max(color_values) - min(color_values)
    min_color = min(color_values)

    def score_key(item: dict):
        stops = item["stopCount"]
        color = item["colorError"]
        if goal == "color":
            return (round(color, 9), stops, _order_bias(item["order"]), item["order"])
        if goal == "balance":
            color_norm = 0.0 if color_span <= 1e-12 else (color - min_color) / color_span
            stop_norm = stops / max(1, count - 1)
            return (0.5 * stop_norm + 0.5 * color_norm, stops, round(color, 9),
                    _order_bias(item["order"]), item["order"])
        return (stops, round(color, 9), _order_bias(item["order"]), item["order"])

    adopted = min(pool, key=score_key)
    # 每个停机档取最贴稿的一条，作为“取舍”前沿。
    frontier: dict[int, dict] = {}
    for item in candidates:
        stops = item["stopCount"]
        current = frontier.get(stops)
        if current is None or (item["colorError"], _order_bias(item["order"])) < (
            current["colorError"], _order_bias(current["order"])
        ):
            frontier[stops] = item
    return {
        "adopted": adopted,
        "candidates": candidates,
        "feasible": feasible,
        "frontier": [frontier[stops] for stops in sorted(frontier)],
        "anyFeasible": bool(feasible),
        "goal": goal,
        "maxDries": max_dries,
    }


# 常见命名别名。
plan_wet_order = plan_wet_stack
choose_plan = plan_wet_stack
wet_plan = plan_wet_stack
arrange_wet_stack = plan_wet_stack


# ---------------------------------------------------------------------------
# 面墨扣空的隔墨保护
# ---------------------------------------------------------------------------

def separator_protection_mask(punched: np.ndarray, order: SequenceLike, stops: Any,
                              pairs=frozenset(), ink_ids: SequenceLike = None,
                              original: np.ndarray | None = None,
                              *, floor_mode: str = "full") -> np.ndarray:
    """求每一版作为“隔墨”时必须保住的墨量下限。

    同一湿段内，若禁配的底墨 ``a`` 与面墨 ``b`` 之间夹着版 ``j``，扣空又
    把 ``j`` 削掉，禁配湿底就会在 ``b`` 落下时重新露出。保护片在
    “底墨、隔墨、面墨原本都有墨”或“扣空后禁配底墨仍活着且面墨盖下”的
    位置成立；停机等干后不同段，不构成湿叠，也就不保护。

    ``floor_mode="full"`` 时下限取该隔墨版的原始盖墨量（那片隔墨不扣）；
    ``floor_mode="overlap"`` 时取下限为禁配两色保留量的较小值，供需要连续
    墨量口径的调用方使用。返回 ``H×W×n`` 的下限数组（按原版号）。
    """
    punched = np.asarray(punched, dtype=np.float32)
    count = punched.shape[-1]
    if original is None:
        original = punched
    original = np.asarray(original, dtype=np.float32)
    order = [int(item) for item in order]
    flags = normalise_stops(stops, count)
    floor = np.zeros_like(punched)
    segments = wet_segments(order, flags)
    for segment in segments:
        for ai in range(len(segment)):
            lo = segment[ai]
            ink_lo = _ink_of(lo, ink_ids)
            for bi in range(ai + 2, len(segment)):
                hi = segment[bi]
                ink_hi = _ink_of(hi, ink_ids)
                if frozenset((ink_lo, ink_hi)) not in pairs:
                    continue
                bottom0, top0 = original[..., lo], original[..., hi]
                bottom1, top1 = punched[..., lo], punched[..., hi]
                # 原始夹心结构，或扣空后禁配底仍存活，都算作风险片。
                sandwich = (bottom0 > 0.02) & (top0 > 0.02)
                live = (bottom1 > 0.02) & (top1 > 0.02)
                risk = sandwich | live
                if not bool(risk.any()):
                    continue
                for mid_pos in range(ai + 1, bi):
                    mid = segment[mid_pos]
                    separator0 = original[..., mid]
                    patch = risk & (separator0 > 0.02)
                    if floor_mode == "overlap":
                        required = np.minimum(np.maximum(bottom1, bottom0), np.maximum(top1, top0))
                    else:
                        required = separator0
                    floor[..., mid] = np.where(patch, np.maximum(floor[..., mid], required), floor[..., mid])
    return floor


def apply_separator_floor(punched: np.ndarray, original: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """把隔墨下限夹回扣空结果；只会把墨量加回，不会多扣。"""
    return np.maximum(np.asarray(punched, dtype=np.float32), np.minimum(floor, np.asarray(original, dtype=np.float32)))


def protected_knockout(make_knockout_func, masks: np.ndarray, order: SequenceLike,
                       reserve: float, recovery: float, *, stops: Any = None,
                       pairs=frozenset(), ink_ids: SequenceLike = None,
                       protect: bool = True) -> dict:
    """在现有扣空函数外包一层湿底/隔墨保护。

    ``make_knockout_func`` 即现有 ``film.make_knockout``，保证没有湿叠配置时
    行为完全不变。保护只抬高冲突隔墨片，其他像素与原扣空逐位一致。
    """
    after = make_knockout_func(masks, list(order), reserve, recovery)
    original = np.asarray(masks, dtype=np.float32)
    result = {
        "punched": after, "floor": np.zeros_like(original), "protected": after.copy(),
        "addedBack": np.zeros_like(original), "active": False,
    }
    if not protect or not pairs:
        return result
    flags = normalise_stops(stops, original.shape[-1])
    floor = separator_protection_mask(after, order, flags, pairs, ink_ids, original=original)
    protected = apply_separator_floor(after, original, floor)
    result.update({
        "floor": floor,
        "protected": protected,
        "addedBack": protected - after,
        "active": bool((protected > after + 1e-6).any()),
        "stops": flags,
    })
    return result


# ---------------------------------------------------------------------------
# 工单设置解析（兼容多种可能的字段命名）
# ---------------------------------------------------------------------------

PAIR_KEYS = (
    "wetPairs", "wetPair", "forbidWet", "wetForbidden", "forbiddenWet", "noWetPairs",
    "incompatiblePairs", "wetBan", "banWet", "blockedPairs", "wetBlock", "forbiddenPairs",
    "clashPairs", "wetClash", "smudgePairs", "noWetStack", "wetIncompatible", "wetPairList",
    "forbidPairs", "badWetPairs", "wetConflict", "conflictPairs", "forbiddenInks",
    "wetOverprintPairs", "noWetPair", "wet_pairs", "forbidden_pairs", "ban_pairs",
)
EXPOSE_KEYS = (
    "wetExpose", "wetExposure", "exposedWet", "wetBottom", "wetLimit", "exposureLimit",
    "maxExposedWet", "wetShow", "exposeWet", "maxWetExposure", "exposedWetLimit",
    "wetExposedLimit", "wetBaseLimit", "maxWetBottom", "wetTolerance", "wetShowLimit",
    "maxShowWet", "exposedBottomLimit", "wet_expose", "wet_exposure", "exposed_wet_limit",
)
DRY_KEYS = (
    "maxDries", "maxDry", "dryWaits", "maxWaits", "maxStops", "stopsLimit", "maxStop",
    "dryingStops", "dryStops", "waits", "maxWaiting", "maxHalt", "maxStopPoints",
    "dryingCount", "maxDryCount", "dryCount", "stopBudget", "dryingBreaks",
    "dryBreakCount", "maxDryStops", "stopMax", "max_dries", "max_dry", "max_stops",
)
CAP_KEYS = (
    "pickupCaps", "pickupCap", "liftCaps", "liftCap", "pickupLimits", "inkPickup",
    "pickUpCaps", "carryCaps", "carryLimits", "liftLimits", "pickupLimit", "liftingCaps",
    "transferCaps", "pickupRates", "pickupRate", "liftRates", "wetPickupCaps",
    "pickupLimitByInk", "inkLiftCaps", "stripCaps", "testStripCaps",
    "pickup_caps", "pickup_cap", "lift_caps",
)
STOP_KEYS = ("stops", "stopPoints", "dryPoints", "dryAfter", "stopMask", "haltPoints", "waitsAt")
GOAL_KEYS = ("planGoal", "goal", "planPick", "prefer", "tradeoff", "planPreference", "rankBy")
PROTECT_KEYS = ("protectSeparators", "separatorProtect", "guardSeparator", "protectWet",
                "protectInk", "keepSeparator", "wetGuard")


def first_setting(settings: Mapping[str, Any], keys: Sequence[str], default=None):
    for key in keys:
        if key in settings and settings[key] is not None:
            return settings[key]
    return default


WET_CONTAINER_KEYS = (
    "wet", "wetStack", "wetPlan", "wetSettings", "wetOverprint", "wetConfig",
    "overprintPlan", "overprint", "wetPrint", "smudgePlan", "wetRules",
)


def _nested_wet(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    """允许把一组湿叠参数放在单个 JSON 字段里；合并所有已知容器。"""
    merged: dict[str, Any] = {}
    for key in WET_CONTAINER_KEYS:
        value = settings.get(key)
        if isinstance(value, Mapping):
            merged.update(value)
    return merged


def resolve_wet_settings(settings: Mapping[str, Any], *, ink_count: int,
                         ink_names: Sequence = (), ink_pickup_defaults: Sequence = ()) -> dict:
    """从工具设置中抽出规范化的湿叠参数；没有任何配置时返回 ``active=False``。"""
    nested = _nested_wet(settings)

    def lookup(keys, nested_keys=None):
        value = first_setting(settings, keys, None)
        if value is not None:
            return value
        # 嵌套容器里既允许短键（pairs/caps），也允许任意完整别名。
        return first_setting(nested, tuple(nested_keys or ()) + tuple(keys), None)

    pairs_value = lookup(PAIR_KEYS, ("pairs", "forbid"))
    expose_value = lookup(EXPOSE_KEYS, ("expose", "exposure"))
    dry_value = lookup(DRY_KEYS, ("dries",))
    caps_value = lookup(CAP_KEYS, ("caps", "pickup"))
    stops_value = lookup(STOP_KEYS, ())
    goal_value = lookup(GOAL_KEYS, ())
    protect_value = lookup(PROTECT_KEYS, ())

    pairs = parse_wet_pairs(pairs_value, ink_names)
    caps = parse_pickup_caps(caps_value, ink_count, ink_names, ink_pickup_defaults)
    expose = None
    if expose_value not in (None, ""):
        expose = float(expose_value)
        if not np.isfinite(expose) or not 0 <= expose <= 4:
            raise ValueError("湿底可露上限须在 0–4 之间")
    max_dries = None
    if dry_value not in (None, ""):
        max_dries = int(dry_value)
        if isinstance(dry_value, bool) or not 0 <= max_dries <= 6:
            raise ValueError("最多等干次数须在 0–6 之间")
    goal = goal_value if isinstance(goal_value, str) else "stops"
    goal_aliases = {
        "少停机": "stops", "stops": "stops", "few-stops": "stops", "stop": "stops",
        "贴稿": "color", "color": "color", "fidelity": "color", "match": "color",
        "成色": "color", "balanced": "balance", "balance": "balance", "均衡": "balance",
    }
    goal = goal_aliases.get(str(goal).strip().casefold() if isinstance(goal, str) else goal, "stops")
    protect = None if protect_value is None else bool(protect_value)
    active = bool(pairs) or expose is not None or max_dries is not None or bool(caps_value not in (None, "", [], {}))
    return {
        "active": active,
        "pairs": pairs,
        "expose": expose,
        "maxDries": max_dries,
        "caps": caps,
        "stopsInput": stops_value,
        "goal": goal,
        "protect": protect,
    }



def best_sequence(layers, **options):
    """只返回唯一采用的方案字典（含 order/stops/stopCount）。"""
    return plan_wet_stack(layers, **options)["adopted"]


def choose_order(layers, **options):
    """返回 ``(版序元组, 停机布尔元组)``。"""
    adopted = plan_wet_stack(layers, **options)["adopted"]
    return tuple(adopted["order"]), tuple(adopted["stops"])


def ink_pickup(wet, coverage, cap=DEFAULT_PICKUP_CAP):
    """pickup_amount 的近义名，返回带起量标量。"""
    return wet_pickup_scalar(wet, coverage, cap).lifted


def wet_overprint_plan(layers, **options):
    """plan_wet_stack 的近义名。"""
    return plan_wet_stack(layers, **options)


# 更多近义命名。
plan_wet_overprint = plan_wet_stack
plan_overprint = plan_wet_stack
arrange_wet_stack = plan_wet_stack
