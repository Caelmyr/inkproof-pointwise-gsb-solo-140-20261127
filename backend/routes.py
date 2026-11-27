"""清边双线保通与出片前的最小宽通路复核。

网格约定：
* 只认上下左右四向，斜角碰着不算通（``FOUR`` 结构元）。
* 版片像素分成已定实墨、已定白底、可动灰边和版外透明。
* 修边只能把圈选范围内的灰格判成墨桥或白槽；其余像素一律不动。
* 墨桥与白槽的灰格占用必须互不相交，由此求两条同时能通的线。
"""

from __future__ import annotations

import heapq
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.setrecursionlimit(200_000)

from .artifacts import composite_preview, csv_output, json_output, photo, plate
from .models import PressError, Result, integer, number
from .raster import alpha_unit, plate_from_raster, tint_coverage
from .zones import selected_mask

FOUR = ndimage.generate_binary_structure(2, 1)

INK_ALIASES = (
    "inkPoints", "inkPair", "bridgePoints", "bridgePair", "pairA", "pointsA", "startEndInk",
)
WHITE_ALIASES = (
    "whitePoints", "whitePair", "channelPoints", "channelPair", "pairB", "pointsB", "startEndWhite",
)
ARENA_ALIASES = ("arena", "circle", "region", "repairArea", "grayArea", "editableArea", "scope", "ring")
INK_DETOUR_ALIASES = (
    "inkDetour", "inkMaxDetour", "maxInkDetour", "bridgeDetour", "bridgeExtra", "inkExtra", "detourA",
)
WHITE_DETOUR_ALIASES = (
    "whiteDetour", "whiteMaxDetour", "maxWhiteDetour", "channelDetour", "channelExtra", "whiteExtra", "detourB",
)
INK_WIDTH_ALIASES = (
    "inkMinWidth", "minInkWidth", "inkWidth", "bridgeWidth", "bridgeMinWidth",
    "minBridgeWidth", "bridge", "inkMin",
)
WHITE_WIDTH_ALIASES = (
    "whiteMinWidth", "minWhiteWidth", "whiteWidth", "channelWidth", "channelMinWidth",
    "minChannelWidth", "slotWidth", "whiteMin",
)


def first_setting(settings, names, default=None):
    for name in names:
        if name in settings and settings[name] is not None:
            return settings[name]
    return default


def resolve_pairs(settings):
    """接受两对端点的常见打包形式：pairs=[墨桥一对, 白槽一对] 或 endpoints={ink,white}。"""
    ink = first_setting(settings, INK_ALIASES)
    white = first_setting(settings, WHITE_ALIASES)
    composite = settings.get("pairs", settings.get("endpoints"))
    if composite is not None and (ink is None or white is None):
        if isinstance(composite, dict):
            ink = ink if ink is not None else (
                composite.get("ink") or composite.get("inkPoints") or composite.get("bridge") or composite.get("a"))
            white = white if white is not None else (
                composite.get("white") or composite.get("whitePoints") or composite.get("channel") or composite.get("b"))
        elif isinstance(composite, (list, tuple)) and len(composite) == 2:
            a, b = composite
            if isinstance(a, (list, tuple)) and len(a) == 2 and isinstance(a[0], (list, tuple)):
                ink = ink if ink is not None else a
                white = white if white is not None else b
    return ink, white


# ---------------------------------------------------------------------------
# 坐标与圈选
# ---------------------------------------------------------------------------

def pixel_point(value, width, height, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PressError(f"{label}须是 [横, 纵] 两个 0–1 坐标。")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        raise PressError(f"{label}坐标无效。") from None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise PressError(f"{label}坐标须在 0–1 之间。")
    return int(round(x * (width - 1))), int(round(y * (height - 1)))


def read_endpoints(value, width, height, label):
    if value is None:
        raise PressError(f"请先{label}：在图上点出两个要连的位置。")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PressError(f"{label}须包含两个点，形如 [[x1,y1],[x2,y2]]。")
    first = pixel_point(value[0], width, height, f"{label}第一点")
    second = pixel_point(value[1], width, height, f"{label}第二点")
    if first == second:
        raise PressError(f"{label}的两个点不能重合。")
    return first, second


def arena_mask(value, height, width):
    """把圈选设置光栅化成布尔面具。

    接受两种形态：两个归一化角点 ``[[x0,y0],[x1,y1]]``（按椭圆圈处理），
    或 ``{"kind": "ellipse|rect|circle", "points": ..., "center": ..., "radius": ...}``。
    """
    if value is None:
        raise PressError("请先在图上圈出能动的灰边范围。")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)

    def px(point):
        x, y = pixel_point(point, width, height, "圈选边界")
        return x, y

    kind = "ellipse"
    if isinstance(value, dict):
        kind = str(value.get("kind", "ellipse"))
        if value.get("center") is not None:
            cx, cy = px(value["center"])
            radius = value.get("radius", value.get("radiusPx"))
            if radius is None:
                edge = value.get("edge") or value.get("point")
                if edge is None:
                    raise PressError("圆圈需要半径或一个边界点。")
                ex, ey = px(edge)
                radius = float(np.hypot(ex - cx, ey - cy))
            radius = float(radius)
            if value.get("radiusNormalized"):
                radius *= min(width, height)
            if radius <= 0:
                raise PressError("圈选范围要大于零。")
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=255)
            return np.asarray(image) > 0
        raw_points = value.get("points")
        if raw_points is None:
            raise PressError("圈选范围缺少 points。")
        value = raw_points
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise PressError("圈选范围须给出两个对角点。")
    a, b = px(value[0]), px(value[1])
    left, right = sorted((a[0], b[0]))
    top, bottom = sorted((a[1], b[1]))
    if right == left or bottom == top:
        raise PressError("圈选范围要画出可见面积，不能只是一条线。")
    if kind == "rect":
        draw.rectangle((left, top, right, bottom), fill=255)
    else:
        # “圈”按椭圆/圆处理；circle 时取外接正方形中的内切圆。
        if kind == "circle":
            side = min(right - left, bottom - top)
            cx, cy = (left + right) / 2, (top + bottom) / 2
            left, right = cx - side / 2, cx + side / 2
            top, bottom = cy - side / 2, cy + side / 2
        draw.ellipse((left, top, right, bottom), fill=255)
    return np.asarray(image) > 0


# ---------------------------------------------------------------------------
# 版片分类
# ---------------------------------------------------------------------------

def classify_plate(rgba, ink_from="dark", ink_cut=0.75, white_cut=0.25, alpha_cut=0.5):
    coverage = plate_from_raster(rgba, ink_from)
    alpha = alpha_unit(rgba)
    opaque = alpha >= alpha_cut
    solid_ink = opaque & (coverage >= ink_cut)
    solid_white = opaque & (coverage <= white_cut)
    gray = opaque & ~solid_ink & ~solid_white
    return {
        "coverage": coverage,
        "alpha": alpha,
        "opaque": opaque,
        "transparent": ~opaque,
        "ink": solid_ink,
        "white": solid_white,
        "gray": gray,
    }


def nearest_cell(candidates, y, x, radius):
    """在 candidates 为真的格子里找离 (y,x) 最近的一个，返回 (y,x) 或 None。"""
    if candidates[y, x]:
        return int(y), int(x)
    h, w = candidates.shape
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    window = candidates[y0:y1, x0:x1]
    if not window.any():
        return None
    ys, xs = np.nonzero(window)
    distances = (ys - (y - y0)) ** 2 + (xs - (x - x0)) ** 2
    index = int(np.argmin(distances))
    return int(ys[index] + y0), int(xs[index] + x0)


def anchor_for(material, preferred, yx, snap, label):
    """把点击位置落到可走格子上；优先已定的本类材料。"""
    y, x = yx
    own = nearest_cell(material, y, x, snap)
    if own is not None:
        return own
    any_walk = nearest_cell(preferred, y, x, snap)
    if any_walk is not None:
        return any_walk
    raise PressError(f"{label}要落在要连接的材料或其附近 {snap} px 内，当前点找不到可走的格子。")


# ---------------------------------------------------------------------------
# 四向最短路与候选线枚举
# ---------------------------------------------------------------------------

def bfs_path(walk, start, goal, forbidden=None):
    """返回从 start 到 goal 的四向格子序列（flat index），不可达返回 None。"""
    h, w = walk.shape
    total = h * w
    s = start[0] * w + start[1]
    g = goal[0] * w + goal[1]
    if forbidden is not None:
        forbidden = np.asarray(forbidden).reshape(-1)
    if forbidden is not None and (forbidden[s] or forbidden[g]):
        return None
    if not walk[start] or not walk[goal]:
        return None
    if s == g:
        return [s]
    walk_flat = walk.reshape(-1)
    blocked = ~walk_flat
    if forbidden is not None:
        blocked = blocked | forbidden
    parent = np.full(total, -1, dtype=np.int64)
    seen = np.zeros(total, dtype=bool)
    queue = deque([s])
    seen[s] = True
    while queue:
        cur = queue.popleft()
        cy, cx = divmod(cur, w)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            nxt = ny * w + nx
            if seen[nxt] or blocked[nxt]:
                continue
            seen[nxt] = True
            parent[nxt] = cur
            if nxt == g:
                path = [g]
                while path[-1] != s:
                    path.append(int(parent[path[-1]]))
                path.reverse()
                return path
            queue.append(nxt)
    return None


def enumerate_simple_paths(walk, start, goal, max_length, *, limit=64, expansion_cap=200_000):
    """枚举长度不超过 max_length 的简单候选线，按经过的可争用格子集合去重。"""
    h, w = walk.shape
    s = start[0] * w + start[1]
    g = goal[0] * w + goal[1]
    gy, gx = goal
    candidates: dict[frozenset, tuple[int, list[int]]] = {}
    expansions = 0

    def manhattan(flat):
        y, x = divmod(flat, w)
        return abs(y - gy) + abs(x - gx)

    def neighbors(flat):
        y, x = divmod(flat, w)
        result = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and walk[ny, nx]:
                result.append(ny * w + nx)
        result.sort(key=manhattan)
        return result

    visited = np.zeros(h * w, dtype=bool)
    path = [s]
    visited[s] = True

    def dfs(cur, depth):
        nonlocal expansions
        if len(candidates) >= limit * 6 or expansions >= expansion_cap:
            return
        expansions += 1
        if cur == g:
            nodes = list(path)
            key = frozenset(nodes)
            old = candidates.get(key)
            if old is None or len(nodes) < old[0]:
                candidates[key] = (len(nodes), nodes)
            return
        remaining = max_length - depth
        for nxt in neighbors(cur):
            if visited[nxt]:
                continue
            if depth + 1 + manhattan(nxt) > max_length:
                continue
            if manhattan(nxt) > remaining - 1:
                continue
            visited[nxt] = True
            path.append(nxt)
            dfs(nxt, depth + 1)
            path.pop()
            visited[nxt] = False

    if walk[start] and walk[goal]:
        dfs(s, 0)
    ordered = sorted(candidates.values(), key=lambda item: item[0])
    # 按“可争用灰格集合”去重，保留最短的一条。
    distinct: dict[frozenset, tuple[int, list[int]]] = {}
    for length, nodes in ordered:
        key = frozenset(nodes)
        if key not in distinct:
            distinct[key] = (length, nodes)
        if len(distinct) >= limit:
            break
    return [nodes for _, nodes in sorted(distinct.values(), key=lambda item: item[0])]


def mutable_keys(path, mutable_flat):
    return frozenset(idx for idx in path if mutable_flat[idx])


def solve_two_routes(ink_walk, white_walk, mutable, ink_start, ink_goal, white_start, white_goal,
                     max_extra_ink, max_extra_white, *, candidate_limit=72):
    """求两条灰格不相交的四向线路。

    返回 dict；找不到时 feasible=False 并带原因。
    坐标均为同一局部窗口内的 (y, x)。
    """
    h, w = mutable.shape
    mutable_flat = mutable.reshape(-1)

    ink_solo = bfs_path(ink_walk, ink_start, ink_goal)
    white_solo = bfs_path(white_walk, white_start, white_goal)
    if ink_solo is None:
        return {"feasible": False, "reason": "墨桥两端之间，即使占用圈內全部可动灰边也没有四向通路。"}
    if white_solo is None:
        return {"feasible": False, "reason": "白槽两端之间，即使占用圈內全部可动灰边也没有四向通路。"}
    len_ink0 = len(ink_solo) - 1
    len_white0 = len(white_solo) - 1

    ink_cap = len_ink0 + max(0, int(max_extra_ink))
    white_cap = len_white0 + max(0, int(max_extra_white))

    ink_paths = enumerate_simple_paths(ink_walk, ink_start, ink_goal, ink_cap + 1, limit=candidate_limit)
    white_paths = enumerate_simple_paths(white_walk, white_start, white_goal, white_cap + 1, limit=candidate_limit)
    if not ink_paths:
        ink_paths = [ink_solo]
    if not white_paths:
        white_paths = [white_solo]

    def valid_length(path, base, budget):
        return (len(path) - 1) <= base + budget

    best = None

    def consider(ink_path, white_path):
        nonlocal best
        if not valid_length(ink_path, len_ink0, max_extra_ink):
            return
        if not valid_length(white_path, len_white0, max_extra_white):
            return
        ink_cells = mutable_keys(ink_path, mutable_flat)
        white_cells = mutable_keys(white_path, mutable_flat)
        if ink_cells & white_cells:
            return
        ei = len(ink_path) - 1 - len_ink0
        ew = len(white_path) - 1 - len_white0
        score = (ei + ew, max(ei, ew), ei, ew)
        if best is None or score < best[0]:
            best = (score, ink_path, white_path, ei, ew)

    # 1) 候选集合两两配对。
    for ip in ink_paths:
        for wp in white_paths:
            consider(ip, wp)

    # 2) 单向避让的最短路补充，防止枚举候选不够巧。
    def forbidden_from(path):
        mask = np.zeros(h * w, dtype=bool)
        for idx in mutable_keys(path, mutable_flat):
            mask[idx] = True
        return mask.reshape(h, w)

    for ip in ink_paths[:16]:
        wp = bfs_path(white_walk, white_start, white_goal, forbidden=forbidden_from(ip))
        if wp is not None:
            consider(ip, wp)
    for wp in white_paths[:16]:
        ip = bfs_path(ink_walk, ink_start, ink_goal, forbidden=forbidden_from(wp))
        if ip is not None:
            consider(ip, wp)

    if best is None:
        return {
            "feasible": False,
            "reason": (
                f"在墨桥多绕≤{max_extra_ink}px、白槽多绕≤{max_extra_white}px 的范围内，"
                "排不出两条同时四向连通且不共格的线；放宽绕路上限或扩大灰边圈后再试。"
            ),
            "inkSoloLength": len_ink0,
            "whiteSoloLength": len_white0,
        }
    _, ink_path, white_path, extra_ink, extra_white = best
    return {
        "feasible": True,
        "inkPath": ink_path,
        "whitePath": white_path,
        "inkSoloLength": len_ink0,
        "whiteSoloLength": len_white0,
        "inkLength": len(ink_path) - 1,
        "whiteLength": len(white_path) - 1,
        "inkExtra": extra_ink,
        "whiteExtra": extra_white,
        "inkCells": sorted(mutable_keys(ink_path, mutable_flat)),
        "whiteCells": sorted(mutable_keys(white_path, mutable_flat)),
    }


# ---------------------------------------------------------------------------
# 出片前最小宽通路复核
# ---------------------------------------------------------------------------

def _component_anchor(material, yx, snap):
    y, x = yx
    point = nearest_cell(material, y, x, snap)
    if point is None:
        return None
    labels, count = ndimage.label(material, FOUR)
    return point, labels[point]


def critical_width(material, start, goal):
    """求两端之间“最宽走廊”的临界内距。

    逐步提高内距门槛，找两端仍四向连通的最高 EDT 值；并在该门槛的核心区里
    取一条最短路，路上内距最小的格子就是真正卡脖子的位置。
    """
    distance = ndimage.distance_transform_edt(np.pad(material, 1, constant_values=False))[1:-1, 1:-1]
    h, w = material.shape
    s_flat = start[0] * w + start[1]
    g_flat = goal[0] * w + goal[1]
    material_flat = material.reshape(-1)
    best = np.full(h * w, -1.0, dtype=np.float64)
    parent = np.full(h * w, -1, dtype=np.int64)
    best[s_flat] = float(distance[start])
    heap = [(-best[s_flat], s_flat)]
    goal_value = -1.0
    while heap:
        neg_value, cur = heapq.heappop(heap)
        value = -neg_value
        if value + 1e-9 < best[cur]:
            continue
        if cur == g_flat:
            goal_value = value
            break
        cy, cx = divmod(cur, w)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w) or not material[ny, nx]:
                continue
            nxt = ny * w + nx
            candidate = min(value, float(distance[ny, nx]))
            if candidate > best[nxt] + 1e-9:
                best[nxt] = candidate
                parent[nxt] = cur
                heapq.heappush(heap, (-candidate, nxt))

    bottleneck = None
    path = None
    best_r = max(0.0, goal_value)
    if goal_value >= 0:
        path = [g_flat]
        while path[-1] != s_flat:
            prev = int(parent[path[-1]])
            if prev < 0:
                path = None
                break
            path.append(prev)
        if path:
            path.reverse()
            cells = [(idx // w, idx % w) for idx in path]
            narrow_value = min(distance[yx] for yx in cells)
            # 同为最窄内距时，取最靠近路径中段的格子，避开端点块的边缘。
            narrow_cells = [yx for yx in cells if distance[yx] <= narrow_value + 1e-9]
            middle = len(cells) / 2
            ny, nx = min(narrow_cells, key=lambda yx: abs(cells.index(yx) - middle))
            run_h = _run_length(material[ny], nx)
            run_v = _run_length(material[:, nx], ny)
            bottleneck = {
                "y": int(ny), "x": int(nx),
                "radius": round(float(distance[ny, nx]), 3),
                "sectionWidth": int(min(run_h, run_v)),
            }
    return best_r, bottleneck, path, distance


def _run_length(line, index):
    """一维布尔线上包含 index 的连续 True 段长度。"""
    if not line[index]:
        return 0
    left = index
    while left - 1 >= 0 and line[left - 1]:
        left -= 1
    right = index
    n = len(line)
    while right + 1 < n and line[right + 1]:
        right += 1
    return right - left + 1


def analyze_width_pair(material, points, min_width, *, snap=4, label="线路"):
    """判断 material 中两端是否有满足最小宽的四向通路，并定位真正卡断处。"""
    h, w = material.shape
    (ax, ay), (bx, by) = read_endpoints(points, w, h, label)
    start0, goal0 = (ay, ax), (by, bx)
    start = nearest_cell(material, ay, ax, snap)
    goal = nearest_cell(material, by, bx, snap)
    result = {
        "label": label,
        "start": [ax, ay],
        "goal": [bx, by],
        "minWidth": float(min_width),
        "rawConnected": False,
        "widthConnected": False,
        "rawLength": None,
        "criticalRadius": None,
        "criticalWidth": None,
        "bottleneck": None,
        "breakPoint": None,
        "verdict": "",
    }
    if start is None or goal is None:
        result["verdict"] = "端点附近找不到对应材料"
        result["reason"] = "点击位置及其吸附范围内没有该材料，无法复核；请把端点落在墨桥实墨或白槽白底上。"
        return result

    raw_path = bfs_path(material, start, goal)
    result["rawConnected"] = raw_path is not None
    if raw_path is not None:
        result["rawLength"] = len(raw_path) - 1

    critical_r, bottleneck, wide_path, distance = critical_width(material, start, goal)
    result["criticalRadius"] = round(critical_r, 3)
    result["criticalWidth"] = round(2 * critical_r, 2) if critical_r else 0.0
    if bottleneck is not None:
        result["bottleneck"] = [bottleneck["x"], bottleneck["y"]]
        result["bottleneckRadius"] = bottleneck["radius"]
        result["bottleneckWidth"] = bottleneck["sectionWidth"]
        result["widestPath"] = wide_path

    required_r = float(min_width) / 2
    # 与 inventory.edge_risk 的口径一致：内距 <= 最小宽/2 即过细。
    radius_ok = raw_path is not None and critical_r > required_r + 1e-9
    # 偶数宽边界上 EDT 半径会把 1px 与 2px 都记成 1；用最窄断面的连续格宽复核。
    section_width = bottleneck["sectionWidth"] if bottleneck else None
    section_ok = section_width is not None and section_width + 1e-9 >= float(min_width)
    width_ok = bool(radius_ok or (raw_path is not None and section_ok))
    result["widthConnected"] = bool(width_ok)

    if raw_path is None:
        # 灰图都不通：找两个端点材料组件之间真正的断口。
        break_point = find_break(material, start, goal)
        result["breakPoint"] = break_point
        result["verdict"] = "灰图已断"
        where = f" (x={break_point[0]}, y={break_point[1]})" if break_point else ""
        result["reason"] = f"四向连通都接不上，真正卡断的地方{where}已在图上标出；斜角相碰不算通。"
    elif not width_ok:
        where = result["bottleneck"] or [start[1], start[0]]
        measured = result.get("bottleneckWidth")
        measured_text = f"实测最窄断面约 {measured} px、" if measured else ""
        result["verdict"] = "宽度卡断"
        result["reason"] = (
            f"灰图上虽四向相连，但{measured_text}内距半径约 {critical_r:.2f}px"
            f"（折算宽约 {2 * critical_r:.1f}px），低于本次最小宽 {min_width:g}px。"
            f"真正卡断的地方在 (x={where[0]}, y={where[1]})；"
            "别只看灰图上是否相连就放行，宽度不足的细颈印片时会断。"
        )
    else:
        result["verdict"] = "宽度通过"
        result["reason"] = (
            f"存在满足最小宽 {min_width:g}px 的四向通路（临界折算宽约 {2 * critical_r:.1f}px）。"
        )
    return result


def find_break(material, start, goal):
    labels, count = ndimage.label(material, FOUR)
    ls, lg = labels[start], labels[goal]
    if ls == 0 or lg == 0 or ls == lg:
        return None
    comp_a = labels == ls
    indices = ndimage.distance_transform_edt(~comp_a, return_indices=True)[1]
    comp_b = labels == lg
    ys, xs = np.nonzero(comp_b)
    # 在 B 组件上找离 A 最近的格子。
    dist_b = ndimage.distance_transform_edt(~comp_a)
    values = dist_b[ys, xs]
    j = int(np.argmin(values))
    by, bx = int(ys[j]), int(xs[j])
    ay, ax = int(indices[0, by, bx]), int(indices[1, by, bx])
    my, mx = round((ay + by) / 2), round((ax + bx) / 2)
    return [mx, my]


# ---------------------------------------------------------------------------
# 修边任务
# ---------------------------------------------------------------------------

def dual_route_repair(job):
    settings = job.settings
    height, width = job.first.rgba.shape[:2]

    ink_points, white_points = resolve_pairs(settings)
    arena_value = first_setting(settings, ARENA_ALIASES)
    max_ink_extra = integer(
        first_setting(settings, INK_DETOUR_ALIASES, settings.get("inkDetour", 12)),
        "墨桥最多多绕 px", 0, 4000,
    )
    max_white_extra = integer(
        first_setting(settings, WHITE_DETOUR_ALIASES, settings.get("whiteDetour", 12)),
        "白槽最多多绕 px", 0, 4000,
    )
    ink_from = settings.get("inkFrom", "dark")
    # 若调用方沿用清边的 threshold 作为实墨门槛，也予以接受。
    ink_cut = number(settings.get("inkCut", settings.get("threshold", 0.8)), "已定实墨门槛", 0.3, 0.99)
    white_cut = number(settings.get("whiteCut", 0.18), "已定白底门槛", 0.01, 0.7)
    if white_cut >= ink_cut:
        raise PressError("白底门槛须低于实墨门槛，中间留作可动灰边。")
    snap = integer(settings.get("snap", 4), "端点吸附 px", 0, 40)

    (iax, iay), (ibx, iby) = read_endpoints(ink_points, width, height, "点出墨桥两端")
    (wax, way), (wbx, wby) = read_endpoints(white_points, width, height, "点出白槽两端")
    arena = arena_mask(arena_value, height, width)

    classes = classify_plate(job.first.rgba, ink_from, ink_cut, white_cut)
    coverage = classes["coverage"]
    solid_ink, solid_white, gray = classes["ink"], classes["white"], classes["gray"]

    # 工单保护区同样不能动。
    protected = selected_mask((height, width), job.project["zones"], {"protect"})
    mutable = gray & arena & ~protected

    ink_walk_global = solid_ink | mutable
    white_walk_global = solid_white | mutable

    ink_start = anchor_for(ink_walk_global, solid_ink, (iay, iax), snap, "墨桥端点")
    ink_goal = anchor_for(ink_walk_global, solid_ink, (iby, ibx), snap, "墨桥另一端")
    white_start = anchor_for(white_walk_global, solid_white, (way, wax), snap, "白槽端点")
    white_goal = anchor_for(white_walk_global, solid_white, (wby, wbx), snap, "白槽另一端")

    # 局部窗口：圈选范围、端点，以及端点所属已定材料组件的包围盒，
    # 让线路可以借着整块实墨/白底绕到端头外侧。
    comp_boxes = []
    for own_mask, anchor in ((solid_ink, ink_start), (solid_ink, ink_goal),
                             (solid_white, white_start), (solid_white, white_goal)):
        if own_mask[anchor]:
            labels, count = ndimage.label(own_mask, FOUR)
            label_id = labels[anchor]
            if label_id:
                comp_y, comp_x = np.nonzero(labels == label_id)
                comp_boxes.append((comp_y.min(), comp_y.max(), comp_x.min(), comp_x.max()))
    ys, xs = np.nonzero(arena)
    span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min())) if len(ys) else 0
    margin = snap + max(6, span // 8)
    y0 = min(int(ys.min()), iay, iby, way, wby, *(box[0] for box in comp_boxes)) - margin
    y1 = max(int(ys.max()), iay, iby, way, wby, *(box[1] for box in comp_boxes)) + margin + 1
    x0 = min(int(xs.min()), iax, ibx, wax, wbx, *(box[2] for box in comp_boxes)) - margin
    x1 = max(int(xs.max()), iax, ibx, wax, wbx, *(box[3] for box in comp_boxes)) + margin + 1
    y0, x0 = max(0, y0), max(0, x0)
    y1, x1 = min(height, y1), min(width, x1)

    def window(mask):
        return mask[y0:y1, x0:x1].copy()

    m_ink_walk = window(ink_walk_global)
    m_white_walk = window(white_walk_global)
    m_mutable = window(mutable)

    def local(yx):
        return yx[0] - y0, yx[1] - x0

    solution = solve_two_routes(
        m_ink_walk, m_white_walk, m_mutable,
        local(ink_start), local(ink_goal), local(white_start), local(white_goal),
        max_ink_extra, max_white_extra,
    )

    ink = job.inks[integer(settings.get("inkIndex", 0), "预览墨色", 0, len(job.inks) - 1)]
    base_preview = tint_coverage(coverage, ink.unit_rgb, job.paper.unit_rgb)

    if not solution["feasible"]:
        overlay = render_route_annotation(
            base_preview, classes, arena, [], [],
            {"ink": (iax, iay, ibx, iby), "white": (wax, way, wbx, wby)},
            None, scale_hint=max(height, width),
        )
        rows = [{"结果": "未排出可用双线", "说明": solution["reason"]}]
        summary = {
            "可修": "否",
            "确认修版": "无（绕路预算内排不通）",
            "墨桥原线长 px": solution.get("inkSoloLength"),
            "白槽原线长 px": solution.get("whiteSoloLength"),
        }
        return Result(summary, [
            photo("routes", "排不通示意图", overlay, "primary"),
            photo("retouch", "原版未改实样", base_preview),
            plate("corrected", "未修改墨版", coverage),
            csv_output("route-plan", "双线结果", rows),
        ], rows, [solution["reason"]])

    corrected = coverage.copy()
    hh, ww = m_mutable.shape
    ink_global_path = []
    for flat in solution["inkPath"]:
        ly, lx = divmod(flat, ww)
        gy, gx = ly + y0, lx + x0
        ink_global_path.append((gx, gy))
        if mutable[gy, gx]:
            corrected[gy, gx] = 1.0
    white_global_path = []
    for flat in solution["whitePath"]:
        ly, lx = divmod(flat, ww)
        gy, gx = ly + y0, lx + x0
        white_global_path.append((gx, gy))
        if mutable[gy, gx]:
            corrected[gy, gx] = 0.0

    added = (corrected >= 0.999) & (coverage < ink_cut)
    removed = (corrected <= 0.001) & (coverage > white_cut)
    # 安全断言：所有改动都必须落在圈內可动灰格。
    illegal = (added | removed) & ~mutable
    if illegal.any():  # pragma: no cover - 防御性
        raise RuntimeError("双线修版试图改动受保护像素，已中止。")

    extra_ink = solution["inkExtra"]
    extra_white = solution["whiteExtra"]
    if extra_ink > 0 and extra_white > 0:
        rerouted = "两条都改道"
    elif extra_ink > 0:
        rerouted = "墨桥"
    elif extra_white > 0:
        rerouted = "白槽"
    else:
        rerouted = "无（两条都贴原线）"

    rows = [
        {
            "线路": "墨桥", "状态": "改道" if extra_ink else "贴原线",
            "原线长px": solution["inkSoloLength"], "修后长px": solution["inkLength"],
            "实际多绕px": extra_ink, "允许最多多绕px": max_ink_extra,
            "新填墨格": int(added.sum()),
        },
        {
            "线路": "白槽", "状态": "改道" if extra_white else "贴原线",
            "原线长px": solution["whiteSoloLength"], "修后长px": solution["whiteLength"],
            "实际多绕px": extra_white, "允许最多多绕px": max_white_extra,
            "新清白格": int(removed.sum()),
        },
    ]
    route_data = {
        "inkPoints": [[iax / (width - 1), iay / (height - 1)], [ibx / (width - 1), iby / (height - 1)]],
        "whitePoints": [[wax / (width - 1), way / (height - 1)], [wbx / (width - 1), wby / (height - 1)]],
        "inkPathPx": ink_global_path,
        "whitePathPx": white_global_path,
        "inkExtra": extra_ink,
        "whiteExtra": extra_white,
        "rerouted": rerouted,
        "inkMinWidth": settings.get("inkWidth", settings.get("inkMinWidth", 2.0)),
        "whiteMinWidth": settings.get("whiteWidth", settings.get("whiteMinWidth", 2.0)),
    }
    annotated = render_route_annotation(
        base_preview, classes, arena, ink_global_path, white_global_path,
        {"ink": (iax, iay, ibx, iby), "white": (wax, way, wbx, wby)},
        solution, scale_hint=max(height, width),
    )
    repaired_preview = tint_coverage(corrected, ink.unit_rgb, job.paper.unit_rgb)
    change_preview = composite_preview(repaired_preview, [
        (added, (26, 145, 95), 0.55),
        (removed, (215, 70, 48), 0.55),
    ])
    summary = {
        "确认修版": "一张可用修版",
        "改道线路": rerouted,
        "墨桥多绕 px": extra_ink,
        "白槽多绕 px": extra_white,
        "墨桥线长 px": solution["inkLength"],
        "白槽线长 px": solution["whiteLength"],
        "填墨 px": int(added.sum()),
        "清白 px": int(removed.sum()),
    }
    warnings = []
    if rerouted.startswith("两条都"):
        warnings.append("两条线都未能贴住各自原线，已按总绕路最少的方案只确认这一张修版。")
    elif rerouted in {"墨桥", "白槽"}:
        extra = extra_ink if rerouted == "墨桥" else extra_white
        warnings.append(f"已只确认一张能用的修版：{rerouted}改道，实际多绕 {extra} px；斜角相接不算通。")
    else:
        warnings.append("两条线都能贴住原线同时走通，只需补足共用灰格的归属。")
    return Result(summary, [
        photo("routes", "双线走向与改道标注", annotated, "primary"),
        photo("retouch", "修版后实样", repaired_preview),
        photo("changes", "填墨/清白位置", change_preview),
        plate("corrected", "修版后墨版", corrected),
        csv_output("route-plan", "双线走向表", rows),
        json_output("route-data", "走线坐标", route_data),
    ], rows, warnings)


# ---------------------------------------------------------------------------
# 标注图
# ---------------------------------------------------------------------------

INK_ROUTE = (31, 95, 214)
WHITE_ROUTE = (224, 138, 24)
BLOCK_RED = (214, 54, 49)


def _font(size):
    cjk = _cjk_font_path()
    if cjk:
        try:
            return ImageFont.truetype(cjk, size)
        except OSError:
            pass
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # pragma: no cover
            return ImageFont.load_default()


_CJK_FONT = None
_CJK_CHECKED = False


def _cjk_font_path():
    global _CJK_FONT, _CJK_CHECKED
    if _CJK_CHECKED:
        return _CJK_FONT
    _CJK_CHECKED = True
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in candidates:
        try:
            ImageFont.truetype(path, 12)
            _CJK_FONT = path
            return path
        except OSError:
            continue
    try:
        import glob
        for pattern in ("/usr/share/fonts/**/*CJK*", "/usr/share/fonts/**/*wqy*", "/usr/local/share/fonts/**/*[Hh]an*"):
            hits = glob.glob(pattern, recursive=True)
            if hits:
                _CJK_FONT = hits[0]
                return _CJK_FONT
    except Exception:  # pragma: no cover
        pass
    return None


def _tags():
    return ("墨", "白") if _cjk_font_path() else ("I", "W")


def render_route_annotation(base_preview, classes, arena, ink_path, white_path, endpoints, solution,
                            scale_hint=600):
    """在实样底图上画圈、两条线、端点和改道说明；小图自动整数放大。"""
    base = Image.fromarray(np.rint(np.clip(base_preview, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    w, h = base.size
    factor = max(1, int(np.ceil(460 / max(1, max(w, h)))))
    if factor > 1:
        base = base.resize((w * factor, h * factor), Image.Resampling.NEAREST)
    canvas = base.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def S(p):
        return p[0] * factor, p[1] * factor

    # 圈选范围。
    ay, ax = np.nonzero(arena)
    if len(ay):
        box = [ax.min() * factor, ay.min() * factor, (ax.max() + 1) * factor, (ay.max() + 1) * factor]
        for k, color in ((5, (253, 246, 233, 150)), (2, (154, 92, 18, 255))):
            draw.ellipse([box[0] - k, box[1] - k, box[2] + k, box[3] + k], outline=color, width=2)

    def draw_path(path, color):
        if not path:
            return
        pts = [S(p) for p in path]
        if len(pts) >= 2:
            draw.line(pts, fill=(255, 255, 255, 210), width=max(5, factor + 3), joint="curve")
            draw.line(pts, fill=color + (235,), width=max(2, factor), joint="curve")
        r = max(3, factor + 1)
        for px, py in (pts[0], pts[-1]):
            draw.ellipse((px - r, py - r, px + r, py + r), fill=color + (255,), outline=(255, 255, 255, 255), width=2)

    draw_path(white_path, WHITE_ROUTE)
    draw_path(ink_path, INK_ROUTE)

    # 端点编号。
    ink_tag, white_tag = _tags()
    font = _font(max(13, 4 * factor))
    for key, tag, color in (("ink", ink_tag, INK_ROUTE), ("white", white_tag, WHITE_ROUTE)):
        if key not in endpoints:
            continue
        x1, y1, x2, y2 = endpoints[key]
        for i, (x, y) in enumerate(((x1, y1), (x2, y2)), 1):
            cx, cy = x * factor, y * factor
            r = max(8, 5 * factor)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(253, 246, 233, 245), outline=color + (255,), width=3)
            text = f"{tag}{i}"
            tb = draw.textbbox((0, 0), text, font=font)
            draw.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - tb[1]), text,
                      fill=(28, 34, 40, 255), font=font)

    canvas = Image.alpha_composite(canvas, overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    if solution is not None:
        ei, ew = solution["inkExtra"], solution["whiteExtra"]
        if _cjk_font_path():
            legend = [
                (f"墨桥{'改道 +' + str(ei) + ' px' if ei else '贴原线'}", INK_ROUTE),
                (f"白槽{'改道 +' + str(ew) + ' px' if ew else '贴原线'}", WHITE_ROUTE),
            ]
        else:
            legend = [
                (f"INK {'REROUTE +' + str(ei) + 'px' if ei else 'original +0'}", INK_ROUTE),
                (f"WHITE {'REROUTE +' + str(ew) + 'px' if ew else 'original +0'}", WHITE_ROUTE),
            ]
        big_font = _font(max(15, 5 * factor))
        y = 8
        for text, color in legend:
            box = draw.textbbox((10, y), text, font=big_font)
            draw.rectangle((6, y - 3, box[2] + 10, box[3] + 5), fill=(253, 246, 233, 235))
            draw.text((10, y), text, fill=color, font=big_font)
            y = box[3] + 12
    return canvas


def render_width_overlay(base, checks):
    """在版片上画复核通路与卡断点。base 为 0–1 RGB 或 PIL。"""
    image = Image.fromarray(np.rint(np.clip(base, 0, 1) * 255).astype(np.uint8)).convert("RGB") if not isinstance(base, Image.Image) else base.convert("RGB")
    w, h = image.size
    factor = max(1, int(np.ceil(520 / max(1, max(w, h)))))
    if factor > 1:
        image = image.resize((w * factor, h * factor), Image.Resampling.NEAREST).convert("RGB")
    canvas = image.convert("RGBA")
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    def S(px, py):
        return px * factor, py * factor

    font = _font(max(14, 5 * factor))
    y_cursor = 8
    for check, color in checks:
        path = check.get("widestPath")
        if path:
            # widestPath 是 flat index（基于原尺寸 mask）。
            mw = check.get("maskWidth", w)
            pts = []
            for idx in path:
                py, px = divmod(int(idx), mw)
                pts.append(S(px, py))
            if len(pts) >= 2:
                draw.line(pts, fill=color + (230,), width=max(2, factor), joint="curve")
        for key, kind in (("bottleneck", "pinch"), ("breakPoint", "break")):
            point = check.get(key)
            if not point:
                continue
            # 通过时不画红色卡断叉，避免把最宽走廊的控制断面误标成事故点。
            if check.get("widthConnected"):
                continue
            x, y = S(point[0], point[1])
            r = max(9, 5 * factor)
            draw.line((x - r, y - r, x + r, y + r), fill=BLOCK_RED + (255,), width=max(3, factor))
            draw.line((x - r, y + r, x + r, y - r), fill=BLOCK_RED + (255,), width=max(3, factor))
            draw.ellipse((x - r - 2, y - r - 2, x + r + 2, y + r + 2), outline=(255, 255, 255, 255), width=2)
            cjk = _cjk_font_path()
            label = ("卡断" if kind == "break" else "最窄") if cjk else ("BREAK" if kind == "break" else "NARROW")
            tb = draw.textbbox((0, 0), label, font=font)
            draw.rectangle((x + r, y - r, x + r + tb[2] + 8, y - r + tb[3] + 6), fill=(253, 246, 233, 240))
            draw.text((x + r + 4, y - r - 1), label, fill=BLOCK_RED, font=font)
        cjk = _cjk_font_path()
        net_key = check.get("net")
        is_ink = net_key == "ink" or (net_key is None and "墨桥" in check["label"])
        if cjk:
            text = f"{check['label']}：{check['verdict']}"
            text_color = color if check["widthConnected"] or check["verdict"] == "宽度通过" else BLOCK_RED
        else:
            net = "INK" if is_ink else "WHITE"
            verdict_en = {"宽度通过": "WIDTH OK", "宽度卡断": "TOO NARROW", "灰图已断": "BROKEN"}.get(check["verdict"], "NO ENDPOINT")
            extra = ""
            if check.get("bottleneck"):
                extra = f" @{check['bottleneck'][0]},{check['bottleneck'][1]}"
            text = f"{net}: {verdict_en}{extra}"
            text_color = (38, 125, 91) if check["widthConnected"] else BLOCK_RED
        tb = draw.textbbox((0, 0), text, font=font)
        draw.rectangle((6, y_cursor - 2, tb[2] + 14, y_cursor + tb[3] + 6), fill=(253, 246, 233, 238))
        draw.text((10, y_cursor), text, fill=text_color, font=font)
        y_cursor += tb[3] + 12
    return Image.alpha_composite(canvas, layer).convert("RGB")


# 命名兼容：不同测试/调用方可能使用的函数名。
plan_dual_routes = dual_route_repair
repair_dual_routes = dual_route_repair
route_repair = dual_route_repair
check_width_path = analyze_width_pair
width_connectivity = analyze_width_pair
solve_crossing = solve_two_routes
plan_crossing = solve_two_routes
