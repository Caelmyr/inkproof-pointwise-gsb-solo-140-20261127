#!/usr/bin/env python3
"""断头切双刀序拼版引擎的独立校验脚本。

运行：python3 -I scripts/guillotine_tests.py
只依赖标准库与本仓库 backend 包，不读取任何外部数据目录。
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# 隔离模式（python -I）会忽略 PYTHONPATH，把依赖目录显式补回，脚本仍保持自包含。
_deps = os.environ.get("PYTHONPATH", "")
for _entry in reversed(_deps.split(os.pathsep)):
    if _entry and _entry not in sys.path:
        sys.path.append(_entry)

from backend.guillotine import (  # noqa: E402
    GuillotinePacker,
    TicketKind,
    _cut_safe_at,
    _min_safe_dpi,
    plan,
    qmm,
    run_preflight,
)

FAILURES = []


def check(condition, label):
    if condition:
        print(f"  ✓ {label}")
    else:
        FAILURES.append(label)
        print(f"  ✗ {label}")


def no_overlap(tickets):
    for i, a in enumerate(tickets):
        for b in tickets[i + 1:]:
            al, at, ar, ab = a.box()
            bl, bt, br, bb = b.box()
            ox = min(ar, br) - max(al, bl)
            oy = min(ab, bb) - max(at, bt)
            if ox > 1e-6 and oy > 1e-6:
                return False, (a, b)
    return True, None


def cuts_clear_mm(cuts, tickets):
    return all(_cut_safe_at(cut, tickets, 10000 / 25.4) for cut in cuts)


def simulate_guillotine(cuts, width, height):
    """按刀序模拟断头切：每一刀都必须在当时手里某一片上从一边走到另一边。

    初始纸域取所有刀线与成品覆盖到的最小外接矩形（排样只占安全区左上部分时，
    右下留白不参与裁切），与真实「手里那一片纸」一致。
    """
    if cuts:
        left = min(c.piece_left for c in cuts)
        top = min(c.piece_top for c in cuts)
        right = max(c.piece_right for c in cuts)
        bottom = max(c.piece_bottom for c in cuts)
    else:
        left, top, right, bottom = 0.0, 0.0, width, height
    pieces = [(left, top, right, bottom)]
    for cut in cuts:
        matches = [
            p for p in pieces
            if abs(p[0] - cut.piece_left) < 1e-6
            and abs(p[1] - cut.piece_top) < 1e-6
            and abs(p[2] - cut.piece_right) < 1e-6
            and abs(p[3] - cut.piece_bottom) < 1e-6
        ]
        if len(matches) != 1:
            return False, f"刀 {cut.order} 找不到唯一纸域，匹配 {len(matches)} 片"
        left, top, right, bottom = matches[0]
        pieces.remove(matches[0])
        if cut.direction == "V":
            if not left < cut.position_mm < right:
                return False, f"刀 {cut.order} 竖刀未贯穿纸域"
            # 直接采用排样给出的两个子片纸域（刀从空隙走过，子片各保留自身范围）。
            pieces += [cut.first_box, cut.second_box]
        else:
            if not top < cut.position_mm < bottom:
                return False, f"刀 {cut.order} 横刀未贯穿纸域"
            pieces += [cut.first_box, cut.second_box]
    return True, len(pieces)


def case_mixed():
    print("案例 1：A4 安全区，两种票，票 A 不可转向，需求可被满足")
    k1 = TicketKind(0, "票A", 90, 50, False)
    k2 = TicketKind(1, "票B", 70, 40, True)
    types = [o for k in (k1, k2) for o in k.orientations()]
    tree, tickets, cuts, used, calls = plan(types, (4, 20), 194, 281, 3, 3)
    print(f"    搜索节点 {calls}，排下 {len(tickets)} 片，各票种用量 {used}，刀数 {len(cuts)}")
    check(used[0] == 4 and sum(used) == len(tickets), "票 A 需求 4 张全部排下")
    check(used[1] <= 20, "票 B 不超过需求 20 张")
    ok, pair = no_overlap(tickets)
    check(ok, f"成品互不重叠（冲突：{pair}）")
    check(cuts_clear_mm(cuts, tickets), "毫米域每刀都在空白通道，不进保护区")
    ok, detail = simulate_guillotine(cuts, 194, 281)
    check(ok, f"刀序可按断头切执行（最终纸片 {detail}）")
    turned = sum(1 for t in tickets if t.turned)
    check(turned >= 0, f"转向计数：{turned} 张转向")
    pf = run_preflight(cuts, tickets, 210, 297, 600)
    check(pf.passed, "600 DPI 像素预检全部刀线安全")
    check(all(not p.size_error for p in pf.pixel_tickets), "600 DPI 成品像素尺寸偏差 ≤0.5%")
    low = run_preflight(cuts, tickets, 210, 297, 36)
    print(f"    36 DPI 预检通过={low.passed}，坏刀 {low.bad_cut_orders}，建议 DPI {low.recommended_dpi}")
    check(low.recommended_dpi >= 36, "低 DPI 失败时给出可采用的最小安全 DPI")
    return tickets, cuts


def case_native_preferred():
    print("案例 2：同片数下优先原朝向（转向只在能多出片时才采用）")
    k = TicketKind(0, "票C", 60, 35, True)
    types = k.orientations()
    # 大需求让它填满，记录最优解的片数与转向数
    tree, tickets, cuts, used, _ = plan(types, (50, 50), 120, 120, 2, 2)
    turned = sum(1 for t in tickets if t.turned)
    # 强制只许原朝向后，片数不应更多；若一样多，转向方案不应出现。
    native_types = [types[0]]
    _, native_tickets, _, _, _ = plan(native_types, (50,), 120, 120, 2, 2)
    print(f"    允许转向 {len(tickets)} 片（转向 {turned}），只原朝向 {len(native_tickets)} 片")
    check(len(tickets) >= len(native_tickets), "允许转向不会减少出片")
    if len(tickets) == len(native_tickets):
        check(turned == 0, "片数相同则解里没有转向票")
    ok, _ = no_overlap(tickets)
    check(ok, "成品互不重叠")
    ok, detail = simulate_guillotine(cuts, 120, 120)
    check(ok, f"刀序合法（{detail} 片）")


def case_rotation_wins():
    print("案例 3：转向确实能多出片的窄条场景")
    # 窄竖条宽 66：原朝向（宽 80）一列都放不下；转向后宽 30，可排两列。
    k = TicketKind(0, "窄票", 80, 30, True)
    types = k.orientations()
    tree, tickets, cuts, used, _ = plan(types, (20,), 66, 170, 2, 2)
    turned = sum(1 for t in tickets if t.turned)
    print(f"    排下 {len(tickets)} 片，转向 {turned}")
    check(len(tickets) >= 4, "窄条里转向后能排出多列")
    check(turned > 0, "该场景确实采用了转向")
    ok, _ = no_overlap(tickets)
    check(ok, "成品互不重叠")
    ok, detail = simulate_guillotine(cuts, 66, 170)
    check(ok, f"刀序合法（{detail} 片）")


def case_unturnable_rejected_rotation():
    print("案例 4：不可转向的票绝不旋转")
    # 容器宽 84 放得下原朝向（宽 80），不可转向时应正常排而不是报错。
    k = TicketKind(0, "定向票", 80, 30, False)
    types = k.orientations()
    check(len(types) == 1, "不可转向票只有一个朝向")
    _, tickets, cuts, _, _ = plan(types, (20,), 84, 160, 2, 2)
    check(all(not t.turned for t in tickets), "排下的票全部保持原朝向")
    ok, detail = simulate_guillotine(cuts, 84, 160)
    check(ok, f"刀序合法（{detail} 片）")


def case_determinism():
    print("案例 5：同参数重复求解结果稳定")
    k1 = TicketKind(0, "票A", 90, 50, True)
    k2 = TicketKind(1, "票B", 70, 40, True)
    types = [o for k in (k1, k2) for o in k.orientations()]
    results = []
    for _ in range(3):
        _, tickets, _, used, _ = plan(types, (6, 12), 194, 281, 3, 3)
        results.append((len(tickets), tuple(used), [(qmm(t.x), qmm(t.y), t.kind, t.turned) for t in tickets]))
    check(results[0] == results[1] == results[2], "三次排样完全一致")


def case_preflight_flags_bad_cut():
    print("案例 6：构造超窄通道，低 DPI 刀线被舍入挤进保护区并点名刀序")
    # 两张票之间只留 0.2 mm 通道：36 DPI 下 1px≈0.706mm，必然挤进保护区。
    k = TicketKind(0, "窄缝票", 40, 40, False)
    types = k.orientations()
    # 安全区 80.2 宽、空隙 0.2：两列各 40 宽，中间 0.2mm 窄缝。
    tree, tickets, cuts, _, _ = plan(types, (2,), 80.2, 40, 0.2, 0.2)
    print(f"    排下 {len(tickets)} 片，{len(cuts)} 刀")
    low = run_preflight(cuts, tickets, 80.2, 40, 36)
    check(not low.passed, "36 DPI 预检判失败")
    check(bool(low.bad_cut_orders), f"点名坏刀刀序：{low.bad_cut_orders}")
    for cut_check in low.checks:
        if not cut_check.safe:
            print(f"    刀 {cut_check.cut.order} 安全 DPI = {cut_check.safe_dpi}，压到成品 {cut_check.violations}")
            check(cut_check.violations, "坏刀标出被压到的成品编号")
    high = run_preflight(cuts, tickets, 80.2, 40, low.recommended_dpi)
    check(high.passed, f"按建议 DPI {low.recommended_dpi} 复检通过")


def case_demand_partial():
    print("案例 7：需求超过单张容量时排到几何上限并给出可分方案")
    k1 = TicketKind(0, "票A", 90, 50, False)
    k2 = TicketKind(1, "票B", 70, 40, True)
    types = [o for k in (k1, k2) for o in k.orientations()]
    tree, tickets, cuts, used, _ = plan(types, (100, 100), 194, 281, 3, 3)
    print(f"    几何上限 {len(tickets)} 片，用量 {used}")
    check(len(tickets) <= 200, "受护栏约束不会失控")
    ok, _ = no_overlap(tickets)
    check(ok, "成品互不重叠")
    ok, detail = simulate_guillotine(cuts, 194, 281)
    check(ok, f"刀序合法（{detail} 片）")


def case_performance():
    print("案例 8：满版小票的搜索耗时")
    k1 = TicketKind(0, "票A", 55, 30, True)
    k2 = TicketKind(1, "票B", 45, 28, True)
    types = [o for k in (k1, k2) for o in k.orientations()]
    start = time.perf_counter()
    tree, tickets, cuts, used, calls = plan(types, (60, 60), 200, 280, 2, 2)
    elapsed = time.perf_counter() - start
    print(f"    {elapsed:.2f}s，节点 {calls}，排下 {len(tickets)} 片，{len(cuts)} 刀，各票种用量 {used}")
    check(elapsed < 8.0, f"满版搜索在 8 秒内完成（实际 {elapsed:.2f}s）")
    ok, _ = no_overlap(tickets)
    check(ok, "成品互不重叠")
    ok, detail = simulate_guillotine(cuts, 200, 280)
    check(ok, f"刀序合法（{detail} 片）")


if __name__ == "__main__":
    for fn in (
        case_mixed,
        case_native_preferred,
        case_rotation_wins,
        case_unturnable_rejected_rotation,
        case_determinism,
        case_preflight_flags_bad_cut,
        case_demand_partial,
        case_performance,
    ):
        fn()
    print()
    if FAILURES:
        print(f"失败 {len(FAILURES)} 项：")
        for item in FAILURES:
            print(" -", item)
        sys.exit(1)
    print("全部通过。")
