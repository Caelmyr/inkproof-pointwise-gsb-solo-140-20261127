# 工位回包核验报告（glyph）

- 被审回包：`/workspace/deliverables/followup/inkproof-film-slots-order-glyph-check.zip`
- 回包 ZIP SHA-256：`6f8568cc29605134881a2f03af39b132077c57a4798b8dc76c6546a30655ff6d`
- 合同格式：`inkproof-film-slots/1`；画布 740×560
- 槽片哈希全部一致：True；原图链路逐点一致：True
- **结论：合同有效=True，任意切换逐点一致=True，可作为本次可送机单=True**

## 1. order.json exposureProgram 实际指令

| 键名 | 命令[槽1,槽2,槽3] | 对应参考黑像素 |
|---|---|---|
| `master` | `[1, 0, 0]` | 205170 |
| `glyph-check-01` | `[0, 1, 0]` | 146330 |
| `glyph-check-02` | `[0, 0, 1]` | 146333 |

槽片登记（包内 path / sha256）：
- 槽 1：`slots/slot-1.png` `f1ca279f26d0295deb05b0e6faa24387861aac1f345ec115b2b582aa32abd378`
- 槽 2：`slots/slot-2.png` `be69a73b304995e624df40d5451b7bafca7f940799870ab516a6cb04828fb367`
- 槽 3：`slots/slot-3.png` `3af2b82ce9576f70ce66090517990285f58d1a9f95b184d38796a1e21aec2c5d`

## 2. 从回包真一位片与实际指令执行（开机三槽全关，null 沿用前值）

- 开机空台渲染全白：True
- 单键从空台点按（仅基线，不足以证明切换安全）：
  - `master` 执行后槽态 [1, 0, 0]：多墨 0 px，少墨 0 px
  - `glyph-check-01` 执行后槽态 [0, 1, 0]：多墨 0 px，少墨 0 px
  - `glyph-check-02` 执行后槽态 [0, 0, 1]：多墨 0 px，少墨 0 px
- 有序换键转移（6 个有向对）：全部一致=True
- 长度 1–4 按键序列穷举：120 条，全部逐点一致=True，全程最大多墨/少墨=0/0 px
- 20 条种子随机 60 步长序列：全部一致=True；120 步交替连切：一致=True
- **本签定表在任意切换下逐点等于原签图：True**

原因：本单每个键的三条命令都显式给出 0/1（全表无 `null`），键执行后槽态被整体赋值为该键登记子集，不继承前键；因此不存在上一键实墨跟进。

## 3. 携带墨探针：若改用只开不关的 null 表（同一批真槽片）

为复现题目警示的“上一个键留下的实墨跟进下一份”，用同一套槽片执行缺陷表 （每个键只把自己的槽置 1，其余 `null` 沿用）：

### 序列 `master → glyph-check-01`
- 按 `master` 后槽态 [1, 0, 0]：多墨 **0** px（0 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-pair01-master.png`
- 按 `glyph-check-01` 后槽态 [1, 1, 0]：多墨 **58840** px（51 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-pair01-glyph-check-01.png`
  - 跟进墨实路径：槽 1 `slots/slot-1.png`（sha256 `f1ca279f26d0295d…`），在本键多墨区贡献 58840 个黑像素
  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：
    - 21478 px；bbox=[119, 146, 325, 334]；样例点=[[226, 146], [227, 146], [228, 146], [229, 146]]
    - 14219 px；bbox=[95, 125, 368, 359]；样例点=[[95, 125], [96, 125], [97, 125], [98, 125]]
    - 11285 px；bbox=[325, 125, 483, 280]；样例点=[[376, 125], [377, 125], [378, 125], [379, 125]]
    - 7087 px；bbox=[571, 73, 666, 313]；样例点=[[575, 73], [576, 73], [577, 73], [578, 73]]
    - 1560 px；bbox=[482, 186, 499, 294]；样例点=[[483, 186], [483, 187], [483, 188], [484, 188]]

### 序列 `master → glyph-check-01 → glyph-check-02`
- 按 `master` 后槽态 [1, 0, 0]：多墨 **0** px（0 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-full-master.png`
- 按 `glyph-check-01` 后槽态 [1, 1, 0]：多墨 **58840** px（51 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-full-glyph-check-01.png`
  - 跟进墨实路径：槽 1 `slots/slot-1.png`（sha256 `f1ca279f26d0295d…`），在本键多墨区贡献 58840 个黑像素
  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：
    - 21478 px；bbox=[119, 146, 325, 334]；样例点=[[226, 146], [227, 146], [228, 146], [229, 146]]
    - 14219 px；bbox=[95, 125, 368, 359]；样例点=[[95, 125], [96, 125], [97, 125], [98, 125]]
    - 11285 px；bbox=[325, 125, 483, 280]；样例点=[[376, 125], [377, 125], [378, 125], [379, 125]]
    - 7087 px；bbox=[571, 73, 666, 313]；样例点=[[575, 73], [576, 73], [577, 73], [578, 73]]
    - 1560 px；bbox=[482, 186, 499, 294]；样例点=[[483, 186], [483, 187], [483, 188], [484, 188]]
- 按 `glyph-check-02` 后槽态 [1, 1, 1]：多墨 **58837** px（46 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-full-glyph-check-02.png`
  - 跟进墨实路径：槽 1 `slots/slot-1.png`（sha256 `f1ca279f26d0295d…`），在本键多墨区贡献 58837 个黑像素
  - 跟进墨实路径：槽 2 `slots/slot-2.png`（sha256 `be69a73b304995e6…`），在本键多墨区贡献 3988 个黑像素
  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：
    - 21478 px；bbox=[119, 146, 325, 334]；样例点=[[226, 146], [227, 146], [228, 146], [229, 146]]
    - 18546 px；bbox=[325, 73, 569, 294]；样例点=[[552, 73], [553, 73], [554, 73], [555, 73]]
    - 14219 px；bbox=[95, 125, 368, 359]；样例点=[[95, 125], [96, 125], [97, 125], [98, 125]]
    - 3210 px；bbox=[593, 216, 641, 313]；样例点=[[641, 216], [640, 217], [641, 217], [638, 218]]
    - 313 px；bbox=[571, 238, 587, 265]；样例点=[[571, 238], [572, 238], [573, 238], [574, 238]]

### 序列 `glyph-check-02 → glyph-check-01`
- 按 `glyph-check-02` 后槽态 [0, 0, 1]：多墨 **0** px（0 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-reversePair-glyph-check-02.png`
- 按 `glyph-check-01` 后槽态 [0, 1, 1]：多墨 **3991** px（26 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-reversePair-glyph-check-01.png`
  - 跟进墨实路径：槽 3 `slots/slot-3.png`（sha256 `3af2b82ce9576f70…`），在本键多墨区贡献 3991 个黑像素
  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：
    - 3500 px；bbox=[575, 73, 666, 238]；样例点=[[575, 73], [576, 73], [577, 73], [578, 73]]
    - 23 px；bbox=[561, 112, 583, 112]；样例点=[[561, 112], [562, 112], [563, 112], [564, 112]]
    - 23 px；bbox=[561, 117, 583, 117]；样例点=[[561, 117], [562, 117], [563, 117], [564, 117]]
    - 23 px；bbox=[561, 122, 583, 122]；样例点=[[561, 122], [562, 122], [563, 122], [564, 122]]
    - 23 px；bbox=[561, 127, 583, 127]；样例点=[[561, 127], [562, 127], [563, 127], [564, 127]]

### 序列 `glyph-check-01 → glyph-check-02`
- 按 `glyph-check-01` 后槽态 [0, 1, 0]：多墨 **0** px（0 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-pair12-glyph-check-01.png`
- 按 `glyph-check-02` 后槽态 [0, 1, 1]：多墨 **3988** px（24 个连通区），少墨 0 px；差异图 `/workspace/inkjob/verify-evidence/glyph/glyph-carryover-pair12-glyph-check-02.png`
  - 跟进墨实路径：槽 2 `slots/slot-2.png`（sha256 `be69a73b304995e6…`），在本键多墨区贡献 3988 个黑像素
  - 多墨位置（最大连通区，坐标为 [x,y] 像素，原点左上）：
    - 3808 px；bbox=[478, 73, 569, 238]；样例点=[[552, 73], [553, 73], [554, 73], [555, 73]]
    - 11 px；bbox=[611, 212, 621, 212]；样例点=[[611, 212], [612, 212], [613, 212], [614, 212]]
    - 10 px；bbox=[620, 202, 629, 202]；样例点=[[620, 202], [621, 202], [622, 202], [623, 202]]
    - 10 px；bbox=[616, 207, 625, 207]；样例点=[[616, 207], [617, 207], [618, 207], [619, 207]]
    - 9 px；bbox=[623, 112, 631, 112]；样例点=[[623, 112], [624, 112], [625, 112], [626, 112]]

## 4. 普通交接包甄别

- `/workspace/deliverables/inkproof-work-order-留样交接.zip`
- order.json type=`inkproof-work-order/1`；含 exposureProgram=False
- 判定：普通 inkproof-work-order/1 交接包：可导入导阅/留样，但不含 exposureProgram，不能报为本次 inkproof-film-slots/1 送机单

## 5. 原图链路

- `glyph-check-01` ← `demo/window.png`：逐点一致=True，源 sha256 `e96c33e30094ed54…`
- `glyph-check-02` ← `demo/window-revision.png`：逐点一致=True，源 sha256 `82c94713d84b5a85…`
- `edge-register-01` ← `demo/plate-blue.png`：逐点一致=True，源 sha256 `ca2fce6703c2f909…`
- `edge-register-02` ← `demo/plate-coral.png`：逐点一致=True，源 sha256 `4fa360c028b9dbe4…`
- `master` ← `derived`：逐点一致=True
