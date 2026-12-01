# InkProof 黑墨三槽交接包（本次送机单·套版边线复核完整后道）

- 合同：order.json -> exposureProgram，format = inkproof-film-slots/1
- 画布：740 x 560（与 demo 原图同格）
- 槽位（按槽序）：
  - 槽 1：slots/slot-1.png  sha256=f1ca279f26d0295deb05b0e6faa24387861aac1f345ec115b2b582aa32abd378  对应签样 master
  - 槽 2：slots/slot-2.png  sha256=0694f22f502f4ce44fa10316a6bab46c8d4423d68511504d7ef6e7ecfa8ce4f0  对应签样 edge-register-01
  - 槽 3：slots/slot-3.png  sha256=a870f903b7f3f44933589f6e115fadee08214d051a88b4afa9263feb1741ac55  对应签样 edge-register-02
- 已签快捷键 referenceNames：master, edge-register-01, edge-register-02
- 命令（[槽1,槽2,槽3]；1开/0关/null沿用）：
  - master: [1, 0, 0]
  - edge-register-01: [0, 1, 0]
  - edge-register-02: [0, 0, 1]
- 开机三槽全关；本表全部命令显式赋值，任意切换逐点等于原签图。
- 决定：本次送机单·套版边线复核完整后道
  - 可直接开始：套版边线复核（两张已签核样可在同一套三槽片上快捷切换）
  - 等待：字样复校（glyph-check-01/02 未装机；须另开一单，装 master＋字样一对）
- references/ 内另含本次未装机的另一个后道一对签样与 master 原件，供接班选回原留样核对。
