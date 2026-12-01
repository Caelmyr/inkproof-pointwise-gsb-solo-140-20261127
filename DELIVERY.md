# InkProof 三槽黑墨作业 · 交付入口（gsb_solo_140_19）

**本次可送机单（工位读这个包的 `order.json.exposureProgram`，格式 `inkproof-film-slots/1`）：**

- `deliverables/inkproof-film-slots-order.zip`
- 解包目录：`deliverables/inkproof-film-slots-order/order.json`

**决定：本次直接开始「套版边线复核」（master + edge-register-01 + edge-register-02 三键）；
「字样复校」两张签样已留样，须另单出片**，备用包：
`deliverables/followup/inkproof-film-slots-order-glyph-check.zip`。

完整说明与核验：

- `deliverables/送机决定与交接说明.md`（决策、装片、优化论证、交接指引）
- `deliverables/核验报告.md` + `deliverables/verification-report.json`（回包真片/真指令的全序列核验与携带墨定位）
- `deliverables/交付清单.json`（全部产物 SHA-256）
- `deliverables/inkproof-work-order-留样交接.zip`（普通印层台交接包，可导阅，但不含机器表、不是送机单）
- 留样库：`data/press.sqlite`（工单「黑墨三槽切换作业·gsb_solo_140_19」，3 条置顶 run）
- 构建/核验脚本：`inkjob/scripts/`（`build_order.py`、`verify_package.py`、`search3.py`、`finalize_audit_run.py`）

核验结论：合同/哈希/原图链路通过；开机全关起，120 条长度≤4 按键序列＋20 条随机长序列＋120 步交替
切换，实际出片与各键原签图逐点 0 差异。
