"use strict";

const dom = Object.fromEntries([
  "projectSelect", "newProject", "importPackage", "exportPackage", "editProject", "projectTitle", "paperDot",
  "projectNote", "assetCount", "zoneCount", "runCount", "libraryContent", "upload", "uploadFiles", "uploadZip",
  "viewEyebrow", "viewTitle", "viewTabs", "zoom", "viewport", "artBoard", "mainImage", "guideOverlay",
  "emptyView", "imageMeta", "imageActions", "outputs", "runDetails", "categories", "toolSelect", "toolIntro",
  "sourceSection", "workForm", "toolFields", "runTool", "toast", "dialog", "dialogForm", "dialogTitle", "closeDialog",
  "dialogBody", "dialogError", "cancelDialog", "dialogSubmit",
].map((id) => [id, document.getElementById(id)]));

const state = {
  project: null, projects: [], tools: new Map(), categories: {}, tool: null, toolCategory: null,
  sourceId: null, inputIds: [], view: "source", shelf: "assets", fitting: true,
  run: null, previewKey: null, recorder: null, busy: false, dialogAction: null, toastTimer: null,
};

const roleNames = {sample: "取样", protect: "保护", warning: "核查", exclude: "排除", anchor: "定位"};
const roleColors = {sample: "#2b758f", protect: "#bb4c3f", warning: "#9a621f", exclude: "#564d66", anchor: "#4b6d46"};
const nowText = new Intl.DateTimeFormat("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function button(text, className, callback) {
  const element = node("button", text, className);
  element.type = "button";
  element.addEventListener("click", callback);
  return element;
}

function link(text, href, className) {
  const element = node("a", text, className);
  element.href = href;
  return element;
}

function option(value, text) {
  const item = node("option", text);
  item.value = value;
  return item;
}

function thumbnail(src) {
  const pic = node("img");
  pic.src = src;
  pic.loading = "lazy";
  pic.alt = "";
  return pic;
}

function projectPath(path = "", id = state.project?.id) {
  return "/api/projects/" + id + path;
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    method: options.method || "GET",
    headers: options.json === undefined ? {} : {"Content-Type": "application/json"},
    body: options.json === undefined ? options.form : JSON.stringify(options.json),
    signal: options.signal,
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.error || "请求失败，状态 " + response.status);
  }
  return options.blob ? response.blob() : response.json();
}

async function tryAction(action) {
  try {
    await action();
  } catch (err) {
    announce(err.message, true);
  }
}

function announce(text, bad = false) {
  clearTimeout(state.toastTimer);
  dom.toast.textContent = text;
  dom.toast.classList.toggle("bad", bad);
  dom.toast.hidden = !text;
  state.toastTimer = setTimeout(() => { dom.toast.hidden = true; }, bad ? 8000 : 3600);
}

function setSelected(buttons, key, value) {
  for (const element of buttons) {
    const active = element.dataset[key] === value;
    element.classList.toggle("selected", active);
    element.setAttribute("aria-pressed", String(active));
  }
}

function currentAsset(id = state.sourceId) {
  return state.project?.assets.find((entry) => entry.id === id);
}

function currentOutput() {
  return state.run?.outputs.find((entry) => entry.key === state.previewKey);
}

function updateProjectOption() {
  const current = state.project?.id;
  dom.projectSelect.replaceChildren(...state.projects.map((item) => option(item.id, item.title)));
  if (current) dom.projectSelect.value = current;
}

async function showProjects() {
  const {projects} = await api("/api/projects");
  state.projects = projects;
  updateProjectOption();
}

async function loadProject(id, {keep = false} = {}) {
  const {project} = await api(projectPath("", id));
  if (!keep) {
    state.sourceId = project.assets[0]?.id ?? null;
    state.inputIds = state.sourceId ? [state.sourceId] : [];
    state.run = null;
    state.previewKey = null;
    state.view = "source";
    state.recorder = null;
  }
  state.project = project;
  localStorage.setItem("inkproof-project", id);
  if (!currentAsset()) state.sourceId = project.assets[0]?.id ?? null;
  state.inputIds = state.inputIds.filter((id) => Boolean(currentAsset(id)));
  renderWorkspace();
}

function renderWorkspace() {
  const project = state.project;
  if (!project) return;
  dom.projectTitle.textContent = project.title;
  dom.projectNote.textContent = project.note;
  dom.paperDot.style.backgroundColor = project.paper.color;
  dom.paperDot.title = "纸张颜色 " + project.paper.color;
  updateProjectOption();
  renderLibrary();
  renderInputSelection();
  renderCanvas();
}

function activateAsset(id, replaceInput) {
  state.sourceId = id;
  state.view = "source";
  if (state.recorder?.type === "points") stopCapture();
  if (replaceInput && state.tool?.maxInputs === 1) state.inputIds = [id];
  renderCanvas();
  renderLibrary();
  renderInputSelection();
}

function addInput(id) {
  if (!currentAsset(id) || state.inputIds.includes(id) || state.tool?.maxInputs === 0) return;
  if (state.tool?.maxInputs === 1) {
    state.inputIds = [id];
  } else if (state.inputIds.length < state.tool.maxInputs) {
    state.inputIds.push(id);
  } else {
    announce("此工具最多能选 " + state.tool.maxInputs + " 张。先移除一张原稿。", true);
    return;
  }
  renderInputSelection();
  renderLibrary();
}

function removeInput(id) {
  state.inputIds = state.inputIds.filter((item) => item !== id);
  renderInputSelection();
  renderLibrary();
}

function assetsShelf() {
  const list = document.createDocumentFragment();
  if (!state.project.assets.length) list.append(node("p", "导入你自己的原稿以开始。", "note-row"));
  for (const asset of state.project.assets) {
    const row = node("div", null, "asset-row");
    row.classList.toggle("active", asset.id === state.sourceId);
    const show = button("", "", () => activateAsset(asset.id, true));
    show.append(thumbnail(asset.thumbnail));
    const label = node("span");
    label.append(node("strong", asset.title), node("small", `${asset.width} × ${asset.height} · ${asset.format}`));
    show.append(label);
    const action = state.inputIds.indexOf(asset.id);
    const select = button(action > -1 ? String(action + 1) : "+", "input-badge", () => {
      if (action > -1) removeInput(asset.id);
      else addInput(asset.id);
    });
    select.classList.toggle("on", action > -1);
    select.disabled = state.tool?.maxInputs === 0;
    select.setAttribute("aria-label", (action > -1 ? "移除 " : "参与加工 ") + asset.title);
    row.append(show, select);
    list.append(row);
  }
  return list;
}

function zonesShelf() {
  const list = document.createDocumentFragment();
  if (state.recorder?.type === "zone") {
    list.append(node("p", "从工作图上拖出所需区域。", "note-row"));
    list.append(button("取消标定", "small-button", stopCapture));
  } else {
    const add = button("图上圈出工作区", "tool-button", () => {
      if (!currentAsset()) {
        announce("先选一张原稿再标定。", true);
        return;
      }
      state.view = "source";
      state.recorder = {type: "zone", start: null, end: null};
      renderCanvas();
      renderLibrary();
    });
    add.disabled = !state.project.assets.length;
    list.append(add);
  }
  for (const zone of state.project.zones) {
    const row = node("div", null, "zone-row");
    const chip = node("span", "", "zone-symbol " + zone.role);
    chip.style.borderColor = roleColors[zone.role];
    const remove = button("删除", "small-button", () => tryAction(async () => {
      await updateConfiguration({zones: state.project.zones.filter((item) => item.name !== zone.name)});
      announce("已删除工作区");
    }));
    remove.setAttribute("aria-label", "删除 " + zone.name);
    row.append(chip, node("strong", zone.name), node("small", roleNames[zone.role]), remove);
    list.append(row);
  }
  return list;
}

function historyShelf() {
  const list = document.createDocumentFragment();
  if (!state.project.runs.length) list.append(node("p", "加工结果会保存在这里。", "note-row"));
  for (const entry of state.project.runs) {
    const row = node("div", null, "history-row");
    row.classList.toggle("active", state.run?.id === entry.id);
    const item = button("", "", () => tryAction(async () => {
      const result = await api("/api/runs/" + entry.id);
      showRun(result.run);
    }));
    item.append(thumbnail(entry.preview));
    const text = node("span");
    text.append(node("strong", state.tools.get(entry.operation)?.title || entry.operation));
    text.append(node("small", (entry.pinned ? "置顶 · " : "") + nowText.format(new Date(entry.createdAt))));
    if (entry.note) item.title = entry.note;
    item.append(text);
    row.append(item);
    list.append(row);
  }
  return list;
}

function renderLibrary() {
  if (!state.project) return;
  dom.assetCount.textContent = state.project.assets.length;
  dom.zoneCount.textContent = state.project.zones.length;
  dom.runCount.textContent = state.project.runs.length;
  setSelected(document.querySelectorAll("[data-library]"), "library", state.shelf);
  const content = {assets: assetsShelf, zones: zonesShelf, archive: historyShelf}[state.shelf];
  dom.libraryContent.replaceChildren(content());
}

function reorderInput(index) {
  const previous = state.inputIds[index - 1];
  state.inputIds[index - 1] = state.inputIds[index];
  state.inputIds[index] = previous;
  renderInputSelection();
  renderLibrary();
}

function renderInputSelection() {
  if (!state.project || !state.tool) return;
  const tool = state.tool;
  const entries = [node("h3", "参与加工的原稿")];
  if (!tool.maxInputs) {
    entries.push(node("small", "这项工作仅用工单专色和纸张。"));
  } else {
    entries.push(node("small", `需 ${tool.minInputs}${tool.minInputs !== tool.maxInputs ? "–" + tool.maxInputs : ""} 张 · 按下列顺序`));
    for (const [index, id] of state.inputIds.entries()) {
      const a = currentAsset(id);
      if (!a) continue;
      const row = node("div", null, "input-entry");
      const move = button("上移", "small-button", () => reorderInput(index));
      move.disabled = index === 0;
      move.setAttribute("aria-label", "上移 " + a.title);
      const remove = button("移除", "small-button", () => removeInput(id));
      remove.setAttribute("aria-label", "移除参与稿 " + a.title);
      row.append(node("span", index + 1), node("span", a.title), move, remove);
      entries.push(row);
    }
    const picker = node("select", null, "input-choice");
    picker.setAttribute("aria-label", "添加到参与原稿");
    picker.append(option("", "添加到参与原稿"));
    for (const asset of state.project.assets) {
      if (!state.inputIds.includes(asset.id)) picker.append(option(asset.id, asset.title));
    }
    picker.disabled = picker.options.length < 2;
    picker.addEventListener("change", () => addInput(picker.value));
    entries.push(picker);
  }
  dom.sourceSection.replaceChildren(...entries);
  updateRunButton();
}

function showRun(run) {
  state.recorder = null;
  state.run = run;
  state.previewKey = run.outputs.find((item) => item.role === "primary").key;
  state.view = "result";
  renderCanvas();
  renderLibrary();
}

function currentImage() {
  const output = state.view === "result" ? currentOutput() : null;
  if (output) {
    return {url: output.href, name: output.label, meta: `${output.width} × ${output.height} px · PNG`, type: "result", item: output};
  }
  const asset = currentAsset();
  if (!asset || state.view === "result") return null;
  return {
    url: asset.image, name: asset.title, type: "asset", item: asset,
    meta: `${asset.width} × ${asset.height} px · ${asset.format}${asset.metadata.hasTransparency ? " · 透明" : ""}`,
  };
}

function renderCanvas() {
  const info = currentImage();
  dom.viewEyebrow.textContent = state.view === "source" ? "原稿" : "校样";
  dom.viewTitle.textContent = info?.name || (state.view === "source" ? "导入一张图" : "尚无校样");
  setSelected(dom.viewTabs.querySelectorAll("button"), "view", state.view);
  dom.zoom.textContent = state.fitting ? "适应窗口" : "原尺寸";
  dom.zoom.disabled = !info;
  dom.viewport.classList.toggle("native", !state.fitting);
  dom.emptyView.hidden = Boolean(info);
  dom.mainImage.hidden = !info;
  dom.guideOverlay.hidden = !info || state.view !== "source";
  dom.guideOverlay.classList.toggle("editing", Boolean(state.recorder));
  dom.imageMeta.textContent = info?.meta || "";
  dom.imageActions.replaceChildren();
  if (info) {
    if (dom.mainImage.getAttribute("src") !== info.url) dom.mainImage.src = info.url;
    dom.mainImage.alt = info.name;
    if (info.type === "asset") {
      dom.imageActions.append(link("下载原稿", info.item.source));
    } else {
      dom.imageActions.append(link("下载本图", info.url + "?download=1"));
      dom.imageActions.append(button("收为原稿", "small-button", () => showAdopt(info.item)));
    }
  }
  renderOutputs();
  requestAnimationFrame(drawGuides);
}

function renderOutputs() {
  const run = state.view === "result" ? state.run : null;
  dom.outputs.hidden = !run;
  dom.runDetails.hidden = !run;
  if (!run) return;
  const entries = [];
  for (const item of run.outputs) {
    if (item.mime.startsWith("image/")) {
      entries.push(button(item.label, "output-chip" + (item.key === state.previewKey ? " selected" : ""), () => {
        state.previewKey = item.key;
        renderCanvas();
      }));
    } else {
      entries.push(link("下载 " + item.label, item.href + "?download=1", "output-chip"));
    }
  }
  dom.outputs.replaceChildren(...entries);
  const title = node("h3", state.tools.get(run.operation)?.title || run.operation);
  const metrics = node("dl", null, "metrics");
  for (const [key, value] of Object.entries(run.summary)) {
    const cell = node("div");
    cell.append(node("dt", key), node("dd", value === null ? "—" : String(value)));
    metrics.append(cell);
  }
  const content = [title, metrics];
  content.push(...run.warnings.map((warning) => node("p", warning, "result-warning")));
  if (run.table.length) content.push(resultTable(run.table));
  const actions = node("div", null, "archive-actions");
  actions.append(
    button(run.pinned ? "取消置顶" : "置顶留样", "small-button", () => tryAction(async () => {
      await updateRun({pinned: !run.pinned});
    })),
    button("留样备注", "small-button", () => showNote(run)),
    button("复作留样", "small-button", () => showRepeat(run)),
  );
  if (isDualRun(run)) {
    actions.append(button("带入出片前细线检查", "small-button carry-preflight", () => tryAction(() => carryToPreflight(run))));
  }
  if (run.note) actions.append(node("span", run.note));
  content.push(actions);
  dom.runDetails.replaceChildren(...content);
}

function isDualRun(run) {
  return run.operation === "route-repair" || (run.operation === "retouch" && run.settings?.mode === "dual");
}

function setFieldValue(name, value) {
  const input = dom.toolFields.querySelector(`[name="${name}"]`);
  if (!input || value === undefined || value === null) return;
  if (input.type === "checkbox") input.checked = Boolean(value);
  else if (input.dataset.kind === "json" || input.dataset.kind === "points") input.value = JSON.stringify(value);
  else input.value = value;
}

async function submitCurrentTool() {
  const settings = settingsFromForm();
  if (state.tool.key === "retouch" && settings.inkPoints && settings.whitePoints && settings.arena) {
    settings.mode = "dual";
  }
  const order = state.project;
  state.busy = true;
  updateRunButton();
  try {
    const reply = await api(projectPath("/run/" + state.tool.key), {
      method: "POST", json: {version: order.version, inputs: state.inputIds, settings},
    });
    if (state.project?.id === order.id) {
      await loadProject(order.id, {keep: true});
      showRun(reply.run);
      if (window.innerWidth < 825) dom.viewTitle.scrollIntoView({block: "center"});
    }
    return reply.run;
  } finally {
    state.busy = false;
    updateRunButton();
  }
}

async function carryToPreflight(run) {
  const output = run.outputs.find((item) => item.key === "corrected")
    || run.outputs.find((item) => item.role === "plate" && item.mime.startsWith("image/"));
  if (!output) {
    announce("这次留样没有可带入的修版墨版。", true);
    return;
  }
  const adopted = await api(output.href + "/adopt", {method: "POST", json: {title: "双线修版·细线复核"}});
  const owner = state.project.id;
  await loadProject(owner, {keep: true});
  setCategory("output", "film-preflight");
  state.inputIds = [adopted.asset.id];
  renderInputSelection();
  const sourceSettings = run.settings || {};
  const inkPoints = sourceSettings.inkPoints ?? sourceSettings.inkPair ?? sourceSettings.bridgePoints;
  const whitePoints = sourceSettings.whitePoints ?? sourceSettings.whitePair ?? sourceSettings.channelPoints;
  setFieldValue("inkPoints", inkPoints);
  setFieldValue("whitePoints", whitePoints);
  setFieldValue("inkMinWidth", sourceSettings.inkWidth ?? sourceSettings.inkMinWidth ?? 2);
  setFieldValue("whiteMinWidth", sourceSettings.whiteWidth ?? sourceSettings.whiteMinWidth ?? 2);
  announce("已带入修版与两对端点，按墨桥、白槽最小宽重新判断通路。");
  await submitCurrentTool();
}

function resultTable(records) {
  const scroll = node("div", null, "table-scroll");
  const table = node("table");
  const headers = Array.from(new Set(records.flatMap((item) => Object.keys(item))));
  const heading = node("tr");
  heading.append(...headers.map((name) => node("th", name)));
  const head = node("thead");
  head.append(heading);
  const body = node("tbody");
  for (const item of records.slice(0, 24)) {
    const row = node("tr");
    for (const key of headers) row.append(node("td", item[key] === undefined || item[key] === null ? "—" : String(item[key])));
    body.append(row);
  }
  table.append(head, body);
  scroll.append(table);
  if (records.length > 24) scroll.append(node("small", `提供前 24 行预览，共 ${records.length} 行。`));
  return scroll;
}

function categoryButtons() {
  dom.categories.replaceChildren(...Object.entries(state.categories).map(([id, title]) => {
    const control = button(title, "", () => setCategory(id));
    control.dataset.category = id;
    return control;
  }));
}

function setCategory(id, defaultTool) {
  state.toolCategory = id;
  const matching = [...state.tools.values()].filter((item) => item.category === id);
  if (!matching.length) return;
  setSelected(dom.categories.children, "category", id);
  dom.toolSelect.replaceChildren(...matching.map((item) => option(item.key, item.title)));
  const value = matching.some((item) => item.key === defaultTool) ? defaultTool : matching[0].key;
  selectTool(value);
}

function selectTool(value) {
  state.tool = state.tools.get(value);
  dom.toolSelect.value = value;
  dom.toolIntro.textContent = state.tool.description;
  state.inputIds = state.inputIds.slice(0, state.tool.maxInputs);
  if (!state.inputIds.length && state.tool.maxInputs && currentAsset()) state.inputIds.push(state.sourceId);
  if (state.recorder?.type === "points" || state.recorder?.type === "pair" || state.recorder?.type === "circle") stopCapture();
  dom.toolFields.replaceChildren(...state.tool.fields.filter((spec) => !spec.hidden).map(toolField));
  const mode = dom.toolFields.querySelector("[name=mode]");
  if (mode) mode.addEventListener("change", syncDualVisibility);
  syncDualVisibility();
  renderInputSelection();
  renderLibrary();
}

function numberControl(value, spec = {}) {
  const field = node("input");
  field.type = "number";
  if (value !== null && value !== undefined) field.value = value;
  if (spec.min !== null && spec.min !== undefined) field.min = spec.min;
  if (spec.max !== null && spec.max !== undefined) field.max = spec.max;
  field.step = spec.step || "any";
  return field;
}

const PAIR_FIELD_ROLE = {inkPoints: "ink", whitePoints: "white"};
const DUAL_FIELD_ORDER = [
  "inkPoints", "whitePoints", "arena", "inkDetour", "whiteDetour",
  "inkWidth", "whiteWidth", "inkCut", "whiteCut", "snap",
];
const DUAL_FIELD_NAMES = new Set(DUAL_FIELD_ORDER);
const ROUTE_COLORS = {ink: "#1f5fd6", white: "#e08a1e", arena: "#9a5c12"};

function toolField(spec) {
  const container = node("label", null, "field");
  const title = node("span", spec.label);
  let input;
  if (spec.kind === "select") {
    input = node("select");
    input.append(...Object.entries(spec.options).map(([key, display]) => option(key, display)));
    input.value = spec.default;
    container.classList.add("wide");
  } else if (spec.kind === "json" || spec.kind === "points") {
    input = node("textarea");
    input.rows = 2;
    input.spellcheck = false;
    if (spec.default !== null && spec.default !== undefined) input.value = JSON.stringify(spec.default);
    container.classList.add("wide");
  } else if (spec.kind === "bool") {
    input = node("input");
    input.type = "checkbox";
    input.checked = Boolean(spec.default);
    container.classList.add("check", "wide");
  } else if (spec.kind === "int" || spec.kind === "num") {
    input = numberControl(spec.default, spec);
  } else {
    input = node("input");
    input.type = "text";
    input.value = spec.default ?? "";
    container.classList.add("wide");
  }
  input.dataset.kind = spec.kind;
  input.name = spec.name;
  if (spec.kind === "bool") container.append(input, title);
  else container.append(title, input);
  if (spec.kind === "points" && PAIR_FIELD_ROLE[spec.name]) {
    appendPairPicker(container, input, PAIR_FIELD_ROLE[spec.name]);
  } else if (spec.kind === "points" && spec.name === "arena") {
    appendCirclePicker(container, input);
  } else if (spec.kind === "points") {
    const pick = button("在原稿上取点", "small-button field-pick", () => startPoints(input));
    container.append(pick);
  }
  if (DUAL_FIELD_NAMES.has(spec.name)) container.classList.add("dual-field");
  if (spec.hint) container.append(node("small", spec.hint));
  return container;
}

function appendPairPicker(container, input, role) {
  const label = role === "ink" ? "点墨桥两端" : "点白槽两端";
  const pick = button(label, "small-button field-pick pair-pick", () => {
    activateDualMode();
    startPair(input, role, pick, label);
  });
  pick.dataset.pairRole = role;
  container.append(pick);
}

function appendCirclePicker(container, input) {
  const pick = button("圈能动的灰边", "small-button field-pick circle-pick", () => {
    activateDualMode();
    startCircle(input, pick, "圈能动的灰边");
  });
  container.append(pick);
}

function activateDualMode() {
  const mode = dom.toolFields.querySelector("[name=mode]");
  if (mode && mode.value !== "dual") {
    mode.value = "dual";
    mode.dispatchEvent(new Event("change", {bubbles: true}));
  }
}

function dualModeActive() {
  if (state.tool?.key === "route-repair") return true;
  if (state.tool?.key === "retouch") {
    // 双线控件常驻可见；选了 dual 或已填齐三要素都算双线态。
    if (dom.toolFields.querySelector("[name=mode]")?.value === "dual") return true;
    return Boolean(readFieldJSON("inkPoints") && readFieldJSON("whitePoints") && readFieldJSON("arena"));
  }
  return false;
}

function syncDualVisibility() {
  const relevant = state.tool?.key === "route-repair" || state.tool?.key === "retouch";
  dom.workForm.classList.toggle("dual-mode", Boolean(relevant));
  if (!relevant) {
    dom.toolFields.querySelector(".dual-rules")?.remove();
    dom.toolFields.querySelector(".dual-heading")?.remove();
    return;
  }
  let heading = dom.toolFields.querySelector(".dual-heading");
  if (!heading) heading = node("div", "清边双线：点两对要连的地方（墨桥一对、白槽一对），再圈能动的灰边", "dual-heading");
  let notice = dom.toolFields.querySelector(".dual-rules");
  if (!notice) {
    notice = node("p", "分别填墨桥、白槽最多能绕多长（相对原线多绕的 px）。只认上下左右四向，斜角碰着不算通；圈外、已定的实墨白底与版外透明处别动，只会把圈内灰格判给墨桥或白槽。", "dual-rules");
  }
  if (state.tool.key === "retouch") {
    // 把双线控件上移到清边方法之下，避免长表单里取不到画布。
    const modeRow = dom.toolFields.querySelector("[name=mode]")?.closest(".field");
    if (modeRow) {
      let anchor = modeRow;
      const place = (element) => { anchor.after(element); anchor = element; };
      place(heading);
      place(notice);
      for (const name of DUAL_FIELD_ORDER) {
        const row = dom.toolFields.querySelector(`[name="${name}"]`)?.closest(".field");
        if (row) place(row);
      }
      return;
    }
  }
  const anchor = dom.toolFields.querySelector('[name="inkPoints"]')?.closest(".field");
  if (anchor) {
    anchor.before(heading);
    anchor.before(notice);
  }
}

function settingsFromForm() {
  const output = {};
  for (const input of dom.toolFields.querySelectorAll("[data-kind]")) {
    const kind = input.dataset.kind;
    if (kind === "bool") output[input.name] = input.checked;
    else if (input.value.trim() !== "") {
      if (kind === "num" || kind === "int") output[input.name] = input.valueAsNumber;
      else if (kind === "json" || kind === "points") {
        try {
          output[input.name] = JSON.parse(input.value);
        } catch (err) {
          throw new Error(input.parentElement.firstElementChild.textContent + "需要正确的坐标数组。");
        }
      } else output[input.name] = input.value;
    }
  }
  return output;
}

function updateRunButton() {
  const valid = state.tool && state.inputIds.length >= state.tool.minInputs && state.inputIds.length <= state.tool.maxInputs;
  dom.runTool.disabled = state.busy || !valid || !state.project;
  dom.runTool.textContent = state.busy ? "正在生成…" : "生成校样";
}

async function generate(event) {
  event.preventDefault();
  if (!state.project || state.busy || dom.runTool.disabled) return;
  await tryAction(async () => {
    await submitCurrentTool();
    announce("校样已生成，已保存到留样。");
  });
}

function canvasPoint(event) {
  const rect = dom.guideOverlay.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const normalize = (v) => Math.max(0, Math.min(1, Math.round(v * 10000) / 10000));
  return [normalize((event.clientX - rect.left) / rect.width), normalize((event.clientY - rect.top) / rect.height)];
}

function drawZone(context, zone, dimensions) {
  const [width, height] = dimensions;
  const points = zone.points.map(([x, y]) => [x * width, y * height]);
  if (points.length < 2) return;
  context.strokeStyle = roleColors[zone.role] || "#c45b32";
  context.fillStyle = context.strokeStyle + "24";
  context.lineWidth = 1.8;
  const first = points[0];
  const second = points[1];
  if (zone.kind === "rect") {
    const w = second[0] - first[0];
    const h = second[1] - first[1];
    context.strokeRect(...first, w, h);
    context.fillRect(...first, w, h);
  } else {
    context.beginPath();
    if (zone.kind === "ellipse") {
      const center = [(first[0] + second[0]) / 2, (first[1] + second[1]) / 2];
      context.ellipse(...center, Math.abs(first[0] - second[0]) / 2, Math.abs(first[1] - second[1]) / 2, 0, 0, Math.PI * 2);
    } else if (zone.kind === "circle") {
      context.arc(...first, Math.hypot(first[0] - second[0], first[1] - second[1]), 0, Math.PI * 2);
    } else {
      context.moveTo(...first);
      for (const point of points.slice(1)) context.lineTo(...point);
      context.closePath();
    }
    context.stroke();
    context.fill();
  }
  if (zone.name) {
    const x = Math.max(4, Math.min(first[0], width - 60));
    const y = Math.max(15, first[1] - 3);
    context.font = "11px sans-serif";
    const textWidth = context.measureText(zone.name).width;
    context.fillStyle = "#fdf6e9de";
    context.fillRect(x, y - 12, textWidth + 7, 15);
    context.fillStyle = context.strokeStyle;
    context.fillText(zone.name, x + 3, y);
  }
}

function drawGuides() {
  const canvas = dom.guideOverlay;
  if (canvas.hidden || dom.mainImage.hidden) return;
  const bounds = dom.mainImage.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;
  const width = Math.round(bounds.width);
  const height = Math.round(bounds.height);
  const scale = Math.max(1, Math.min(window.devicePixelRatio, 2));
  canvas.width = width * scale;
  canvas.height = height * scale;
  const context = canvas.getContext("2d");
  context.setTransform(scale, 0, 0, scale, 0, 0);
  const recorder = state.recorder;
  if (state.shelf === "zones" || recorder?.type === "zone") {
    for (const zone of state.project.zones) drawZone(context, zone, [width, height]);
  }
  if (recorder?.start && recorder?.end) {
    drawZone(context, {kind: "rect", role: "sample", points: [recorder.start, recorder.end]}, [width, height]);
  }
  if (recorder?.start && recorder?.end) {
    if (recorder.type === "circle") {
      drawEllipseBox(context, [recorder.start, recorder.end], [width, height], ROUTE_COLORS.arena);
    } else {
      drawZone(context, {kind: "rect", role: "sample", points: [recorder.start, recorder.end]}, [width, height]);
    }
  }
  if (recorder?.type === "pair" && recorder.points.length) {
    drawPairMarkers(context, recorder.points, [width, height], ROUTE_COLORS[recorder.role],
      recorder.role === "ink" ? "I" : "W");
  }
  if (recorder?.type === "points" && recorder.points.length) {
    const points = recorder.points.map(([x, y]) => [x * width, y * height]);
    context.beginPath();
    context.strokeStyle = "#2c638a";
    context.lineWidth = 2;
    context.moveTo(...points[0]);
    for (const location of points.slice(1)) context.lineTo(...location);
    context.stroke();
    for (const location of points) {
      context.beginPath();
      context.fillStyle = "#2c638a";
      context.arc(...location, 4, 0, Math.PI * 2);
      context.fill();
      context.strokeStyle = "#fbf6ea";
      context.stroke();
    }
  }
  drawConfiguredOverlays(context, width, height);
}

function drawEllipseBox(context, points, dimensions, color) {
  const [width, height] = dimensions;
  const a = [points[0][0] * width, points[0][1] * height];
  const b = [points[1][0] * width, points[1][1] * height];
  context.strokeStyle = color;
  context.fillStyle = color + "22";
  context.lineWidth = 2;
  context.beginPath();
  context.ellipse((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.abs(a[0] - b[0]) / 2, Math.abs(a[1] - b[1]) / 2, 0, 0, Math.PI * 2);
  context.fill();
  context.stroke();
}

function drawPairMarkers(context, normPoints, dimensions, color, tag) {
  const [width, height] = dimensions;
  const points = normPoints.map(([x, y]) => [x * width, y * height]);
  if (points.length === 2) {
    context.beginPath();
    context.setLineDash([6, 5]);
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.moveTo(...points[0]);
    context.lineTo(...points[1]);
    context.stroke();
    context.setLineDash([]);
  }
  points.forEach(([x, y], index) => {
    context.beginPath();
    context.fillStyle = "#fdf6e9";
    context.arc(x, y, 11, 0, Math.PI * 2);
    context.fill();
    context.lineWidth = 2.5;
    context.strokeStyle = color;
    context.stroke();
    context.fillStyle = color;
    context.font = "bold 11px sans-serif";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(tag + (index + 1), x, y + 0.5);
    context.textAlign = "start";
    context.textBaseline = "alphabetic";
  });
}

function readFieldJSON(name) {
  const input = dom.toolFields.querySelector(`[name="${name}"]`);
  if (!input || !input.value.trim()) return null;
  try {
    return JSON.parse(input.value);
  } catch {
    return null;
  }
}

function drawConfiguredOverlays(context, width, height) {
  if (!state.tool || !["retouch", "route-repair", "film-preflight"].includes(state.tool.key)) return;
  if (state.tool.key === "retouch" && !dualModeActive()) return;
  const arena = readFieldJSON("arena");
  if (Array.isArray(arena) && arena.length === 2 && Array.isArray(arena[0])) {
    drawEllipseBox(context, arena, [width, height], ROUTE_COLORS.arena);
  }
  const ink = readFieldJSON("inkPoints");
  if (Array.isArray(ink) && ink.length === 2) drawPairMarkers(context, ink, [width, height], ROUTE_COLORS.ink, "I");
  const white = readFieldJSON("whitePoints");
  if (Array.isArray(white) && white.length === 2) drawPairMarkers(context, white, [width, height], ROUTE_COLORS.white, "W");
}

function stopCapture() {
  const recorder = state.recorder;
  if (!recorder) return;
  state.recorder = null;
  if (recorder.pickButton?.isConnected && recorder.idleLabel) {
    recorder.pickButton.textContent = recorder.idleLabel;
  } else if (recorder.type === "points" && recorder.control?.isConnected) {
    const pick = recorder.control.parentElement.querySelector("button");
    if (pick) pick.textContent = "在原稿上取点";
  }
  renderCanvas();
  renderLibrary();
}

function beginCanvasCapture(recorder, emptyMessage) {
  if (state.inputIds[0]) state.sourceId = state.inputIds[0];
  if (!currentAsset()) {
    announce("先选原稿，再在图上标定。", true);
    return false;
  }
  if (state.recorder) stopCapture();
  state.view = "source";
  state.recorder = recorder;
  renderCanvas();
  dom.viewport.scrollIntoView({block: "nearest", behavior: "instant"});
  announce(emptyMessage);
  return true;
}

function startPair(input, role, pickButton, idleLabel) {
  if (state.recorder?.control === input) {
    stopCapture();
    return;
  }
  const title = role === "ink" ? "墨桥" : "白槽";
  if (!beginCanvasCapture(
    {type: "pair", role, control: input, points: [], pickButton, idleLabel},
    `在原稿上依次点出${title}要连的两个位置。`,
  )) return;
  input.value = "";
  pickButton.textContent = `请点${title}第 1 点`;
}

function startCircle(input, pickButton, idleLabel) {
  if (state.recorder?.control === input) {
    stopCapture();
    return;
  }
  if (!beginCanvasCapture(
    {type: "circle", control: input, start: null, end: null, pickButton, idleLabel},
    "在原稿上拖出椭圆圈，只把能动的灰边框进去。",
  )) return;
  input.value = "";
  pickButton.textContent = "在图上拖圈…";
}

function startPoints(input) {
  if (state.recorder?.control === input) {
    stopCapture();
    return;
  }
  if (state.inputIds[0]) state.sourceId = state.inputIds[0];
  if (!currentAsset()) {
    announce("先选原稿，再在图上取点。", true);
    return;
  }
  if (state.recorder) stopCapture();
  state.view = "source";
  state.recorder = {type: "points", control: input, points: []};
  input.parentElement.querySelector("button").textContent = "完成取点";
  renderCanvas();
  announce("在原稿上按顺序点选。");
}

dom.guideOverlay.addEventListener("pointerdown", (event) => {
  const recorder = state.recorder;
  const point = canvasPoint(event);
  if (!recorder || !point) return;
  event.preventDefault();
  if (recorder.type === "zone" || recorder.type === "circle") {
    recorder.start = point;
    recorder.end = point;
    dom.guideOverlay.setPointerCapture(event.pointerId);
  } else if (recorder.type === "pair") {
    if (recorder.points.length >= 2) return;
    recorder.points.push(point);
    recorder.control.value = JSON.stringify(recorder.points);
    const title = recorder.role === "ink" ? "墨桥" : "白槽";
    if (recorder.points.length === 1) {
      if (recorder.pickButton) recorder.pickButton.textContent = `请点${title}第 2 点`;
      announce(`已取${title}第 1 点，再点另一端。`);
    } else {
      announce(`${title}两端已取好。`);
      stopCapture();
      return;
    }
  } else {
    const limit = ["corners"].includes(recorder.control.name) ? 4 : 32;
    if (recorder.points.length === limit) {
      announce("已取足这组点。点击完成即可。");
      return;
    }
    recorder.points.push(point);
    recorder.control.value = JSON.stringify(recorder.points);
  }
  drawGuides();
});
dom.guideOverlay.addEventListener("pointermove", (event) => {
  const recorder = state.recorder;
  if ((recorder?.type !== "zone" && recorder?.type !== "circle") || !recorder.start) return;
  recorder.end = canvasPoint(event);
  drawGuides();
});
dom.guideOverlay.addEventListener("pointerup", (event) => {
  const recorder = state.recorder;
  if (recorder?.type !== "zone" && recorder?.type !== "circle" || !recorder.start) return;
  const end = canvasPoint(event);
  const start = recorder.start;
  if (dom.guideOverlay.hasPointerCapture(event.pointerId)) dom.guideOverlay.releasePointerCapture(event.pointerId);
  if (recorder.type === "circle") {
    const control = recorder.control;
    stopCapture();
    if (!end || Math.abs(start[0] - end[0]) < 0.006 || Math.abs(start[1] - end[1]) < 0.006) {
      announce("画出更清楚的一圈，把能动的灰边框进去。", true);
      return;
    }
    control.value = JSON.stringify([start, end]);
    announce("灰边范围已圈好。");
    drawGuides();
    return;
  }
  stopCapture();
  if (!end || Math.abs(start[0] - end[0]) < 0.005 || Math.abs(start[1] - end[1]) < 0.005) {
    announce("画出更清楚的一块区域。", true);
    return;
  }
  showZoneDialog([start, end]);
});
dom.guideOverlay.addEventListener("pointercancel", stopCapture);
dom.mainImage.addEventListener("load", drawGuides);
window.addEventListener("resize", drawGuides);

function setupDialog(title, controls, primary, action) {
  dom.dialogTitle.textContent = title;
  dom.dialogBody.replaceChildren(...controls);
  dom.dialogSubmit.textContent = primary;
  dom.dialogSubmit.disabled = false;
  dom.dialogError.hidden = true;
  state.dialogAction = action;
  if (!dom.dialog.open) dom.dialog.showModal();
}

function labelControl(title, element) {
  const label = node("label", null, "field");
  label.append(node("span", title), element);
  return label;
}

function textControl(value, maximum, required = false) {
  const input = node("input");
  input.type = "text";
  input.maxLength = maximum;
  input.value = value;
  input.required = required;
  return input;
}

function closeDialog() {
  if (!dom.dialogSubmit.disabled) dom.dialog.close();
}

function showNewProject() {
  const name = textControl("", 60, true);
  const note = textControl("", 600);
  setupDialog("新建工作单", [labelControl("工作单名", name), labelControl("备注", note)], "创建", async () => {
    const reply = await api("/api/projects", {method: "POST", json: {title: name.value, note: note.value}});
    await showProjects();
    state.shelf = "assets";
    await loadProject(reply.project.id);
    announce("工作单已创建。");
  });
}

function inputColor(value) {
  const control = node("input");
  control.type = "color";
  control.value = value;
  return control;
}

function settingsEditor() {
  const project = state.project;
  if (!project) return;
  const title = textControl(project.title, 60, true);
  const note = textControl(project.note, 600);
  const paper = node("fieldset");
  paper.append(node("legend", "纸张"));
  const dimensions = node("div", null, "dialog-grid");
  const colors = inputColor(project.paper.color);
  const width = numberControl(project.paper.widthMm, {min: 25, max: 900, step: 0.1});
  const height = numberControl(project.paper.heightMm, {min: 25, max: 900, step: 0.1});
  const gain = numberControl(project.paper.dotGain, {min: -0.35, max: 0.5, step: 0.01});
  const inkLimit = numberControl(project.paper.inkLimit, {min: 0.1, max: 6, step: 0.05});
  dimensions.append(labelControl("纸面颜色", colors), labelControl("纸宽 mm", width), labelControl("纸高 mm", height), labelControl("网点扩张", gain), labelControl("墨层上限", inkLimit));
  paper.append(dimensions);
  const colorsBox = node("fieldset");
  colorsBox.append(node("legend", "专色（默认印色顺序）"));
  const inkFields = [];
  const inkList = node("div");
  const addInk = button("增加一种墨", "small-button", () => pushInk({name: "", hex: "#262d36", opacity: 0.88, cost: 1}));
  colorsBox.append(inkList, addInk);

  function pushInk(ink) {
    if (inkFields.length >= 6) return;
    const item = {
      name: textControl(ink.name, 28, true),
      hex: inputColor(ink.hex),
      opacity: numberControl(ink.opacity, {min: 0.06, max: 1, step: 0.01}),
      cost: numberControl(ink.cost, {min: 0.1, max: 10, step: 0.01}),
    };
    const row = node("div", null, "ink-editor");
    const remove = button("删除", "small-button", () => {
      if (inkFields.length <= 1) {
        announce("至少保留一种墨。", true);
        return;
      }
      inkFields.splice(inkFields.indexOf(item), 1);
      row.remove();
      addInk.disabled = false;
    });
    row.append(labelControl("墨名", item.name), labelControl("墨色", item.hex), labelControl("遮盖值", item.opacity), labelControl("耗墨系数", item.cost), remove);
    inkFields.push(item);
    inkList.append(row);
    addInk.disabled = inkFields.length >= 6;
  }
  project.inks.forEach(pushInk);
  setupDialog("纸张与专色", [labelControl("工作单名", title), labelControl("工单备注", note), paper, colorsBox], "保存工单", async () => {
    const inks = inkFields.map((item) => ({name: item.name.value, hex: item.hex.value, opacity: item.opacity.valueAsNumber, cost: item.cost.valueAsNumber}));
    await updateConfiguration({
      title: title.value, note: note.value, inks,
      paper: {color: colors.value, widthMm: width.valueAsNumber, heightMm: height.valueAsNumber, dotGain: gain.valueAsNumber, inkLimit: inkLimit.valueAsNumber},
    });
    announce("工单设置已保存。");
  });
}

async function updateConfiguration(patch) {
  const project = state.project;
  const response = await api(projectPath("", project.id), {method: "PATCH", json: {...patch, version: project.version}});
  if (state.project?.id === project.id) {
    state.project = {...state.project, ...response.project};
    await showProjects();
    renderWorkspace();
  }
}

function showZoneDialog(points) {
  const name = textControl("工作区 " + (state.project.zones.length + 1), 30, true);
  const use = node("select");
  use.append(...Object.entries(roleNames).map(([role, title]) => option(role, title)));
  const geometry = node("select");
  geometry.append(option("rect", "矩形"), option("ellipse", "椭圆"));
  const weight = numberControl(1, {min: 0.05, max: 12, step: 0.05});
  setupDialog("保存工作区", [labelControl("名称", name), labelControl("用途", use), labelControl("形状", geometry), labelControl("区域权重", weight)], "保存区域", async () => {
    const newZone = {name: name.value, kind: geometry.value, role: use.value, points, weight: weight.valueAsNumber};
    await updateConfiguration({zones: [...state.project.zones, newZone]});
    announce("已保存工作区。");
  });
}

async function updateRun(patch) {
  const id = state.run.id;
  const reply = await api("/api/runs/" + id, {method: "PATCH", json: patch});
  if (state.run?.id === id) {
    state.run = reply.run;
    await loadProject(state.project.id, {keep: true});
  }
}

function showNote(run) {
  const text = textControl(run.note, 400);
  setupDialog("留样备注", [labelControl("当前试样备注", text)], "保存备注", async () => {
    await updateRun({note: text.value});
    announce("留样备注已保存。");
  });
}

function showRepeat(run) {
  const mode = node("select");
  mode.append(option("snapshot", "当时的专色、纸张和选区"), option("current", "当前工单设置"));
  setupDialog("复作留样", [labelControl("采用哪一版工单", mode)], "重新加工", async () => {
    const response = await api("/api/runs/" + run.id + "/repeat", {method: "POST", json: {basis: mode.value}});
    await loadProject(run.projectId, {keep: true});
    showRun(response.run);
    const matching = response.comparison.filter((item) => item.match).length;
    announce(`已复作，${matching} / ${response.comparison.length} 份文件与原留样一致。`);
  });
}

function showAdopt(output) {
  const title = textControl(output.label, 100, true);
  setupDialog("收为原稿", [labelControl("方便后续加工的图名", title)], "加入工作单", async () => {
    const owner = state.project.id;
    const {asset} = await api(output.href + "/adopt", {method: "POST", json: {title: title.value}});
    await loadProject(owner, {keep: true});
    state.shelf = "assets";
    activateAsset(asset.id, true);
    announce("已加入图稿，可以用于下一项加工。");
  });
}

async function uploadAssets(files) {
  if (!files.length || !state.project) return;
  const owner = state.project.id;
  const added = [];
  const errors = [];
  for (const item of files) {
    const form = new FormData();
    form.append("image", item);
    try {
      const result = await api(projectPath("/assets", owner), {method: "POST", form});
      added.push(result.asset);
    } catch (err) {
      errors.push(item.name + "：" + err.message);
    }
  }
  if (state.project?.id === owner) {
    await loadProject(owner, {keep: true});
    if (added.length) {
      state.shelf = "assets";
      activateAsset(added[0].id, true);
    }
  }
  if (errors.length) announce(errors[0], true);
  else announce("已导入 " + added.length + " 张原稿。");
}

async function loadOrderPackage(file) {
  if (!file) return;
  const background = new FormData();
  background.append("package", file);
  const restored = await api("/api/projects/from-package", {method: "POST", form: background});
  await showProjects();
  state.shelf = "assets";
  await loadProject(restored.project.id);
  announce(`已导入交接工单，含 ${restored.materials} 张原稿和 ${restored.previews} 张校样。`);
}

function downloadBlob(body, name) {
  const address = URL.createObjectURL(body);
  const item = document.createElement("a");
  item.href = address;
  item.download = name;
  item.click();
  setTimeout(() => URL.revokeObjectURL(address), 10000);
}

function exportDialog() {
  if (!state.project) return;
  const user = document.createDocumentFragment();
  const include = node("input");
  include.type = "checkbox";
  include.checked = true;
  const includeLabel = labelControl("打包保存的原文件", include);
  includeLabel.classList.add("check");
  user.append(includeLabel);
  const choices = [];
  for (const [index, run] of state.project.runs.slice(0, 15).entries()) {
    const check = node("input");
    check.type = "checkbox";
    check.checked = index < 7;
    choices.push([run.id, check]);
    const title = state.tools.get(run.operation)?.title || run.operation;
    const row = labelControl(title + " · " + nowText.format(new Date(run.createdAt)), check);
    row.classList.add("check");
    user.append(row);
  }
  if (!choices.length) user.append(node("p", "当前没有留样，包内会保存工作单与图稿。", "empty-note"));
  setupDialog("交接打包", [user], "下载交接包", async () => {
    const order = state.project;
    const blob = await api(projectPath("/handover", order.id), {
      method: "POST", blob: true,
      json: {includeOriginals: include.checked, runIds: choices.filter(([, check]) => check.checked).map(([id]) => id)},
    });
    downloadBlob(blob, order.title + ".zip");
    announce("交接档已下载。");
  });
}

dom.dialogForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.dialogAction || dom.dialogSubmit.disabled) return;
  dom.dialogError.hidden = true;
  dom.dialogSubmit.disabled = true;
  try {
    await state.dialogAction();
    dom.dialog.close();
  } catch (err) {
    dom.dialogError.textContent = err.message;
    dom.dialogError.hidden = false;
  } finally {
    dom.dialogSubmit.disabled = false;
  }
});
dom.dialog.addEventListener("cancel", (event) => {
  if (dom.dialogSubmit.disabled) event.preventDefault();
});
dom.closeDialog.addEventListener("click", closeDialog);
dom.cancelDialog.addEventListener("click", closeDialog);
dom.newProject.addEventListener("click", showNewProject);
dom.editProject.addEventListener("click", settingsEditor);
dom.exportPackage.addEventListener("click", exportDialog);
dom.importPackage.addEventListener("click", () => dom.uploadZip.click());
dom.uploadZip.addEventListener("change", () => tryAction(async () => {
  const file = dom.uploadZip.files[0];
  dom.uploadZip.value = "";
  await loadOrderPackage(file);
}));
dom.upload.addEventListener("click", () => dom.uploadFiles.click());
dom.uploadFiles.addEventListener("change", () => tryAction(async () => {
  const files = [...dom.uploadFiles.files];
  dom.uploadFiles.value = "";
  await uploadAssets(files);
}));
dom.projectSelect.addEventListener("change", () => tryAction(async () => {
  await loadProject(dom.projectSelect.value);
  if (state.tool) selectTool(state.tool.key);
}));
dom.toolSelect.addEventListener("change", () => selectTool(dom.toolSelect.value));
dom.workForm.addEventListener("submit", generate);
for (const tab of document.querySelectorAll("[data-library]")) {
  tab.addEventListener("click", () => {
    state.shelf = tab.dataset.library;
    if (state.shelf !== "zones" && state.recorder?.type === "zone") stopCapture();
    renderLibrary();
    renderCanvas();
  });
}
for (const tab of dom.viewTabs.querySelectorAll("button")) {
  tab.addEventListener("click", () => {
    state.view = tab.dataset.view;
    if (state.view !== "source" && state.recorder) stopCapture();
    renderCanvas();
  });
}
dom.zoom.addEventListener("click", () => {
  state.fitting = !state.fitting;
  renderCanvas();
});

async function main() {
  updateRunButton();
  const [tools, projects] = await Promise.all([api("/api/tools"), api("/api/projects")]);
  state.tools = new Map(tools.tools.map((entry) => [entry.key, entry]));
  state.categories = tools.categories;
  state.projects = projects.projects;
  categoryButtons();
  const id = localStorage.getItem("inkproof-project");
  const chosen = state.projects.find((item) => item.id === id) || state.projects.find((item) => item.demo) || state.projects[0];
  if (chosen) await loadProject(chosen.id);
  setCategory("plates", "separation");
}

tryAction(main);
