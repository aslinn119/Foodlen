/* FoodLens Warm Organic Minimalism Frontend (Zero Build Dependencies) */
(function () {
  const $ = (id) => document.getElementById(id);

  const state = {
    catalog: {},
    cases: { judge_cases: [], attention_cases: [], rerank_cases: [] },
    experiments: null,
    mode: 'offline', // 'offline' | 'live'
    activeView: 'analyze',
    activeFilter: 'all',
    currentCase: null,
    currentCapIdx: 0,
    currentAttnIdx: 0,
    currentRerankIdx: 0,
    trustMode: 'attn', // 'attn' | 'rerank'
    showHeatmapOnMain: false,
    liveFile: null,
    livePreviewURL: null,
    liveData: { caption: null, nutrition: null, interval: null },
    offlineLiveInterval: null,
    intervalReqToken: 0,
    busy: false,
    lastExportObj: null,
  };

  /* ---------- Helpers ---------- */
  function setBanner(msg, isErr = false, spinning = false) {
    const b = $('status-banner');
    if (!msg) { b.hidden = true; return; }
    b.hidden = false;
    b.className = isErr ? 'status-banner error' : 'status-banner';
    $('status-spin').hidden = !spinning;
    $('status-text').textContent = msg;
  }

  function fmt(v, digits = 1) {
    return v === null || v === undefined || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(digits);
  }

  /* ---------- Navigation & Settings ---------- */
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.onclick = () => switchView(btn.dataset.view);
  });

  function switchView(view) {
    state.activeView = view;
    document.querySelectorAll('.nav-tab').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
    $('view-analyze').hidden = view !== 'analyze';
    $('view-cases').hidden = view !== 'cases';
  }

  $('btn-settings').onclick = () => {
    const d = $('settings-drawer');
    const open = d.hidden;
    d.hidden = !open;
    $('btn-settings').setAttribute('aria-expanded', String(open));
  };

  function populateSelects() {
    const fill = (selId, items, prefer) => {
      const sel = $(selId);
      sel.replaceChildren();
      for (const m of items || []) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label + (m.ready ? '' : '（未配置）');
        opt.disabled = !m.ready;
        sel.appendChild(opt);
      }
      const ready = (items || []).filter((x) => x.ready);
      const chosen = ready.find((x) => x.id === prefer) || ready[0];
      if (chosen) sel.value = chosen.id;
    };
    fill('sel-caption', state.catalog.caption, 'v4');
    fill('sel-nutrition', state.catalog.nutrition, 'b');
    fill('sel-interval', state.catalog.interval, 'clip');
  }

  function firstReady(task, prefer) {
    const list = state.catalog[task] || [];
    const selVal = $(`sel-${task}`).value;
    const hit = list.find((x) => x.id === selVal && x.ready) || list.find((x) => x.id === prefer && x.ready) || list.find((x) => x.ready);
    return hit ? hit.id : null;
  }

  /* ---------- Offline Case Rendering ---------- */
  function capJudgeSum(cap) {
    const s = cap.scores || {};
    return (s.visual_consistency || 0) + (s.food_identification || 0) + (s.detail_accuracy || 0) + (s.language_quality || 0);
  }

  function bestCleanCapIndex(caps) {
    let bestIdx = 0;
    let bestScore = -1;
    caps.forEach((cap, idx) => {
      const hasUnk = (cap.text || '').includes('<UNK>');
      const score = (hasUnk ? 0 : 100) + capJudgeSum(cap);
      if (score > bestScore) { bestScore = score; bestIdx = idx; }
    });
    return bestIdx;
  }

  function pickBestDefaultCase() {
    const list = state.cases.judge_cases || [];
    if (!list.length) return null;
    // Prefer a case with NO <UNK> in its best caption, highest Judge sum, and Task2 nutrition items
    const scored = list.map((c) => {
      const caps = c.captions || [];
      const bIdx = bestCleanCapIndex(caps);
      const bestCap = caps[bIdx] || {};
      const hasUnk = (bestCap.text || '').includes('<UNK>');
      const jSum = capJudgeSum(bestCap);
      const hasNut = c.nutrition && (c.nutrition.items || []).length >= 3 ? 5 : 0;
      const s = (hasUnk ? -1000 : 1000) + jSum * 10 + hasNut;
      return { c, s };
    });
    scored.sort((a, b) => b.s - a.s);
    return scored[0].c;
  }

  function loadOfflineJudgeCase(c) {
    state.mode = 'offline';
    state.currentCase = c;
    state.showHeatmapOnMain = false;
    state.offlineLiveInterval = null;
    state.intervalReqToken += 1;
    $('btn-rerun').hidden = true;
    $('cap-footnote').hidden = false;
    $('stage-overlay-pill').hidden = true;
    $('img-stage').classList.remove('contain');
    $('main-img').src = `/api/offline/asset?id=${encodeURIComponent(c.asset_id)}`;
    $('main-img').alt = c.category;
    $('source-line').textContent = `样例 #${c.sample_id} · 离线案例 (${c.file_name})`;
    $('dish-title').textContent = c.category_zh ? `${c.category_zh} · ${c.category}` : c.category;

    const caps = c.captions || [];
    state.currentCapIdx = bestCleanCapIndex(caps);

    renderOfflineCapSwitcher();
    renderOfflineCaption();
    renderOfflineNutrition();
    renderTrustPanel();
    switchView('analyze');
  }

  function loadOfflineAttentionCase(idx) {
    const a = state.cases.attention_cases[idx];
    if (!a) return;
    state.mode = 'offline';
    state.currentAttnIdx = idx;
    state.trustMode = 'attn';
    state.showHeatmapOnMain = true;
    state.offlineLiveInterval = null;
    state.intervalReqToken += 1;
    state.currentCase = null;
    $('img-stage').classList.add('contain');
    $('main-img').src = `/api/offline/asset?id=${encodeURIComponent(a.asset_id)}`;
    $('stage-overlay-pill').hidden = false;
    $('stage-overlay-pill').textContent = `V2 词级注意力热图 · ${a.sample_name}（点击右侧可切回原图案例）`;
    $('source-line').textContent = `注意力样例 ${a.sample_name} · ${a.coordinates}`;
    $('dish-title').textContent = a.category_zh ? `${a.category_zh} · ${a.category}` : a.category;
    $('cap-model-pill').textContent = '生成描述 · V2 注意力样例';
    $('cap-footnote').hidden = false;
    $('cap-switcher').replaceChildren();
    $('caption-text').textContent = a.caption;
    $('caption-zh').textContent = '';
    $('caption-zh').hidden = true;
    $('ing-chips').innerHTML = '<span class="fast-mode-note">独立注意力样例 · 无同图 Task2 营养数据</span>';
    $('btn-live-interval').hidden = true;
    $('conformal-badge').textContent = 'Split Conformal · 无同图数据';
    $('nut-sub').textContent = '独立 V2 注意力样例，未关联 Task2 营养与区间数据';
    $('kpi-cal').textContent = '—'; $('kpi-cal-range').textContent = '—';
    $('kpi-wt').textContent = '—'; $('kpi-wt-range').textContent = '—';
    $('kpi-pro').textContent = '—'; $('kpi-pro-range').textContent = '—';
    renderBar('fat', '脂肪', null, null, null, 100);
    renderBar('carb', '碳水', null, null, null, 120);
    state.lastExportObj = { source: 'offline_attention_example', ...a };
    renderTrustPanel();
    switchView('analyze');
  }

  function renderOfflineCapSwitcher() {
    const box = $('cap-switcher');
    box.replaceChildren();
    if (!state.currentCase) return;
    const caps = state.currentCase.captions || [];
    caps.forEach((cap, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'mini-tab' + (idx === state.currentCapIdx ? ' active' : '');
      b.textContent = cap.model.split(' ')[0];
      b.onclick = () => {
        state.currentCapIdx = idx;
        renderOfflineCapSwitcher();
        renderOfflineCaption();
        renderTrustPanel();
      };
      box.appendChild(b);
    });
    if (state.currentCase.scst) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'mini-tab' + (state.currentCapIdx === -1 ? ' active' : '');
      b.textContent = 'SCST';
      b.onclick = () => {
        state.currentCapIdx = -1;
        renderOfflineCapSwitcher();
        renderOfflineCaption();
        renderTrustPanel();
      };
      box.appendChild(b);
    }
  }

  function renderOfflineCaption() {
    const c = state.currentCase;
    if (!c) return;
    if (state.currentCapIdx === -1 && c.scst) {
      $('cap-model-pill').textContent = '生成描述 · SCST (RL)';
      $('caption-text').textContent = c.scst.scst;
    } else if (c.captions && c.captions.length) {
      const cap = c.captions[state.currentCapIdx] || c.captions[0];
      $('cap-model-pill').textContent = `生成描述 · ${cap.model.split(' ')[0]}`;
      $('caption-text').textContent = cap.text;
    } else {
      $('cap-model-pill').textContent = '生成描述 · 暂无';
      $('caption-text').textContent = '当前样例暂无离线描述记录';
    }
    $('caption-zh').textContent = '';
    $('caption-zh').hidden = true;

    const chips = $('ing-chips');
    chips.replaceChildren();
    const items = (c.nutrition && c.nutrition.items) || [];
    items.slice(0, 6).forEach((it) => {
      const s = document.createElement('span');
      s.className = 'soft-pill';
      s.textContent = `${it.name} ${fmt(it.weight_g, 0)} g`;
      chips.appendChild(s);
    });
    if (!items.length) {
      const s = document.createElement('span');
      s.className = 'card-sub';
      s.textContent = 'Task2 B 未输出食材明细';
      chips.appendChild(s);
    }
    state.lastExportObj = { source: 'offline_case', case: c, live_interval: state.offlineLiveInterval };
  }

  function renderOfflineNutrition() {
    const c = state.currentCase;
    const nut = (c && c.nutrition) || {};
    const iv = state.offlineLiveInterval;

    $('btn-live-interval').hidden = false;
    $('btn-live-interval').className = 'btn-outline btn-xs btn-interval-ready';
    $('btn-live-interval').disabled = state.busy || !firstReady('interval', 'clip');

    if (iv && iv.result && iv.result.fields) {
      const f = iv.result.fields;
      $('conformal-badge').textContent = `Split Conformal · ${iv.model_id}`;
      $('nut-sub').textContent = `实时补全区间（${iv.result.calibration_version || 'calibrated'} · 逐字段 90% 目标）`;
      $('kpi-cal').textContent = `${fmt(f.total_calories_kcal.point, 1)} kcal`;
      $('kpi-cal-range').textContent = `区间 [${fmt(f.total_calories_kcal.lower, 1)}, ${fmt(f.total_calories_kcal.upper, 1)}]`;
      $('kpi-wt').textContent = `${fmt(f.total_weight_g.point, 1)} g`;
      $('kpi-wt-range').textContent = `区间 [${fmt(f.total_weight_g.lower, 1)}, ${fmt(f.total_weight_g.upper, 1)}]`;
      $('kpi-pro').textContent = `${fmt(f.protein_g.point, 1)} g`;
      $('kpi-pro-range').textContent = `区间 [${fmt(f.protein_g.lower, 1)}, ${fmt(f.protein_g.upper, 1)}]`;
      renderBar('fat', '脂肪', f.fat_g.point, f.fat_g.lower, f.fat_g.upper, 100);
      renderBar('carb', '碳水', f.carbohydrate_g.point, f.carbohydrate_g.lower, f.carbohydrate_g.upper, 120);
      return;
    }

    $('conformal-badge').textContent = 'Split Conformal · 待计算';
    $('nut-sub').textContent = '当前展示 Task2 B 离线点估计；点击「实时计算 90% 区间」可对当前图片补全区间';
    $('kpi-cal').textContent = `${fmt(nut.total_calories_kcal, 1)} kcal`;
    $('kpi-cal-range').textContent = '未运行离线区间';
    $('kpi-wt').textContent = `${fmt(nut.total_weight_g, 1)} g`;
    $('kpi-wt-range').textContent = '未运行离线区间';
    $('kpi-pro').textContent = `${fmt(nut.protein_g, 1)} g`;
    $('kpi-pro-range').textContent = '未运行离线区间';
    renderBar('fat', '脂肪', nut.fat_g, null, null, 100);
    renderBar('carb', '碳水', nut.carbohydrate_g, null, null, 120);
  }

  function renderBar(key, label, point, lo, hi, scaleMax) {
    $(`bar-${key}-name`).textContent = `${label} ${fmt(point, 1)} g`;
    if (lo === null || hi === null) {
      $(`bar-${key}-range`).textContent = '未运行离线区间';
      $(`bar-${key}-fill`).style.left = '0%';
      $(`bar-${key}-fill`).style.width = '0%';
      const pct = Math.min(96, Math.max(4, (Number(point || 0) / scaleMax) * 100));
      $(`bar-${key}-dot`).style.left = `${pct}%`;
      return;
    }
    const maxV = Math.max(scaleMax, Number(hi) * 1.15, 1);
    const lPct = Math.min(95, Math.max(0, (Number(lo) / maxV) * 100));
    const rPct = Math.min(100, Math.max(lPct + 2, (Number(hi) / maxV) * 100));
    const pPct = Math.min(98, Math.max(2, (Number(point) / maxV) * 100));
    $(`bar-${key}-range`).textContent = `区间 [${fmt(lo, 1)}, ${fmt(hi, 1)}] g`;
    $(`bar-${key}-fill`).style.left = `${lPct}%`;
    $(`bar-${key}-fill`).style.width = `${rPct - lPct}%`;
    $(`bar-${key}-dot`).style.left = `${pPct}%`;
  }

  /* ---------- Trust & Attention Panel ---------- */
  $('btn-mode-attn').onclick = () => { state.trustMode = 'attn'; renderTrustPanel(); };
  $('btn-mode-rerank').onclick = () => { state.trustMode = 'rerank'; renderTrustPanel(); };

  function renderTrustPanel() {
    $('btn-mode-attn').classList.toggle('active', state.trustMode === 'attn');
    $('btn-mode-rerank').classList.toggle('active', state.trustMode === 'rerank');

    if (state.mode === 'live') {
      $('trust-title').textContent = '实时推理溯源与可信边界';
      $('trust-mode-badge').textContent = 'live_inference';
      $('offline-trust-body').hidden = true;
      $('live-trust-body').hidden = false;
      const cap = state.liveData.caption;
      const iv = state.liveData.interval;
      const nut = state.liveData.nutrition;
      const anyRes = cap || iv || nut;
      $('tr-cap').textContent = cap ? `${cap.model_id} · ${cap.elapsed_seconds}s` : '未运行';
      $('tr-iv').textContent = iv ? `${iv.model_id} · ${iv.elapsed_seconds}s` : '未运行';
      $('tr-dev').textContent = anyRes ? (anyRes.device || '—') : '—';
      $('tr-sha').textContent = anyRes && anyRes.image_sha256 ? anyRes.image_sha256.slice(0, 12) : '—';
      return;
    }

    $('trust-title').textContent = '可信评测与注意力解释';
    $('trust-mode-badge').textContent = '离线案例';
    $('offline-trust-body').hidden = false;
    $('live-trust-body').hidden = true;
    const c = state.currentCase;
    if (state.currentCapIdx === -1) {
      const sj = c && c.scst && c.scst.judge_scores;
      if (sj) {
        $('j-vis').textContent = sj.visual_consistency ?? '—';
        $('j-id').textContent = sj.food_identification ?? '—';
        $('j-det').textContent = sj.detail_accuracy ?? '—';
        $('j-lang').textContent = sj.language_quality ?? '—';
        $('trust-note').textContent = 'Gemini 4 Hydrogen (Medium) 视觉子 Agent 盲评（SCST 三臂独立口径，与原 DeepSeek V4.1 Flash 四模型分开对比）。';
      } else {
        $('j-vis').textContent = '—'; $('j-id').textContent = '—'; $('j-det').textContent = '—'; $('j-lang').textContent = '—';
        $('trust-note').textContent = 'SCST 尚待多模态 Judge 执行评分，不复用旧四模型分数。';
      }
    } else if (c && c.captions && c.captions[state.currentCapIdx]) {
      const sc = c.captions[state.currentCapIdx].scores || {};
      $('j-vis').textContent = sc.visual_consistency ?? '—';
      $('j-id').textContent = sc.food_identification ?? '—';
      $('j-det').textContent = sc.detail_accuracy ?? '—';
      $('j-lang').textContent = sc.language_quality ?? '—';
      $('trust-note').textContent = 'DeepSeek V4.1 Flash 盲评分数（仅针对当前选中离线候选）。';
    }

    const prev = $('trust-preview');
    prev.replaceChildren();
    if (state.trustMode === 'attn') {
      const a = state.cases.attention_cases[state.currentAttnIdx];
      if (!a) { prev.textContent = '暂无注意力样例'; return; }
      const row = document.createElement('div');
      row.className = 'attn-thumb-row';
      const img = document.createElement('img');
      img.className = 'attn-thumb';
      img.src = `/api/offline/asset?id=${encodeURIComponent(a.asset_id)}`;
      img.alt = a.sample_name;
      img.title = '点击弹窗放大查看高清词级注意力热图';
      img.onclick = () => {
        $('img-modal-title').textContent = `预置 V2 词级注意力样例（独立样本 · ${a.sample_name}）`;
        $('img-modal-cap').textContent = `${a.category} — ${a.caption}`;
        $('img-modal-pic').src = `/api/offline/asset?id=${encodeURIComponent(a.asset_id)}`;
        $('img-modal').hidden = false;
      };
      const info = document.createElement('div');
      info.innerHTML = `<strong>预置 V2 词级注意力样例（独立样本 · ${a.sample_name}）</strong><div class="card-sub" style="margin:4px 0">${a.caption}</div>`;
      const sw = document.createElement('div');
      sw.className = 'cap-switcher';
      state.cases.attention_cases.forEach((ax, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'mini-tab' + (i === state.currentAttnIdx ? ' active' : '');
        b.textContent = `#${i + 1}`;
        b.onclick = () => { state.currentAttnIdx = i; renderTrustPanel(); };
        sw.appendChild(b);
      });
      info.appendChild(sw);
      row.append(img, info);
      prev.appendChild(row);
    } else {
      const rr = state.cases.rerank_cases[state.currentRerankIdx];
      if (!rr) { prev.textContent = '暂无重排序案例'; return; }
      const box = document.createElement('div');
      box.className = 'rerank-box';
      const top = document.createElement('div');
      top.style.display = 'flex';
      top.style.justifyContent = 'space-between';
      top.innerHTML = `<strong>独立验证集重排序样例 · ${rr.category}</strong>`;
      const nav = document.createElement('div');
      nav.className = 'cap-switcher';
      [0, 1, 2].forEach((i) => {
        if (!state.cases.rerank_cases[i]) return;
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'mini-tab' + (i === state.currentRerankIdx ? ' active' : '');
        b.textContent = `例${i + 1}`;
        b.onclick = () => { state.currentRerankIdx = i; renderTrustPanel(); };
        nav.appendChild(b);
      });
      top.appendChild(nav);
      box.appendChild(top);

      const d1 = document.createElement('div');
      d1.className = 'rerank-item';
      d1.textContent = `Greedy / Beam：${rr.greedy}`;
      const d2 = document.createElement('div');
      d2.className = 'rerank-item hi';
      d2.textContent = `全图 CLIP 重排：${rr.beam_clip}`;
      box.append(d1, d2);

      if (rr.local_evidence && rr.local_evidence.pool && rr.local_evidence.pool.length) {
        const le = rr.local_evidence;
        const locIdx = le.chosen.expanded_local ?? le.chosen.beam_local ?? 0;
        const globIdx = le.chosen.expanded_clip ?? le.chosen.beam_clip ?? 0;
        const d3 = document.createElement('div');
        d3.className = 'rerank-item';
        d3.textContent = `局部证据重排 (#${locIdx}，local=${le.local_scores[locIdx]} / global=${le.global_scores[locIdx]} vs 原#${globIdx} local=${le.local_scores[globIdx]})：${le.pool[locIdx]}`;
        box.appendChild(d3);
      }
      prev.appendChild(box);
    }
  }

  /* ---------- Live Serial Inference ---------- */
  $('btn-upload').onclick = () => $('file-input').click();
  $('img-stage').onclick = () => { if (!state.busy) $('file-input').click(); };
  $('img-stage').ondragover = (e) => e.preventDefault();
  $('img-stage').ondrop = (e) => {
    e.preventDefault();
    if (!state.busy && e.dataTransfer.files[0]) startLiveUpload(e.dataTransfer.files[0]);
  };
  $('file-input').onchange = (e) => {
    if (e.target.files[0]) startLiveUpload(e.target.files[0]);
    e.target.value = '';
  };

  $('btn-sample').onclick = async () => {
    if (state.busy) return;
    try {
      const r = await fetch('/sample.png');
      if (!r.ok) throw new Error('课程示例图片不可用');
      const blob = await r.blob();
      await startLiveUpload(new File([blob], 'course_sample.png', { type: 'image/png' }));
    } catch (e) {
      setBanner(e.message, true);
    }
  };

  $('btn-rerun').onclick = () => { if (state.liveFile && !state.busy) runSerialPipeline(state.liveFile); };

  async function callPredict(task, model, device, fileObj) {
    const q = new URLSearchParams({ task, model, device, name: fileObj.name });
    const res = await fetch('/api/predict?' + q, { method: 'POST', body: fileObj });
    const raw = await res.text();
    let data = null;
    try {
      data = raw ? JSON.parse(raw) : null;
    } catch (e) {
      throw new Error(`${task} 服务返回非 JSON 响应 (HTTP ${res.status})`);
    }
    if (!res.ok) throw new Error((data && data.error) || `${task} 推理失败 (HTTP ${res.status})`);
    return data;
  }

  async function startLiveUpload(f) {
    if (state.busy || !f) return;
    if (f.size > 12 * 1024 * 1024) { setBanner('图片不能超过 12 MB', true); return; }
    state.mode = 'live';
    state.intervalReqToken += 1;
    state.liveFile = f;
    state.liveData = { caption: null, nutrition: null, interval: null };
    if (state.livePreviewURL) URL.revokeObjectURL(state.livePreviewURL);
    state.livePreviewURL = URL.createObjectURL(f);

    $('img-stage').classList.remove('contain');
    $('stage-overlay-pill').hidden = true;
    $('main-img').src = state.livePreviewURL;
    $('source-line').textContent = `实时上传 (${f.name}) · source=live_inference`;
    $('dish-title').textContent = '正在分析食物图像…';
    $('cap-model-pill').textContent = '等待模型推理';
    $('cap-footnote').hidden = false;
    $('caption-text').textContent = '正在准备实时推理…';
    $('caption-zh').hidden = true;
    $('caption-zh').textContent = '';
    $('cap-switcher').replaceChildren();
    $('ing-chips').innerHTML = '<span class="fast-mode-note">正在等待实时模型输出…</span>';
    $('btn-live-interval').hidden = true;
    $('btn-rerun').hidden = false;

    $('conformal-badge').textContent = 'Split Conformal · 实时推理';
    $('nut-sub').textContent = '等待营养与区间模型返回…';
    $('kpi-cal').textContent = '—'; $('kpi-cal-range').textContent = '—';
    $('kpi-wt').textContent = '—'; $('kpi-wt-range').textContent = '—';
    $('kpi-pro').textContent = '—'; $('kpi-pro-range').textContent = '—';
    renderBar('fat', '脂肪', null, null, null, 100);
    renderBar('carb', '碳水', null, null, null, 120);
    state.lastExportObj = { source: 'live_inference', filename: f.name, status: 'pending' };

    renderTrustPanel();
    switchView('analyze');
    await runSerialPipeline(f);
  }

  async function runSerialPipeline(f) {
    state.busy = true;
    $('btn-upload').disabled = true;
    $('btn-sample').disabled = true;
    $('btn-rerun').disabled = true;
    const dev = $('sel-device').value;
    const capModel = firstReady('caption', 'v4');
    const nutModel = firstReady('nutrition', 'b');
    const ivModel = firstReady('interval', 'clip');

    try {
      if (!capModel && !nutModel && !ivModel) {
        $('dish-title').textContent = '实时推理暂未就绪';
        $('cap-model-pill').textContent = '实时推理未加载';
        $('cap-footnote').hidden = true;
        $('caption-text').textContent = '当前演示环境未加载实时模型权重，可切换至「评测案例」查看完整离线评测结果。';
        $('ing-chips').innerHTML = '<span class="fast-mode-note">离线演示模式 · 完整实验见「评测案例」</span>';
        $('conformal-badge').textContent = 'Split Conformal · 待加载';
        $('nut-sub').textContent = '实时营养与区间模型暂未就绪，可在「评测案例」查看定量实验';
        state.lastExportObj = { source: 'live_inference', filename: f.name, error: '实时模型权重未就绪' };
        setBanner('当前演示环境尚未加载实时模型权重，可先浏览「评测案例」', true, false);
        renderTrustPanel();
        return;
      }

      $('dish-title').textContent = '实时食物图像分析';

      if (capModel) {
        setBanner(`1/3 正在串行推理英文描述 (${capModel})…`, false, true);
        const capRes = await callPredict('caption', capModel, dev, f);
        state.liveData.caption = capRes;
        $('cap-model-pill').textContent = `生成描述 · ${capModel.toUpperCase()}`;
        $('cap-footnote').hidden = false;
        $('caption-text').textContent = capRes.result.caption;
      } else {
        $('cap-model-pill').textContent = '描述模型未加载';
        $('cap-footnote').hidden = true;
        $('caption-text').textContent = '当前未加载英文描述模型权重，以下展示营养与区间分析结果。';
      }

      if (nutModel) {
        setBanner(`2/3 正在串行识别食材与营养 (${nutModel})…`, false, true);
        const nutRes = await callPredict('nutrition', nutModel, dev, f);
        state.liveData.nutrition = nutRes;
        const n = nutRes.result.nutrition || {};
        const chips = $('ing-chips');
        chips.replaceChildren();
        (n.items || []).slice(0, 8).forEach((it) => {
          const s = document.createElement('span');
          s.className = 'soft-pill';
          s.textContent = `${it.name} ${fmt(it.weight_g, 1)} g`;
          chips.appendChild(s);
        });
        $('kpi-cal').textContent = `${fmt(n.total_calories_kcal, 1)} kcal`;
        $('kpi-wt').textContent = `${fmt(n.total_weight_g, 1)} g`;
        $('kpi-pro').textContent = `${fmt(n.protein_g, 1)} g`;
        renderBar('fat', '脂肪', n.fat_g, null, null, 100);
        renderBar('carb', '碳水', n.carbohydrate_g, null, null, 120);
      } else {
        const capTag = capModel ? capModel.toUpperCase() : '描述';
        const ivTag = ivModel === 'clip' ? 'Omni CLIP' : (ivModel || '区间');
        $('ing-chips').innerHTML = `<span class="fast-mode-note">快速模式 · ${capTag} 描述 + ${ivTag} 区间</span>`;
        $('nut-sub').textContent = '当前展示实时营养点估计与 90% 区间（逐字段 90% 为校准目标）';
      }

      if (ivModel) {
        setBanner(`3/3 正在串行计算 Split Conformal 区间 (${ivModel})…`, false, true);
        const ivRes = await callPredict('interval', ivModel, dev, f);
        state.liveData.interval = ivRes;
        const fields = ivRes.result.fields || {};
        $('conformal-badge').textContent = `Split Conformal · ${ivModel}`;
        $('nut-sub').textContent = `校准版本：${ivRes.result.calibration_version || '—'} · 逐字段 90% 为校准目标`;
        if (fields.total_calories_kcal) {
          $('kpi-cal').textContent = `${fmt(fields.total_calories_kcal.point, 1)} kcal`;
          $('kpi-cal-range').textContent = `区间 [${fmt(fields.total_calories_kcal.lower, 1)}, ${fmt(fields.total_calories_kcal.upper, 1)}]`;
          $('kpi-wt').textContent = `${fmt(fields.total_weight_g.point, 1)} g`;
          $('kpi-wt-range').textContent = `区间 [${fmt(fields.total_weight_g.lower, 1)}, ${fmt(fields.total_weight_g.upper, 1)}]`;
          $('kpi-pro').textContent = `${fmt(fields.protein_g.point, 1)} g`;
          $('kpi-pro-range').textContent = `区间 [${fmt(fields.protein_g.lower, 1)}, ${fmt(fields.protein_g.upper, 1)}]`;
          renderBar('fat', '脂肪', fields.fat_g.point, fields.fat_g.lower, fields.fat_g.upper, 100);
          renderBar('carb', '碳水', fields.carbohydrate_g.point, fields.carbohydrate_g.lower, fields.carbohydrate_g.upper, 120);
        }
      } else {
        $('conformal-badge').textContent = 'Split Conformal · 未配置';
        $('kpi-cal-range').textContent = '区间模型未配置';
        $('kpi-wt-range').textContent = '区间模型未配置';
        $('kpi-pro-range').textContent = '区间模型未配置';
      }
      state.lastExportObj = { source: 'live_inference', ...state.liveData };
      renderTrustPanel();
      setBanner('实时串行推理完成（source=live_inference）');
      setTimeout(() => { if (!state.busy) setBanner(''); }, 3500);
    } catch (e) {
      setBanner(e.message, true, false);
    } finally {
      state.busy = false;
      $('btn-upload').disabled = false;
      $('btn-sample').disabled = false;
      $('btn-rerun').disabled = false;
    }
  }

  $('btn-live-interval').onclick = async () => {
    if (state.busy || !state.currentCase) return;
    const ivModel = firstReady('interval', 'clip');
    if (!ivModel) { setBanner('区间模型暂未就绪', true); return; }
    const token = ++state.intervalReqToken;
    const targetCaseId = state.currentCase.id;
    const assetId = state.currentCase.asset_id;
    state.busy = true;
    $('btn-live-interval').disabled = true;
    $('btn-upload').disabled = true;
    $('btn-sample').disabled = true;
    $('btn-rerun').disabled = true;
    setBanner(`正在对离线样例实时计算 90% 区间 (${ivModel})…`, false, true);
    try {
      const imgRes = await fetch(`/api/offline/asset?id=${encodeURIComponent(assetId)}`);
      if (!imgRes.ok) throw new Error(`离线样例图片加载失败 (HTTP ${imgRes.status})`);
      const blob = await imgRes.blob();
      const f = new File([blob], `${targetCaseId}.jpg`, { type: 'image/jpeg' });
      const ivData = await callPredict('interval', ivModel, $('sel-device').value, f);
      if (state.mode !== 'offline' || !state.currentCase || state.currentCase.id !== targetCaseId || state.intervalReqToken !== token) {
        return;
      }
      state.offlineLiveInterval = ivData;
      renderOfflineNutrition();
      state.lastExportObj = { source: 'offline_case_with_live_interval', case: state.currentCase, live_interval: ivData };
      setBanner('已完成该样例的实时 90% 区间计算');
      setTimeout(() => { if (!state.busy) setBanner(''); }, 3000);
    } catch (e) {
      setBanner(e.message, true);
    } finally {
      state.busy = false;
      $('btn-live-interval').disabled = false;
      $('btn-upload').disabled = false;
      $('btn-sample').disabled = false;
      $('btn-rerun').disabled = false;
    }
  };

  /* ---------- Tab 2: 评测案例 ---------- */
  document.querySelectorAll('.subview-btn').forEach((btn) => {
    btn.onclick = () => {
      const sv = btn.dataset.subview;
      document.querySelectorAll('.subview-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const isExp = sv === 'experiments';
      $('filter-bar').hidden = isExp;
      $('cases-gallery').hidden = isExp;
      $('exp-section').hidden = !isExp;
      $('cases-view-title').textContent = isExp ? '全任务定量实验总览' : '离线精选评测案例库';
      $('cases-view-sub').textContent = isExp
        ? '汇总任务一（V1–V4）、SCST 强化学习、任务二与营养极限挑战、LLM-as-Judge 及局部证据重排序实验指标'
        : '点击任意卡片即可在「图像分析」中加载完整离线数据；所有结果均来自仓库真实实验记录';
    };
  });

  document.querySelectorAll('.filter-btn').forEach((btn) => {
    btn.onclick = () => {
      state.activeFilter = btn.dataset.filter;
      document.querySelectorAll('.filter-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderGallery();
    };
  });

  function renderGallery() {
    const box = $('cases-gallery');
    box.replaceChildren();
    const f = state.activeFilter;
    if (f === 'all' || f === 'judge') {
      state.cases.judge_cases.forEach((c) => {
        const card = document.createElement('div');
        card.className = 'case-card';
        card.innerHTML = `<div class="case-thumb"><img loading="lazy" src="/api/offline/asset?id=${encodeURIComponent(c.asset_id)}" alt="${c.category}"></div>
          <div class="case-tags"><span class="case-tag">Judge 盲评</span>${c.nutrition ? '<span class="case-tag">Task2 B</span>' : ''}${c.scst ? '<span class="case-tag">SCST</span>' : ''}</div>
          <div class="case-title">#${c.sample_id} · ${c.category}</div>
          <div class="case-desc">${(c.captions[0] && c.captions[0].text) || ''}</div>`;
        card.onclick = () => loadOfflineJudgeCase(c);
        box.appendChild(card);
      });
    }
    if (f === 'all' || f === 'attention') {
      state.cases.attention_cases.forEach((a, idx) => {
        const card = document.createElement('div');
        card.className = 'case-card';
        card.innerHTML = `<div class="case-thumb"><img loading="lazy" src="/api/offline/asset?id=${encodeURIComponent(a.asset_id)}" alt="${a.sample_name}"></div>
          <div class="case-tags"><span class="case-tag">注意力热图</span><span class="case-tag">V2</span></div>
          <div class="case-title">${a.sample_name} · ${a.category}</div>
          <div class="case-desc">${a.caption}</div>`;
        card.onclick = () => loadOfflineAttentionCase(idx);
        box.appendChild(card);
      });
    }
    if (f === 'rerank') {
      state.cases.rerank_cases.forEach((r, idx) => {
        const card = document.createElement('div');
        card.className = 'case-card case-card-text';
        card.innerHTML = `<div class="case-tags"><span class="case-tag">重排序对比</span>${r.local_evidence ? '<span class="case-tag">局部证据</span>' : ''}</div>
          <div class="case-title">${r.category}</div>
          <div class="case-desc">CLIP 重排：${r.beam_clip}</div>`;
        card.onclick = () => {
          state.currentRerankIdx = idx;
          state.trustMode = 'rerank';
          if (state.currentCase) loadOfflineJudgeCase(state.currentCase);
          state.trustMode = 'rerank';
          renderTrustPanel();
          switchView('analyze');
        };
        box.appendChild(card);
      });
    }
  }

  function renderExperiments() {
    const exp = state.experiments;
    if (!exp) return;
    const grid = $('exp-grid');
    grid.replaceChildren();

    const addCard = (title, sub, headers, rows) => {
      const c = document.createElement('div');
      c.className = 'card';
      c.innerHTML = `<h3>${title}</h3><p class="card-sub">${sub}</p>
        <table class="exp-table"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>
        <tbody>${rows.map((r) => `<tr>${r.map((cell) => `<td>${cell}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
      grid.appendChild(c);
    };

    if (exp.task1_four_model && exp.task1_four_model.length) {
      addCard('任务一多模型与 SCST 对照 (Test 4,938)', '含重训 V1 / 原 V2 / V3.2 / V4 与同预算 SCST',
        ['模型', 'BLEU-4', 'ROUGE-L', 'CIDEr-D'],
        [
          ...exp.task1_four_model.map((r) => [r['模型'], r['BLEU-4'], r['ROUGE-L'], r['CIDEr-D']]),
          ...(exp.scst_comparison || []).map((r) => [`SCST臂 · ${r.model}`, Number(r.BLEU4_percent).toFixed(4), Number(r.ROUGE_L).toFixed(4), Number(r.CIDEr_D).toFixed(4)]),
        ]);
    }
    if (exp.task2_summary) {
      const findMetric = (arr, m, f) => (arr || []).find((r) => r.model === m && r.field === f);
      const task2Rows = exp.task2_summary.filter((r) => r.split === 'test')
        .map((r) => [`Task2 ${r.model.toUpperCase()}`, `Micro-F1 ${r.micro_f1.toFixed(3)}`, `热量MAE ${r.calories_mae_kcal.toFixed(1)} kcal`]);
      for (const [m, label] of [['clip', 'Omni CLIP (2,368)'], ['resnet18', 'Omni ResNet18 (2,368)']]) {
        const cal = findMetric(exp.challenge_omni, m, 'total_calories_kcal');
        const wt = findMetric(exp.challenge_omni, m, 'total_weight_g');
        if (cal) task2Rows.push([label, `热量MAE ${cal.MAE.toFixed(1)} kcal`, wt ? `总重MAE ${wt.MAE.toFixed(1)} g` : '—']);
      }
      const nvCal = findMetric(exp.challenge_nv, 'adapted', 'total_calories_kcal');
      const nvWt = findMetric(exp.challenge_nv, 'adapted', 'total_weight_g');
      if (nvCal) task2Rows.push(['餐盘适配 (67)', `热量MAE ${nvCal.mae.toFixed(1)} kcal`, nvWt ? `总重MAE ${nvWt.mae.toFixed(1)} g` : '—']);
      addCard('任务二 · 结构化膳食 (Test 506) & 单图营养点预测', 'Task2 A/B/BGEN 的 F1、热量 MAE 与营养挑战单图点误差',
        ['模型 / 实验', '核心指标 1', '核心指标 2'], task2Rows);
    }
    if (exp.judge_means && exp.judge_means.length) {
      const judgeRows = exp.judge_means.map((r) => [r['Caption 模型'], r['视觉一致性'], r['食物识别准确性'], r['细节准确性'], r['语言质量']]);
      addCard('选做二 · 四模型 LLM-as-Judge 四维均分 (n=30)', 'DeepSeek V4.1 Flash 1017 盲评，四维分开报告不加总',
        ['模型', '视觉', '识别', '细节', '语言'], judgeRows);
    }
    if (exp.scst_judge_summary) {
      const armNames = { ce_original: 'CE 原版 (ce_original)', ce_continued: 'CE 续训 (ce_continued)', scst: 'SCST 强化学习 (scst)' };
      const scstJudgeRows = Object.entries(exp.scst_judge_summary).map(([arm, sc]) => [
        armNames[arm] || arm, sc.visual_consistency, sc.food_identification, sc.detail_accuracy, sc.language_quality,
      ]);
      addCard('选做二 · SCST 三臂对照盲评均分 (n=30)', 'Gemini 4 Hydrogen (Medium) 视觉子 Agent 盲评（与原 DeepSeek 四模型不同裁判，口径分开对比）',
        ['模型臂', '视觉', '识别', '细节', '语言'], scstJudgeRows);
    }
    if (exp.rerank_pool && exp.rerank_pool.methods) {
      const m = exp.rerank_pool.methods;
      addCard('创新一 · 候选池与局部证据重排序 (n=99)', '对比 4 条 Beam、+Greedy 与局部证据重排序',
        ['配置', '无可见证据率', '食材召回率'],
        [
          ['4 Beam 全图 CLIP', `${(m.beam_clip.point[0] * 100).toFixed(2)}%`, `${(m.beam_clip.point[1] * 100).toFixed(2)}%`],
          ['4 Beam+Greedy 全图', `${(m.plus_greedy.point[0] * 100).toFixed(2)}%`, `${(m.plus_greedy.point[1] * 100).toFixed(2)}%`],
          ['9 槽位 局部+全图', `${(m.expanded_local.point[0] * 100).toFixed(2)}%`, `${(m.expanded_local.point[1] * 100).toFixed(2)}%`],
        ]);
    }
    if (exp.challenge_omni || exp.challenge_nv) {
      const findMetric = (arr, m, f) => (arr || []).find((r) => r.model === m && r.field === f);
      const covRows = [];
      for (const [m, label] of [['clip', 'Omni CLIP (2,368)'], ['resnet18', 'Omni ResNet18 (2,368)']]) {
        const cal = findMetric(exp.challenge_omni, m, 'total_calories_kcal');
        const all5 = exp.challenge_coverage && exp.challenge_coverage[m] ? exp.challenge_coverage[m].all_five_covered_fraction : null;
        if (cal) {
          const tag = cal.coverage < 0.9 ? '（欠覆盖）' : '';
          const all5Txt = all5 != null ? ` · 五项全中 ${(all5 * 100).toFixed(2)}%` : '';
          covRows.push([label, `${(cal.coverage * 100).toFixed(2)}%${tag}`, `${cal.mean_width.toFixed(1)} kcal${all5Txt}`]);
        }
      }
      const nvCal = findMetric(exp.challenge_nv, 'adapted', 'total_calories_kcal');
      const nvCarb = findMetric(exp.challenge_nv, 'adapted', 'carbohydrate_g');
      if (nvCal) {
        const carbNote = nvCarb ? `（碳水 ${(nvCarb.coverage * 100).toFixed(2)}% 欠覆盖）` : '';
        covRows.push(['NutritionVerse 餐盘适配 (67)', `${(nvCal.coverage * 100).toFixed(2)}%（宽区间）`, `${nvCal.mean_width.toFixed(1)} kcal${carbNote}`]);
      }
      addCard('创新二 · Split Conformal 营养区间校准', '90% 目标下实测覆盖率与平均区间宽度（如实标注欠覆盖与宽区间现象）',
        ['实验 / 模型', '热量覆盖率 (90%目标)', '平均区间宽度 / 联合覆盖'], covRows);
    }
  }

  /* ---------- Modal JSON Export ---------- */
  $('btn-json').onclick = () => {
    $('json-pre').textContent = JSON.stringify(state.lastExportObj || {}, null, 2);
    $('json-modal').hidden = false;
  };
  $('btn-close-modal').onclick = () => { $('json-modal').hidden = true; };
  $('json-modal').onclick = (e) => { if (e.target === $('json-modal')) $('json-modal').hidden = true; };
  $('btn-close-img-modal').onclick = () => { $('img-modal').hidden = true; };
  $('img-modal').onclick = (e) => { if (e.target === $('img-modal')) $('img-modal').hidden = true; };
  $('btn-goto-cases').onclick = () => switchView('cases');
  $('btn-download-json').onclick = () => {
    if (!state.lastExportObj) return;
    const blob = new Blob([JSON.stringify(state.lastExportObj, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `foodlens-${state.mode}-${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  /* ---------- Init ---------- */
  async function safeFetchJson(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} (HTTP ${r.status})`);
    return r.json();
  }

  async function init() {
    const [mRes, cRes, eRes] = await Promise.allSettled([
      safeFetchJson('/api/models'),
      safeFetchJson('/api/offline/cases'),
      safeFetchJson('/api/offline/experiments'),
    ]);
    const errs = [];
    if (mRes.status === 'fulfilled') { state.catalog = mRes.value; populateSelects(); } else errs.push(mRes.reason.message);
    if (cRes.status === 'fulfilled') { state.cases = cRes.value; } else errs.push(cRes.reason.message);
    if (eRes.status === 'fulfilled') { state.experiments = eRes.value; } else errs.push(eRes.reason.message);

    renderGallery();
    renderExperiments();
    const best = pickBestDefaultCase();
    if (best) loadOfflineJudgeCase(best);
    if (errs.length) setBanner(`部分接口加载异常：${errs.join('；')}`, true);
  }

  init();
})();
