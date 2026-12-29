/* Interactive logic for 3D Part Representation Learning Research Dashboard */
(function () {
  "use strict";

  const STATE = {
    tab: "architecture",
    archRun: "e7_linear_cats_sharedW_mlp",
    archScale: "10k",
    showGhosts: false,
    archCfg: {
      fusion: "linear",
      slot_init: "learned",
      norm: "slots",
      proj_mode: "shared_w",
      slot_sa: false,
      slot_ffn: false,
      pt_update: true,
      pt_mlp: true,
      mask_head: "sigmoid",
      direct_mask_head: false,
    },
    selectedBlock: "xattn",
    galleryObjKey: "Table_30741",
    galleryPreset: "trio",
    galleryRuns: new Set([
      "e0_baseline_bico_detr",
      "e7_linear_cats_sharedW_mlp",
      "e2b_bico_cats_ptupd_mlp",
    ]),
    chartMetric: "unlabeled",
    chartEval: "auto_k",
    includeOutlier: false,
    tableEval: "auto_k",
    results: null,
    manifest: null,
  };

  const PRESETS = {
    trio: [
      "e0_baseline_bico_detr",
      "e7_linear_cats_sharedW_mlp",
      "e2b_bico_cats_ptupd_mlp",
    ],
    norm: [
      "e0_baseline_bico_detr",
      "e1_bico_cats_slotnorm",
      "e2a_bico_cats_ptupd",
      "e2b_bico_cats_ptupd_mlp",
      "e3_bico_cats_softmax_head",
      "e4_bico_cats_fps_init",
    ],
    compact: [
      "e0_baseline_bico_detr",
      "e5_bico_cats_sharedW",
      "e6_linear_cats_sharedW",
      "e7_linear_cats_sharedW_mlp",
      "e8_linear_cats_weightfree",
    ],
  };

  const VALID_TABS = new Set(["architecture", "results", "articulation", "generative", "preferred", "roadmap", "paper", "log"]);

  function fmtM(n) {
    return (n / 1e6).toFixed(2) + "M";
  }
  function fmtInt(n) {
    return n.toLocaleString("en-US");
  }
  function fmtScore(v) {
    return typeof v === "number" ? v.toFixed(3) : "\u2014";
  }
  function fmtDeltaPct(p) {
    if (p === 0) return "0.0%";
    return (p > 0 ? "+" : "\u2212") + Math.abs(p).toFixed(1) + "%";
  }

  function renderMath(el, tex) {
    if (window.katex && tex) {
      try {
        window.katex.render(tex, el, { displayMode: false, throwOnError: false });
        return;
      } catch (_err) {
        /* fallback to text */
      }
    }
    el.textContent = tex;
  }

  function renderStaticMath() {
    document.querySelectorAll("[data-tex]").forEach((el) => {
      renderMath(el, el.getAttribute("data-tex"));
    });
  }

  function variantByRun(runName) {
    return STATE.results.variants.find((v) => v.run_name === runName) || STATE.results.variants[0];
  }

  function hideMathPopover() {
    const pop = document.getElementById("math-popover");
    if (!pop) return;
    pop.classList.remove("visible");
    pop.setAttribute("aria-hidden", "true");
  }

  function positionMathPopover(pop, clientX, clientY) {
    const pad = 12;
    const gap = 16;
    const rect = pop.getBoundingClientRect();
    let left = clientX - rect.width / 2;
    if (left < pad) left = pad;
    if (left + rect.width > window.innerWidth - pad) {
      left = Math.max(pad, window.innerWidth - rect.width - pad);
    }
    let top = clientY - rect.height - gap;
    if (top < pad) {
      top = Math.min(window.innerHeight - rect.height - pad, clientY + gap + 6);
    }
    pop.style.left = Math.round(left) + "px";
    pop.style.top = Math.round(top) + "px";
  }

  function showMathPopover(info, clientX, clientY) {
    const pop = document.getElementById("math-popover");
    if (!pop || !info) return;
    const badgeMap = {
      frozen: '<span class="tag tag-neutral">Frozen</span>',
      unchanged: '<span class="tag tag-neutral">Baseline</span>',
      modified: '<span class="tag tag-modified">Modified</span>',
      added: '<span class="tag tag-recommended">Added</span>',
      loss: '<span class="tag tag-modified">Head</span>',
    };
    const badge = info.state && badgeMap[info.state] ? badgeMap[info.state] : "";
    pop.innerHTML =
      `<div class="mp-head"><span class="mp-title">${svgEsc(info.title)}</span>${badge}</div>` +
      `<div class="mp-eq"></div>` +
      (info.shape ? `<div class="mp-shape">${svgEsc(info.shape)}</div>` : "") +
      (info.intuition ? `<div class="mp-note">${svgEsc(info.intuition)}</div>` : "");
    renderMath(pop.querySelector(".mp-eq"), info.tex);
    pop.classList.add("visible");
    pop.setAttribute("aria-hidden", "false");
    positionMathPopover(pop, clientX, clientY);
  }

  function setTab(tabName, updateHash) {
    hideMathPopover();
    const mapped = tabName === "phase2" ? "articulation" : tabName;
    const next = VALID_TABS.has(mapped) ? mapped : "architecture";
    STATE.tab = next;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === next;
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === "panel-" + next);
    });
    if (updateHash) {
      history.replaceState(null, "", "#" + next);
    }
    if (next === "results") {
      renderParetoChart();
    }
  }

  function populateKPIs() {
    const completed = STATE.results.variants.filter((v) => v.status === "completed");
    const running = STATE.results.variants.filter((v) => v.status === "running");
    document.getElementById("kpi-completed").textContent =
      completed.length + " / " + (completed.length + running.length);

    let bestUnlab = completed[0];
    let bestLabel = completed[0];
    completed.forEach((v) => {
      if (v.auto_k.unlabeled > bestUnlab.auto_k.unlabeled) bestUnlab = v;
      if (v.auto_k.label_aware > bestLabel.auto_k.label_aware) bestLabel = v;
    });
    const base = variantByRun("e0_baseline_bico_detr");
    const dU = bestUnlab.auto_k.unlabeled - base.auto_k.unlabeled;
    const dL = bestLabel.auto_k.label_aware - base.auto_k.label_aware;

    document.getElementById("kpi-unlab").textContent = fmtScore(bestUnlab.auto_k.unlabeled);
    document.getElementById("kpi-unlab-sub").textContent =
      bestUnlab.short_label + " (+" + dU.toFixed(3) + " vs. Base)";
    document.getElementById("kpi-label").textContent = fmtScore(bestLabel.auto_k.label_aware);
    document.getElementById("kpi-label-sub").textContent =
      bestLabel.short_label + " (+" + dL.toFixed(3) + " vs. Base)";
    const rec = variantByRun("e7_linear_cats_sharedW_mlp");
    document.getElementById("kpi-params").textContent = fmtDeltaPct(rec.delta_params_pct);
  }

  /* ---------------- TAB 1: SELF-REWIRING ARCHITECTURE ---------------- */
  function computeExactParams(cfg, scale) {
    const D = 768;
    const K = 32;
    const H = 8;
    const is100k = scale === "100k";
    const gDim = 448;
    const sDim = is100k ? 1386 : 768;
    const L = is100k ? 7 : 3;
    const bicoFuser = is100k ? 11896012 : 6856840;
    const proj = is100k ? 2669908 : 2035840;
    const baseTotal = is100k ? 85816353 : 38457609;

    const fuser =
      cfg.fusion === "linear"
        ? 2 * gDim + 2 * sDim + (gDim + sDim) * D + D
        : bicoFuser;
    const useCats =
      cfg.norm === "slots" ||
      cfg.pt_update ||
      cfg.proj_mode !== "separate" ||
      !cfg.slot_sa ||
      !cfg.slot_ffn;
    const nHeadsEff = cfg.proj_mode === "separate" ? H : 1;

    const slotInit = cfg.slot_init === "learned" ? K * D : 0;
    const slotSaL = cfg.slot_sa ? 2 * D + 4 * (D * D + D) : 0;
    const xattnL =
      cfg.proj_mode === "separate"
        ? 2 * D + 4 * (D * D + D) + (useCats ? H : 0)
        : cfg.proj_mode === "shared_w"
        ? D * D + 1
        : 1;
    const slotFfnL = cfg.slot_ffn ? 2 * D + 8 * D * D + 5 * D : 0;
    const ptUpdL = cfg.pt_update ? 4 * D + nHeadsEff + 1 : 0;
    const ptMlpL = cfg.pt_update && cfg.pt_mlp ? 2 * D + 4 * D * D + 3 * D : 0;
    const maskHead = cfg.direct_mask_head ? 1 : 2 * (D * D + D);
    const tail = 4 * D + (D + 1);
    const perLayer = slotSaL + xattnL + slotFfnL + ptUpdL + ptMlpL;
    const slot = slotInit + tail + maskHead + L * perLayer;
    const total = fuser + slot + proj;
    return {
      layers: L,
      sDim,
      gDim,
      fuser,
      slot,
      projectors: proj,
      total,
      baseTotal,
      deltaPct: ((total - baseTotal) / baseTotal) * 100,
      parts: {
        slotInit,
        slotSaL,
        xattnL,
        slotFfnL,
        ptUpdL,
        ptMlpL,
        maskHead,
      },
    };
  }

  function matchVariant(cfg) {
    return (
      STATE.results.variants.find(
        (v) =>
          v.fusion === cfg.fusion &&
          v.slot_init === cfg.slot_init &&
          v.norm === cfg.norm &&
          v.proj_mode === cfg.proj_mode &&
          Boolean(v.slot_sa) === Boolean(cfg.slot_sa) &&
          Boolean(v.slot_ffn) === Boolean(cfg.slot_ffn) &&
          Boolean(v.pt_update) === Boolean(cfg.pt_update) &&
          Boolean(v.pt_mlp) === Boolean(cfg.pt_mlp) &&
          v.mask_head === cfg.mask_head &&
          Boolean(v.direct_mask_head) === Boolean(cfg.direct_mask_head)
      ) || null
    );
  }

  function loadVariantIntoSwitchboard(runName) {
    const v = variantByRun(runName);
    STATE.archRun = v.run_name;
    STATE.archCfg = {
      fusion: v.fusion,
      slot_init: v.slot_init,
      norm: v.norm,
      proj_mode: v.proj_mode,
      slot_sa: Boolean(v.slot_sa),
      slot_ffn: Boolean(v.slot_ffn),
      pt_update: Boolean(v.pt_update),
      pt_mlp: Boolean(v.pt_mlp),
      mask_head: v.mask_head,
      direct_mask_head: Boolean(v.direct_mask_head),
    };
    syncSwitchboardUI();
    renderArchGraph();
  }

  function syncSwitchboardUI() {
    const cfg = STATE.archCfg;
    const matched = matchVariant(cfg);
    const sel = document.getElementById("arch-variant-select");
    sel.value = matched ? matched.run_name : "__custom__";

    const setSeg = (field, val) => {
      document.querySelectorAll(`.sw-seg[data-field="${field}"] .seg-btn`).forEach((b) => {
        b.classList.toggle("active", b.dataset.val === val);
      });
    };
    setSeg("fusion", cfg.fusion);
    setSeg("slot_init", cfg.slot_init);
    setSeg("norm", cfg.norm);
    setSeg("proj_mode", cfg.proj_mode);
    setSeg("pt_feedback", cfg.pt_update ? (cfg.pt_mlp ? "mlp" : "broadcast") : "static");
    setSeg(
      "mask_head_combo",
      cfg.direct_mask_head ? "softmax_direct" : cfg.mask_head === "softmax" ? "softmax_proj" : "sigmoid"
    );

    document.getElementById("sw-slot-sa").checked = Boolean(cfg.slot_sa);
    document.getElementById("sw-slot-ffn").checked = Boolean(cfg.slot_ffn);
    document.getElementById("arch-show-ghosts").checked = Boolean(STATE.showGhosts);

    document.querySelectorAll("#arch-scale-toggle .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.scale === STATE.archScale);
    });
  }

  function initArchSelector() {
    const sel = document.getElementById("arch-variant-select");
    sel.innerHTML = "";
    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom combination (untested)";
    sel.appendChild(customOpt);

    const groups = {};
    STATE.results.variants.forEach((v) => {
      if (!groups[v.group]) groups[v.group] = [];
      groups[v.group].push(v);
    });
    Object.entries(groups).forEach(([gName, list]) => {
      const og = document.createElement("optgroup");
      og.label = gName;
      list.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v.run_name;
        const suffix = v.recommended ? " (Recommended)" : v.status === "running" ? " (Running)" : "";
        opt.textContent = v.label + suffix + "  [" + fmtM(v.params_total) + "]";
        og.appendChild(opt);
      });
      sel.appendChild(og);
    });

    sel.addEventListener("change", () => {
      if (sel.value !== "__custom__") {
        loadVariantIntoSwitchboard(sel.value);
      }
    });

    document.querySelectorAll("#arch-scale-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.archScale = btn.dataset.scale;
        syncSwitchboardUI();
        renderArchGraph();
      });
    });

    document.getElementById("arch-show-ghosts").addEventListener("change", (ev) => {
      STATE.showGhosts = ev.target.checked;
      renderArchGraph();
    });

    const wireSeg = (field, handler) => {
      document.querySelectorAll(`.sw-seg[data-field="${field}"] .seg-btn`).forEach((btn) => {
        btn.addEventListener("click", () => {
          handler(btn.dataset.val);
          syncSwitchboardUI();
          renderArchGraph();
        });
      });
    };
    wireSeg("fusion", (val) => {
      STATE.archCfg.fusion = val;
    });
    wireSeg("slot_init", (val) => {
      STATE.archCfg.slot_init = val;
    });
    wireSeg("norm", (val) => {
      STATE.archCfg.norm = val;
    });
    wireSeg("proj_mode", (val) => {
      STATE.archCfg.proj_mode = val;
    });
    wireSeg("pt_feedback", (val) => {
      if (val === "static") {
        STATE.archCfg.pt_update = false;
        STATE.archCfg.pt_mlp = false;
      } else if (val === "broadcast") {
        STATE.archCfg.pt_update = true;
        STATE.archCfg.pt_mlp = false;
      } else {
        STATE.archCfg.pt_update = true;
        STATE.archCfg.pt_mlp = true;
      }
    });
    wireSeg("mask_head_combo", (val) => {
      if (val === "sigmoid") {
        STATE.archCfg.mask_head = "sigmoid";
        STATE.archCfg.direct_mask_head = false;
      } else if (val === "softmax_proj") {
        STATE.archCfg.mask_head = "softmax";
        STATE.archCfg.direct_mask_head = false;
      } else {
        STATE.archCfg.mask_head = "softmax";
        STATE.archCfg.direct_mask_head = true;
      }
    });

    document.getElementById("sw-slot-sa").addEventListener("change", (ev) => {
      STATE.archCfg.slot_sa = ev.target.checked;
      syncSwitchboardUI();
      renderArchGraph();
    });
    document.getElementById("sw-slot-ffn").addEventListener("change", (ev) => {
      STATE.archCfg.slot_ffn = ev.target.checked;
      syncSwitchboardUI();
      renderArchGraph();
    });

    loadVariantIntoSwitchboard(STATE.archRun);
  }

  function stateStyle(st) {
    if (st === "frozen") return { fill: "#f1f5f9", stroke: "rgba(15,23,42,0.22)", text: "#475569", sub: "#64748b" };
    if (st === "modified") return { fill: "#eef4fb", stroke: "#1e4d8c", text: "#1e4d8c", sub: "#3b5f96" };
    if (st === "added") return { fill: "#ecfdf5", stroke: "#059669", text: "#047857", sub: "#065f46" };
    return { fill: "#ffffff", stroke: "rgba(15,23,42,0.26)", text: "#0f172a", sub: "#475569" };
  }

  function stateLabel(st) {
    return {
      frozen: "Frozen",
      unchanged: "Baseline",
      modified: "Modified",
      added: "Added",
    }[st] || st;
  }

  function buildDynamicSummary(cfg, matched, p) {
    if (matched) {
      return {
        removed: matched.removed_items,
        added: matched.added_items,
        logic: matched.logic_summary,
        eq: matched.equation_note,
      };
    }
    const removed = [];
    const added = [];
    if (cfg.fusion === "linear") removed.push("Removed 16-NN BiCo cross-attention fuser");
    if (cfg.fusion === "linear") added.push("Modality-normalized Linear fusion (kNN-free)");
    if (cfg.slot_init === "fps_voronoi") {
      removed.push("Removed learned cross-shape partlet prototypes");
      added.push("3D FPS Voronoi cell-mean initialization (0 params)");
    }
    if (cfg.norm === "slots") {
      removed.push("Removed point-axis softmax denominator");
      added.push("Slot-axis vMF softmax + area-normalized M-step");
    }
    if (cfg.proj_mode === "shared_w") {
      removed.push("Removed separate W_q, W_k, W_v matrices");
      added.push("Single shared projection W per layer (Wx . Ws)");
    } else if (cfg.proj_mode === "none") {
      removed.push("Removed all Q/K/V/shared projection matrices");
      added.push("Parameter-free cosine similarity in cross-attention");
    }
    if (!cfg.slot_sa) removed.push("Removed slot-to-slot self-attention");
    if (!cfg.slot_ffn) removed.push("Removed Slot FFN");
    if (cfg.pt_update) {
      removed.push("Removed static point features across decoder layers");
      added.push("CATS Steps (3)-(4) point broadcast feedback");
    }
    if (cfg.pt_update && cfg.pt_mlp) {
      added.push("Residual 2x Point MLP (768 -> 1536 -> 768) per layer");
    }
    if (cfg.direct_mask_head) {
      removed.push("Removed mask head Q/K linear projections and sigmoid");
      added.push("Direct cosine slot-axis softmax mask head (1 scalar)");
    } else if (cfg.mask_head === "softmax") {
      removed.push("Removed independent sigmoid mask head");
      added.push("Projected slot-axis softmax mask head (CE + dustbin)");
    }
    if (!removed.length) removed.push("No modules removed vs. baseline");
    if (!added.length) added.push("No new modules added vs. baseline");

    const normTerm = cfg.norm === "slots" ? "\\operatorname{softmax}_{i}" : "\\operatorname{softmax}_{p}";
    const simTerm =
      cfg.proj_mode === "separate"
        ? "(W_q s_i)\\cdot(W_k x_p)"
        : cfg.proj_mode === "shared_w"
        ? "(W s_i)\\cdot(W x_p)"
        : "\\hat{s}_i \\cdot \\hat{x}_p";
    const fbTerm = cfg.pt_update
      ? cfg.pt_mlp
        ? ",\\; x_p^{\\ell+1} = \\operatorname{MLP}(\\operatorname{Norm}(x_p^{\\ell} + \\alpha S^{(1)} s^{\\ell+1}))"
        : ",\\; x_p^{\\ell+1} = \\operatorname{Norm}(x_p^{\\ell} + \\alpha S^{(1)} s^{\\ell+1})"
      : ",\\; x_p^{\\ell+1} = x_p^{\\ell}";

    return {
      removed,
      added,
      logic:
        `Custom untested graph wired end-to-end with ${p.layers} decoder layers (${STATE.archScale.toUpperCase()}). ` +
        `Total exact analytical budget is ${fmtInt(p.total)} parameters (${fmtDeltaPct(p.deltaPct)} vs. ${STATE.archScale === "100k" ? "100K 7L Ref" : "10K Baseline"}).`,
      eq: `S_{pi} = ${normTerm}\\!\\big(\\kappa\\,${simTerm}\\big)${fbTerm}`,
    };
  }

  function svgEsc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderNotationBar(scale) {
    const bar = document.getElementById("arch-notation-bar");
    if (!bar) return;
    const is100k = scale === "100k";
    const N = is100k ? "100{,}000" : "10{,}000";
    const Du = is100k ? "1{,}386" : "768";
    const semLbl = is100k ? "Utonia" : "DINOv2";
    const items = [
      ["P \\in \\mathbb{R}^{N\\times 3}", "3D coords"],
      ["G \\in \\mathbb{R}^{N\\times 448}", "PartField"],
      [`U \\in \\mathbb{R}^{N\\times ${Du}}`, semLbl],
      ["X^{(\\ell)} \\in \\mathbb{R}^{N\\times 768}", "point feats"],
      ["R^{(\\ell)} \\in \\mathbb{R}^{32\\times 768}", "partlets (K=32)"],
      [
        STATE.archCfg.norm === "slots"
          ? "S \\in [0,1]^{N\\times 32}"
          : "A \\in [0,1]^{32\\times N}",
        STATE.archCfg.norm === "slots" ? "point→partlet" : "partlet→point",
      ],
      ["M \\in [0,1]^{32\\times N}", "masks"],
    ];
    bar.innerHTML =
      `<span class="mono" style="font-size:11.5px;color:var(--ink-3);font-weight:500;">N=${is100k ? "100K" : "10K"}, K=32, D=768</span>` +
      items
        .map(
          ([tex, desc], idx) =>
            `<span class="notation-item"><span class="not-tex" data-idx="${idx}"></span><span>${svgEsc(desc)}</span></span>`
        )
        .join("");
    bar.querySelectorAll(".not-tex").forEach((el) => {
      renderMath(el, items[Number(el.dataset.idx)][0]);
    });
  }

  function buildAlgorithmSteps(cfg, p) {
    const semName = STATE.archScale === "100k" ? "Utonia" : "DINOv2";
    const Du = STATE.archScale === "100k" ? "1386" : "768";
    const steps = [];

    // Step 1: Fusion
    if (cfg.fusion === "bico") {
      steps.push({
        nodeId: "fusion",
        indented: false,
        state: "unchanged",
        title: "BiCoAttn local fusion (16-NN)",
        tex: "X^{(0)} = \\operatorname{BiCoAttn}\\big(G, U, \\mathcal{N}_{16}(P)\\big)",
        shape: `(N×448, N×${Du}, N×16)\n→ X⁰ : (N×768)`,
        intuition:
          "Couples geometry (PartField) and semantics (" +
          semName +
          ") inside each point's 16-NN neighborhood. Strong local cues, but dominates runtime (~13.0 ms of 16.4 ms at 10K; 44.1 ms of 54.9 ms on A100 MIG).",
      });
    } else {
      steps.push({
        nodeId: "fusion",
        indented: false,
        state: "modified",
        title: "Linear modal fusion (kNN-free)",
        tex: "X^{(0)} = W_f\\,[\\operatorname{LN}(G) \\,\\|\\, \\operatorname{LN}(U)] + b_f",
        shape: `(N×448 ‖ N×${Du})\n→ X⁰ : (N×768)`,
        intuition:
          "Tests whether the expensive 16-NN graph fuser is needed at all once the decoder runs iterative CATS refinement. Cuts fusion from 6.86M→0.94M params (10K) and 13.0 ms→0.40 ms (32× faster).",
      });
    }

    // Step 2: Partlet Init
    if (cfg.slot_init === "learned") {
      steps.push({
        nodeId: "slot_init",
        indented: false,
        state: "unchanged",
        title: "Initialize learned partlet prototypes",
        tex: "R^{(0)} = \\mathbf{E}_{\\text{slot}} \\quad (\\text{learned, shared across shapes})",
        shape: "→ R⁰ : (32×768)",
        intuition:
          "Shared learned tokens let partlet #i specialize in a consistent semantic concept across objects (e.g., chair legs, tabletops), directly supporting open-vocabulary naming.",
      });
    } else {
      steps.push({
        nodeId: "slot_init",
        indented: false,
        state: "modified",
        title: "3D FPS Voronoi register initialization",
        tex: "r_i^{(0)} = \\operatorname{Normalize}\\!\\Big(\\tfrac{1}{|B_i|}\\sum_{p \\in B_i} x_p^{(0)}\\Big)",
        shape: "(N×3, N×768)\n→ R⁰ : (32×768)",
        intuition:
          "Alan's Overleaf note (RATS-CATS/main.tex) suggests initializing 2D registers from grid-cell patch means. Adapted to 3D via farthest-point Voronoi cells. Failed on PartNet (0.420 / 0.065) because spatial cells drift across object poses and scales.",
      });
    }

    // Loop marker
    steps.push({ isLoop: true, label: `for layer l = 0, ..., ${p.layers - 1} do` });

    // Optional Slot Self-Attention
    if (cfg.slot_sa) {
      steps.push({
        nodeId: "slot_sa",
        indented: true,
        state: "unchanged",
        title: "Partlet self-attention",
        tex: "R \\leftarrow R + \\operatorname{MHA}\\big(\\operatorname{LN}(R)\\big)",
        shape: "(32×768) → (32×768)",
        intuition:
          "Lets the 32 partlets coordinate and avoid claiming the same part. In RATS-CATS, Alan questioned whether slot-to-slot communication is still needed when slot-axis competition already forces parts apart.",
      });
    } else if (STATE.showGhosts) {
      steps.push({
        nodeId: "slot_sa",
        indented: true,
        omitted: true,
        title: "Partlet self-attention (removed)",
        tex: "\\text{skipped}",
        shape: "—",
        intuition: "Dropped to test whether slot-axis competition alone prevents partlet collapse (saves 2.36M / layer).",
      });
    }

    // Cross-Attn E-M Step (always active)
    const projDesc =
      cfg.proj_mode === "separate"
        ? "Q = W_q R,\\; K = W_k X,\\; V = W_v X"
        : cfg.proj_mode === "shared_w"
        ? "Q = W R,\\; K = V = W X"
        : "Q = R,\\; K = V = X";
    const normEq =
      cfg.norm === "slots"
        ? "S_{pi} = \\frac{e^{\\kappa\\,\\hat{q}_i \\cdot \\hat{k}_p}}{\\sum_{j=1}^{32} e^{\\kappa\\,\\hat{q}_j \\cdot \\hat{k}_p}}, \\quad r_i \\leftarrow r_i + \\frac{\\sum_p S_{pi} v_p}{\\sum_p S_{pi} + \\epsilon}"
        : "A_{ip} = \\frac{e^{\\hat{q}_i \\cdot \\hat{k}_p / \\sqrt{d}}}{\\sum_{p'=1}^{N} e^{\\hat{q}_i \\cdot \\hat{k}_{p'} / \\sqrt{d}}}, \\quad r_i \\leftarrow r_i + \\sum_p A_{ip} v_p";
    const projIntuition =
      cfg.proj_mode === "shared_w"
        ? " Using one shared matrix W (inspired by SCLIP in Alan's note) preserves a true metric distance (Wx · Ws) while cutting 69% of decoder params."
        : cfg.proj_mode === "none"
        ? " Dropping all projection matrices leaves pure parameter-free cosine similarity with only 1 learnable scale κ per layer."
        : " Separate W_q, W_k, W_v matrices break symmetry (dot product is no longer a distance measure), as noted in RATS-CATS.";
    const normIntuition =
      cfg.norm === "slots"
        ? "CATS Step (1)–(2): each point distributes unit mass across the 32 partlets (soft k-means assignment). Area-normalizing the M-step prevents large parts (tabletops) from drowning out small ones (handles); learnable κ (init 10) keeps softmax sharp across 32 slots. Verified +0.013 unlab mIoU over point-axis at identical capacity."
        : "Legacy RATS / Slot-DETR denominator normalizes across N points per partlet, giving an uncalibrated spatial footprint rather than competitive point assignment.";

    steps.push({
      nodeId: "xattn",
      indented: true,
      state: cfg.norm === "slots" || cfg.proj_mode !== "separate" ? "modified" : "unchanged",
      title:
        cfg.norm === "slots"
          ? `Slot-axis E-M competition (${cfg.proj_mode === "shared_w" ? "Shared W" : cfg.proj_mode === "none" ? "Weight-Free" : "Q, K, V"})`
          : `Point-axis cross-attention (${cfg.proj_mode === "shared_w" ? "Shared W" : cfg.proj_mode === "none" ? "Weight-Free" : "Q, K, V"})`,
      tex: `${projDesc}; \\quad ${normEq}`,
      shape:
        cfg.norm === "slots"
          ? "(N×768, 32×768) → S:(N×32)\n→ R : (32×768)"
          : "(32×768, N×768) → A:(32×N)\n→ R : (32×768)",
      intuition: normIntuition + projIntuition,
    });

    // Optional Slot FFN
    if (cfg.slot_ffn) {
      steps.push({
        nodeId: "slot_ffn",
        indented: true,
        state: "unchanged",
        title: "Partlet FFN",
        tex: "R \\leftarrow R + \\operatorname{MLP}_{4\\times}\\big(\\operatorname{LN}(R)\\big)",
        shape: "(32×768)→(32×3072)\n→ R : (32×768)",
        intuition:
          "Per-partlet nonlinear refinement after aggregating point evidence (4.72M / layer). Retained in full Slot-DETR/CATS variants; dropped in compact Shared-W sweeps to see if point-stream MLPs carry the nonlinearity instead.",
      });
    } else if (STATE.showGhosts) {
      steps.push({
        nodeId: "slot_ffn",
        indented: true,
        omitted: true,
        title: "Partlet FFN (removed)",
        tex: "\\text{skipped}",
        shape: "—",
        intuition: "Dropped in simplified CATS decoder (saves 4.72M / layer, shifting capacity to point features when Point MLP is enabled).",
      });
    }

    // Optional CATS Point Broadcast & Point MLP
    if (cfg.pt_update) {
      steps.push({
        nodeId: "pt_update",
        indented: true,
        state: "added",
        title: "Re-score assignment & broadcast to points (CATS Steps 3–4)",
        tex: "S' = \\operatorname{softmax}_{i}\\!\\big(\\kappa'\\,\\hat{q}(R^{(\\ell+1)})\\cdot\\hat{k}(X^{(\\ell)})\\big), \\quad X^{(\\ell+1)} = \\operatorname{LN}\\!\\big(X^{(\\ell)} + \\alpha\\, S' R^{(\\ell+1)}\\big)",
        shape: "(N×768, 32×768) → S':(N×32)\nS'·R → (N×768) + residual\n→ Xˡ⁺¹ : (N×768)",
        intuition:
          "Plain meaning: after updating each partlet R^(ℓ+1), re-assign every point p (matrix S') and nudge its feature vector x_p toward its assigned partlet center (weighted by learned scalar α, init 0.5). In Alan's note, this makes points of the same part more similar (non-local smoothing) so later layers segment sharper boundaries — unlike legacy Slot-DETR where X stays frozen.",
      });
      if (cfg.pt_mlp) {
        steps.push({
          nodeId: "pt_mlp",
          indented: true,
          state: "added",
          title: "Per-point residual MLP (2× expansion)",
          tex: "X^{(\\ell+1)} \\leftarrow X^{(\\ell+1)} + \\operatorname{MLP}_{2\\times}\\big(\\operatorname{LN}(X^{(\\ell+1)})\\big)",
          shape: "(N×768)→(N×1536)\n→ Xˡ⁺¹ : (N×768)",
          intuition:
            "Follows CATS Step (4): 'Apply MLP to updated patches, normalize, and repeat.' Essential once BiCo is removed — turning Linear+Shared-W from 0.752/0.539 (E6) into the Pareto winner 0.784/0.586 (E7) and pushing BiCo+CATS to best label-aware 0.600 (E2b).",
        });
      } else if (STATE.showGhosts) {
        steps.push({
          nodeId: "pt_mlp",
          indented: true,
          omitted: true,
          title: "Per-point residual MLP (removed)",
          tex: "\\text{skipped}",
          shape: "—",
          intuition: "Omitted (saves 2.36M / layer). Hurts sharply when BiCo is also removed (E6 drops −0.032 unlab vs. E7).",
        });
      }
    } else if (STATE.showGhosts) {
      steps.push({
        nodeId: "pt_update",
        indented: true,
        omitted: true,
        title: "Point broadcast & MLP (not used — static points)",
        tex: "X^{(\\ell+1)} = X^{(\\ell)}",
        shape: "X : (N×768) unchanged",
        intuition: "Legacy Slot-DETR never updates point features inside the decoder; only partlet tokens R evolve across layers.",
      });
    }

    // Output Heads
    if (cfg.direct_mask_head) {
      steps.push({
        nodeId: "mask_head",
        indented: false,
        state: "modified",
        title: "Direct cosine softmax mask head",
        tex: "M_{ip} = \\operatorname{softmax}_{i}\\!\\big(\\kappa_m\\, \\hat{r}_i \\cdot \\hat{x}_p\\big)",
        shape: "(32×768)·(768×N)\n→ M : (32×N)",
        intuition:
          "Matches Alan's question 'Can we use S directly?' with only 1 learnable scale κ_m and zero Q/K mask projections. Trained with per-point cross-entropy + 0.5× dustbin loss.",
      });
    } else if (cfg.mask_head === "softmax") {
      steps.push({
        nodeId: "mask_head",
        indented: false,
        state: "modified",
        title: "Projected slot-axis softmax mask head",
        tex: "M_{ip} = \\operatorname{softmax}_{i}\\!\\Big(\\frac{(W_m^q r_i)\\cdot(W_m^k x_p)}{\\sqrt{D}}\\Big)",
        shape: "(32×768)·(768×N)\n→ M : (32×N)",
        intuition:
          "Tests whether exclusive slot-axis competition should replace sigmoid masks at the final head too. Hurt sharply in E3 (−0.068 label-aware vs. Point Broadcast) because unused dustbin slots fight labeled part boundaries.",
      });
    } else {
      steps.push({
        nodeId: "mask_head",
        indented: false,
        state: "unchanged",
        title: "Projected sigmoid mask head",
        tex: "M_{ip} = \\sigma\\!\\Big(\\frac{(W_m^q r_i)\\cdot(W_m^k x_p)}{\\sqrt{D}}\\Big)",
        shape: "(32×768)·(768×N)\n→ M : (32×N)",
        intuition:
          "Independent per-slot mask probabilities trained with BCE + Dice + coverage + overlap penalties. Consistently outperforms exclusive softmax at the output head on 3D PartNet.",
      });
    }

    steps.push({
      nodeId: "projectors",
      indented: false,
      state: "unchanged",
      title: "Text alignment & global object projector",
      tex: "z_{\\text{part}} = \\operatorname{norm}(R), \\quad z_{\\text{cls}} = P_{\\text{global}}([\\bar{g} \\,\\|\\, \\bar{u}])",
      shape: "R → (32×768)\n[ḡ‖ū] → z_cls : (768)",
      intuition:
        "Aligns active partlet tokens with frozen MPNet text embeddings for open-vocabulary part naming (Hungarian match at eval) and global category prediction.",
    });

    return steps;
  }

  function setActiveLink(nodeId) {
    STATE.selectedBlock = nodeId;
    document.querySelectorAll("#arch-svg .svg-node").forEach((n) => {
      n.classList.toggle("active-link", n.dataset.node === nodeId);
      n.classList.toggle("selected", n.dataset.node === nodeId);
    });
    document.querySelectorAll("#algo-body .algo-step").forEach((r) => {
      r.classList.toggle("active-link", !r.classList.contains("is-omitted") && r.dataset.node === nodeId);
    });
  }

  function renderAlgorithmBlock(cfg, matched, p) {
    const titleEl = document.getElementById("algo-title");
    const dimsEl = document.getElementById("algo-dims");
    const bodyEl = document.getElementById("algo-body");
    if (!titleEl || !dimsEl || !bodyEl) return;

    const name = matched ? matched.label : "Custom Configuration";
    titleEl.textContent = `Algorithm 1 \u2014 Forward Pass: ${name}`;
    dimsEl.textContent = `${STATE.archScale.toUpperCase()} | K=32, D=768, L=${p.layers} | ${fmtM(p.total)} params`;

    const steps = buildAlgorithmSteps(cfg, p);
    let idx = 0;
    const htmlParts = [];
    steps.forEach((st) => {
      if (st.isLoop) {
        htmlParts.push(`<div class="algo-loop-row">${svgEsc(st.label)}</div>`);
        return;
      }
      const numLabel = st.omitted ? "\u2014" : String(++idx);
      const cls =
        "algo-step" +
        (st.indented ? " is-indented" : "") +
        (st.omitted ? " is-omitted" : "") +
        (!st.omitted && STATE.selectedBlock === st.nodeId ? " active-link" : "");
      const badge =
        st.omitted
          ? ""
          : st.state === "added"
          ? '<span class="tag tag-recommended">Added</span>'
          : st.state === "modified"
          ? '<span class="tag tag-modified">Modified</span>'
          : "";
      htmlParts.push(`
        <div class="${cls}" data-node="${st.nodeId}">
          <div class="algo-num">${numLabel}</div>
          <div class="algo-op">
            <div class="algo-op-title">${svgEsc(st.title)} ${badge}</div>
            <div class="algo-eq" data-algo-tex="${svgEsc(st.tex)}"></div>
          </div>
          <div class="algo-shape">${svgEsc(st.shape).replace(/\n/g, "<br/>")}</div>
          <div class="algo-intuition">${svgEsc(st.intuition)}</div>
        </div>`);
    });
    bodyEl.innerHTML = htmlParts.join("");

    bodyEl.querySelectorAll(".algo-eq").forEach((el) => {
      renderMath(el, el.getAttribute("data-algo-tex"));
    });

    bodyEl.querySelectorAll(".algo-step:not(.is-omitted)").forEach((row) => {
      row.addEventListener("mouseenter", () => setActiveLink(row.dataset.node));
      row.addEventListener("click", () => setActiveLink(row.dataset.node));
    });
  }

  function renderArchGraph() {
    const cfg = STATE.archCfg;
    const p = computeExactParams(cfg, STATE.archScale);
    const matched = matchVariant(cfg);
    const ptsLabel = STATE.archScale === "100k" ? "100K pts" : "10K pts";
    const Du = STATE.archScale === "100k" ? "1386" : "768";
    const baseLabel = STATE.archScale === "100k" ? "vs. 100K 7L Ref" : "vs. 10K Base";

    renderNotationBar(STATE.archScale);

    // Match strip
    const titleEl = document.getElementById("arch-match-title");
    const metEl = document.getElementById("arch-match-metrics");
    if (matched) {
      let badge = '<span class="tag tag-neutral">Tested run</span>';
      if (matched.recommended) badge = '<span class="tag tag-recommended">Recommended</span>';
      else if (matched.status === "running") badge = '<span class="tag tag-running">Running on Slurm</span>';
      titleEl.innerHTML = `${badge}<span>${svgEsc(matched.label)}</span><span class="mono" style="font-size:11.5px;color:var(--ink-3);">${svgEsc(matched.run_name)}</span>`;
      const parts = [
        `<span>Params <strong>${fmtM(p.total)}</strong> (${fmtDeltaPct(p.deltaPct)} ${baseLabel})</span>`,
      ];
      if (STATE.archScale === "10k" && matched.status === "completed" && matched.auto_k) {
        parts.push(
          `<span>Unlab <strong>${fmtScore(matched.auto_k.unlabeled)}</strong></span>`,
          `<span>Label <strong>${fmtScore(matched.auto_k.label_aware)}</strong></span>`,
          `<span>Relax <strong>${fmtScore(matched.auto_k.label_relaxed)}</strong></span>`
        );
        if (matched.latency) {
          parts.push(
            `<span>Infer <strong>${matched.latency.mean_ms.toFixed(1)} ms</strong></span>`,
            `<span>VRAM <strong>${matched.latency.peak_vram_mb.toFixed(0)} MB</strong></span>`
          );
        }
      } else if (STATE.archScale === "10k" && matched.running_info) {
        parts.push(`<span>${svgEsc(matched.running_info.progress)}</span>`);
      }
      metEl.innerHTML = parts.join("");
    } else {
      titleEl.innerHTML = `<span class="tag tag-modified">Custom combination</span><span>Untested graph configuration (${STATE.archScale.toUpperCase()})</span>`;
      metEl.innerHTML =
        `<span>Total <strong>${fmtM(p.total)}</strong> (${fmtDeltaPct(p.deltaPct)} ${baseLabel})</span>` +
        `<span>Fuser ${fmtM(p.fuser)}</span>` +
        `<span>Decoder ${fmtM(p.slot)}</span>` +
        `<span>Proj ${fmtM(p.projectors)}</span>`;
    }

    const fmtK = (n) => (n >= 1e6 ? fmtM(n) : n >= 1000 ? (n / 1000).toFixed(1) + "K" : n + "");

    // Build Shape-Annotated SVG (viewBox 0 0 1160 448)
    const svg = document.getElementById("arch-svg");
    const defs = `
      <defs>
        <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1.5 L8.5,5 L0,8.5 z" fill="#475569" />
        </marker>
        <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1.5 L8.5,5 L0,8.5 z" fill="#1e4d8c" />
        </marker>
        <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1.5 L8.5,5 L0,8.5 z" fill="#059669" />
        </marker>
      </defs>`;

    const nodeSvg = (id, x, y, w, h, title, shapeLine, paramLine, state) => {
      const st = stateStyle(state);
      const sel = STATE.selectedBlock === id ? " selected active-link" : "";
      return `
        <g class="svg-node${sel}" data-node="${id}">
          <rect class="node-box" x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${st.fill}" stroke="${st.stroke}" stroke-width="1.3" />
          <text x="${x + w / 2}" y="${y + 21}" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="11.2" font-weight="600" fill="${st.text}">${svgEsc(title)}</text>
          <text x="${x + w / 2}" y="${y + 39}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${st.sub}">${svgEsc(shapeLine)}</text>
          ${paramLine ? `<text x="${x + w / 2}" y="${y + 55}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.2" fill="${st.sub}" opacity="0.88">${svgEsc(paramLine)}</text>` : ""}
        </g>`;
    };

    const ghostSvg = (x, y, w, h, label) => {
      if (!STATE.showGhosts) return "";
      return `
        <g class="svg-ghost" opacity="0.42">
          <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="#f8fafc" stroke="rgba(15,23,42,0.45)" stroke-width="1.1" stroke-dasharray="4 3" />
          <text x="${x + w / 2}" y="${y + h / 2 - 4}" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="10" fill="#475569">${svgEsc(label)}</text>
          <text x="${x + w / 2}" y="${y + h / 2 + 11}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="8.8" fill="#64748b">omitted</text>
        </g>`;
    };

    const wire = (d, color, width, dash, marker) =>
      `<path d="${d}" fill="none" stroke="${color || "#475569"}" stroke-width="${width || 1.5}" ${dash ? `stroke-dasharray="${dash}"` : ""} ${marker ? `marker-end="url(#${marker})"` : ""} />`;

    const pill = (cx, cy, text, bg, fg, w) => {
      const pw = w || Math.max(46, text.length * 6.2 + 12);
      return `<rect x="${cx - pw / 2}" y="${cy - 9}" width="${pw}" height="18" rx="4" fill="${bg}" stroke="rgba(15,23,42,0.08)" stroke-width="0.6" />` +
        `<text x="${cx}" y="${cy + 3.5}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="${fg}">${svgEsc(text)}</text>`;
    };

    const els = [];

    // Stream lane headers
    els.push(`<text x="314" y="24" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#475569" font-weight="500">POINT STREAM   X : (N × 768)</text>`);
    els.push(`<text x="314" y="428" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#475569" font-weight="500">PARTLET STREAM   R : (32 × 768)</text>`);

    // Column 1: Input & Frozen Encoders
    els.push(`<rect x="18" y="34" width="96" height="96" rx="8" fill="#ffffff" stroke="rgba(15,23,42,0.12)" />`);
    els.push(`<image href="assets/renders/Chair_39931_input_raw.png" x="21" y="37" width="90" height="90" preserveAspectRatio="xMidYMid meet" />`);
    els.push(`<text x="66" y="145" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#475569">P : (${ptsLabel}, 3)</text>`);
    els.push(nodeSvg("encoders", 10, 162, 114, 68, "Frozen Encoders", `G:(N×448) U:(N×${Du})`, "no gradients", "frozen"));

    // 16-NN Graph chip (ONLY when BiCo)
    if (cfg.fusion === "bico") {
      els.push(`<g class="svg-node" data-node="fusion"><rect class="node-box" x="14" y="254" width="106" height="36" rx="6" fill="#eef4fb" stroke="#1e4d8c" stroke-width="1.2" /><text x="67" y="270" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" font-weight="500" fill="#1e4d8c">16-NN Graph</text><text x="67" y="283" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="8.8" fill="#3b5f96">N_16(P) : (N×16)</text></g>`);
      els.push(wire("M120,272 L139,272 L139,144 L154,144", "#1e4d8c", 1.4, null, "arr-blue"));
    } else if (STATE.showGhosts) {
      els.push(ghostSvg(14, 254, 106, 36, "16-NN Graph"));
    }

    // Wire Encoders -> Fusion
    els.push(wire("M124,196 L133,196 L133,116 L154,116", "#475569", 1.5, null, "arr-ink"));

    // Column 2: Fusion & Partlet Init
    const fusTitle = cfg.fusion === "linear" ? "Linear Fusion" : "BiCoAttn (16-NN)";
    const fusShape = cfg.fusion === "linear" ? "[G‖U] → X⁰:(N×768)" : "(G,U,NN) → X⁰:(N×768)";
    els.push(nodeSvg("fusion", 156, 86, 134, 72, fusTitle, fusShape, fmtM(p.fuser), cfg.fusion === "linear" ? "modified" : "unchanged"));

    if (cfg.slot_init === "learned") {
      els.push(nodeSvg("slot_init", 156, 282, 134, 70, "Learned Partlets", "R⁰ : (32 × 768)", fmtK(p.parts.slotInit), "unchanged"));
    } else {
      els.push(nodeSvg("slot_init", 156, 282, 134, 70, "3D FPS Voronoi", "P,X⁰ → R⁰:(32×768)", "0 params", "modified"));
      els.push(wire("M223,158 L223,278", "#1e4d8c", 1.5, "4 3", "arr-blue"));
      els.push(pill(223, 218, "P, X⁰", "#eef4fb", "#1e4d8c", 54));
    }

    // Column 3: Decoder Stack container
    els.push(`<rect x="314" y="38" width="510" height="366" rx="10" fill="#f8fafc" stroke="rgba(15,23,42,0.12)" stroke-width="1.2" />`);
    els.push(`<text x="330" y="59" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600" fill="#334155">Decoder Stack (${p.layers} layers)</text>`);
    els.push(`<text x="808" y="59" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10.2" fill="#64748b">${fmtM(p.slot)} total</text>`);

    // Entrance wires into Decoder with explicit shapes
    els.push(wire("M290,122 L314,122", "#475569", 1.6, null, "arr-ink"));
    els.push(pill(302, 99, "X⁰", "#ffffff", "#334155", 26));
    els.push(wire("M290,317 L314,317", "#475569", 1.6, null, "arr-ink"));
    els.push(pill(302, 294, "R⁰", "#ffffff", "#334155", 26));

    // Bottom Partlet Highway — dynamically pack active nodes
    const botItems = [];
    if (cfg.slot_sa) {
      botItems.push({ id: "slot_sa", title: "Slot Self-Attn", l1: "R:(32×768)→(32×768)", l2: fmtK(p.parts.slotSaL) + "/L", state: "unchanged", w: 132 });
    }
    const xTitle =
      cfg.norm === "slots"
        ? `Slot-Axis E-M (${cfg.proj_mode === "shared_w" ? "Shared W" : cfg.proj_mode === "none" ? "Cosine" : "Q,K,V"})`
        : `Point-Axis Attn (${cfg.proj_mode === "shared_w" ? "Shared W" : cfg.proj_mode === "none" ? "Cosine" : "Q,K,V"})`;
    const xShape = cfg.norm === "slots" ? "S:(N×32) → R:(32×768)" : "A:(32×N) → R:(32×768)";
    botItems.push({
      id: "xattn",
      title: xTitle,
      l1: xShape,
      l2: fmtK(p.parts.xattnL) + "/L",
      state: cfg.norm === "slots" || cfg.proj_mode !== "separate" ? "modified" : "unchanged",
      w: !cfg.slot_sa && !cfg.slot_ffn ? 236 : 168,
    });
    if (cfg.slot_ffn) {
      botItems.push({ id: "slot_ffn", title: "Slot FFN", l1: "768→3072→768", l2: fmtK(p.parts.slotFfnL) + "/L", state: "unchanged", w: 122 });
    }

    const botLeft = 330;
    const botRight = 808;
    const botAvail = botRight - botLeft;
    const sumW = botItems.reduce((s, it) => s + it.w, 0);
    const botGap = botItems.length > 1 ? Math.min(28, (botAvail - sumW) / (botItems.length + 1)) : 0;
    const totalUsed = sumW + botGap * (botItems.length - 1);
    let curX = botLeft + (botAvail - totalUsed) / 2;

    const botPositions = {};
    botItems.forEach((it, idx) => {
      const bx = Math.round(curX);
      const by = 282;
      botPositions[it.id] = { x: bx, y: by, w: it.w, h: 70, cx: bx + it.w / 2 };
      if (idx === 0) {
        els.push(wire(`M314,317 L${bx - 3},317`, "#475569", 1.5, null, "arr-ink"));
      } else {
        const prev = botPositions[botItems[idx - 1].id];
        els.push(wire(`M${prev.x + prev.w},317 L${bx - 3},317`, "#475569", 1.5, null, "arr-ink"));
      }
      els.push(nodeSvg(it.id, bx, by, it.w, 70, it.title, it.l1, it.l2, it.state));
      curX += it.w + botGap;
    });
    const lastBot = botPositions[botItems[botItems.length - 1].id];
    els.push(wire(`M${lastBot.x + lastBot.w},317 L824,317`, "#475569", 1.5, null, "arr-ink"));

    if (!cfg.slot_sa) els.push(ghostSvg(330, 282, 96, 70, "Slot SA"));
    if (!cfg.slot_ffn) els.push(ghostSvg(712, 282, 96, 70, "Slot FFN"));

    // Downward tap wire from Point Stream X^l -> Cross-Attn
    const xPos = botPositions.xattn;
    const tapX = xPos.cx;
    els.push(`<circle cx="${tapX}" cy="122" r="3.5" fill="#1e4d8c" />`);
    els.push(wire(`M${tapX},122 L${tapX},${xPos.y - 3}`, "#1e4d8c", 1.5, null, "arr-blue"));
    els.push(pill(tapX, 206, "Xˡ (N×768)", "#eef4fb", "#1e4d8c", 74));

    // Top Point Stream Highway — Static OR CATS feedback!
    if (!cfg.pt_update) {
      els.push(wire("M314,122 L824,122", "#475569", 1.6, null, "arr-ink"));
      els.push(pill(604, 122, "Xˡ⁺¹ = Xˡ : (N×768) unchanged", "#ffffff", "#64748b", 196));
      if (STATE.showGhosts) {
        els.push(ghostSvg(510, 146, 132, 46, "Broadcast"));
        els.push(ghostSvg(654, 146, 132, 46, "2× Point MLP"));
      }
    } else {
      const feedSrcX = Math.min(lastBot.x + lastBot.w - 18, 760);
      if (!cfg.pt_mlp) {
        const bx = 548;
        const bw = 212;
        els.push(wire(`M314,122 L${bx - 3},122`, "#475569", 1.5, null, "arr-ink"));
        els.push(nodeSvg("pt_update", bx, 86, bw, 72, "Partlet → Point Broadcast", "S'(N×32)×R → X:(N×768)", fmtK(p.parts.ptUpdL) + "/L", "added"));
        els.push(wire(`M${bx + bw},122 L824,122`, "#059669", 1.6, null, "arr-green"));
        els.push(`<circle cx="${feedSrcX}" cy="317" r="3.5" fill="#059669" />`);
        const entryX = bx + bw / 2;
        els.push(wire(`M${feedSrcX},317 L${feedSrcX},216 L${entryX},216 L${entryX},161`, "#059669", 1.5, null, "arr-green"));
        els.push(pill((feedSrcX + entryX) / 2, 216, "Rˡ⁺¹ (32×768)", "#ecfdf5", "#047857", 92));
        if (STATE.showGhosts) els.push(ghostSvg(684, 168, 118, 40, "2× Point MLP"));
      } else {
        const bx = 468;
        const bw = 166;
        const mx = 662;
        const mw = 144;
        els.push(wire(`M314,122 L${bx - 3},122`, "#475569", 1.5, null, "arr-ink"));
        els.push(nodeSvg("pt_update", bx, 86, bw, 72, "Partlet → Point", "S'(N×32)×R → (N×768)", fmtK(p.parts.ptUpdL) + "/L", "added"));
        els.push(wire(`M${bx + bw},122 L${mx - 3},122`, "#059669", 1.5, null, "arr-green"));
        els.push(nodeSvg("pt_mlp", mx, 86, mw, 72, "2× Point MLP", "(N×768)→1536→768", fmtK(p.parts.ptMlpL) + "/L", "added"));
        els.push(wire(`M${mx + mw},122 L824,122`, "#059669", 1.6, null, "arr-green"));
        const entryX = bx + bw / 2;
        const srcX = Math.max(feedSrcX, bx + 20);
        els.push(`<circle cx="${srcX}" cy="317" r="3.5" fill="#059669" />`);
        els.push(wire(`M${srcX},317 L${srcX},216 L${entryX},216 L${entryX},161`, "#059669", 1.5, null, "arr-green"));
        els.push(pill((srcX + entryX) / 2, 216, "Rˡ⁺¹ (32×768)", "#ecfdf5", "#047857", 92));
      }
    }

    // Loop back arrow inside decoder bottom
    els.push(`<path d="M780,378 L360,378" fill="none" stroke="rgba(15,23,42,0.22)" stroke-width="1" stroke-dasharray="3 3" marker-end="url(#arr-ink)" />`);
    els.push(`<text x="570" y="393" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#64748b">repeat ${p.layers} layers end-to-end</text>`);

    // Column 4: Output Heads
    els.push(wire("M824,122 L852,122", "#475569", 1.6, null, "arr-ink"));
    els.push(wire("M824,317 L852,317", "#475569", 1.6, null, "arr-ink"));
    els.push(wire("M838,317 L838,142 L852,142", "#475569", 1.3, null, "arr-ink"));

    const mTitle = cfg.direct_mask_head ? "Direct Cosine Head" : cfg.mask_head === "softmax" ? "Softmax Head (Proj.)" : "Sigmoid Mask Head";
    const mShape = "R·Xᵀ → M:(32×N)";
    const mParam = cfg.direct_mask_head ? "1 scalar" : fmtM(p.parts.maskHead);
    els.push(nodeSvg("mask_head", 856, 86, 146, 72, mTitle, mShape, mParam, cfg.direct_mask_head || cfg.mask_head === "softmax" ? "modified" : "unchanged"));
    els.push(nodeSvg("projectors", 856, 282, 146, 70, "Text & Global Proj.", "R→(32×768), z_cls:(768)", fmtM(p.projectors), "unchanged"));

    // Column 5: Part Output thumbnail
    const outThumb =
      matched && matched.status === "completed"
        ? `assets/renders/Chair_39931_${matched.run_name}.png`
        : "assets/renders/Chair_39931_gt.png";
    const outCap = matched
      ? matched.status === "completed"
        ? matched.short_label
        : "Training (GT shown)"
      : "Untested (GT shown)";
    els.push(wire("M1002,122 L1030,122", "#475569", 1.5, null, "arr-ink"));
    els.push(pill(1016, 100, "M", "#ffffff", "#334155", 20));
    els.push(wire("M1002,317 L1018,317 L1018,176 L1030,176", "#475569", 1.3, null, "arr-ink"));
    els.push(`<rect x="1034" y="76" width="110" height="110" rx="8" fill="#ffffff" stroke="${matched && matched.recommended ? "#059669" : "rgba(15,23,42,0.12)"}" stroke-width="${matched && matched.recommended ? "1.6" : "1"}" />`);
    els.push(`<image href="${outThumb}" x="1037" y="79" width="104" height="104" preserveAspectRatio="xMidYMid meet" />`);
    els.push(`<text x="1089" y="203" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="10.5" font-weight="500" fill="#334155">Chair 39931</text>`);
    els.push(`<text x="1089" y="217" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#64748b">${svgEsc(outCap)}</text>`);

    svg.innerHTML = defs + els.join("");

    // Bidirectional highlight + live KaTeX equation popover on SVG nodes
    const stepByNode = {
      encoders: {
        state: "frozen",
        title: `Frozen Feature Encoders (PartField + ${STATE.archScale === "100k" ? "Utonia" : "DINOv2"})`,
        tex: "G = f_{\\mathrm{PF}}(P),\\quad U = f_{\\mathrm{sem}}(P)\\quad (\\text{frozen, no grad})",
        shape: `P:(N×3) → G:(N×448), U:(N×${Du})`,
        intuition: `Pre-extracted geometric (PartField) and semantic (${STATE.archScale === "100k" ? "Utonia" : "DINOv2"}) features kept frozen during all ablations.`,
      },
    };
    buildAlgorithmSteps(cfg, p).forEach((st) => {
      if (!st.isLoop && !st.omitted && st.nodeId) {
        stepByNode[st.nodeId] = st;
      }
    });

    svg.querySelectorAll(".svg-node").forEach((g) => {
      const nid = g.dataset.node;
      g.addEventListener("mouseenter", (ev) => {
        setActiveLink(nid);
        showMathPopover(stepByNode[nid], ev.clientX, ev.clientY);
      });
      g.addEventListener("mousemove", (ev) => {
        const pop = document.getElementById("math-popover");
        if (pop && pop.classList.contains("visible")) {
          positionMathPopover(pop, ev.clientX, ev.clientY);
        }
      });
      g.addEventListener("mouseleave", hideMathPopover);
      g.addEventListener("click", () => {
        setActiveLink(nid);
        const row = document.querySelector(`#algo-body .algo-step[data-node="${nid}"]`);
        if (row) {
          row.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    });

    // Live Algorithm 1 block (pseudocode + KaTeX + shapes + intuition)
    renderAlgorithmBlock(cfg, matched, p);

    // 2-column structural delta summary
    const summary = buildDynamicSummary(cfg, matched, p);
    document.getElementById("delta-removed").innerHTML = summary.removed
      .map((s) => `<li>${svgEsc(s)}</li>`)
      .join("");
    document.getElementById("delta-added").innerHTML = summary.added
      .map((s) => `<li>${svgEsc(s)}</li>`)
      .join("");
  }

  /* ---------------- TAB 2: RESULTS ---------------- */
  function initGallery() {
    if (!STATE.manifest || !STATE.manifest.objects) return;
    const objTabs = document.getElementById("gallery-object-tabs");
    objTabs.innerHTML = "";
    STATE.manifest.objects.forEach((obj) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn" + (obj.key === STATE.galleryObjKey ? " active" : "");
      btn.textContent = obj.category + " " + obj.object_id;
      btn.addEventListener("click", () => {
        STATE.galleryObjKey = obj.key;
        objTabs.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderGallery();
      });
      objTabs.appendChild(btn);
    });

    const presetBtns = document.getElementById("gallery-preset-btns");
    presetBtns.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = btn.dataset.preset;
        STATE.galleryPreset = p;
        presetBtns.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (p === "all") {
          STATE.galleryRuns = new Set(STATE.manifest.runs);
        } else {
          STATE.galleryRuns = new Set(PRESETS[p]);
        }
        syncGalleryCheckboxes();
        renderGallery();
      });
    });

    const checks = document.getElementById("gallery-variant-checks");
    checks.innerHTML = "";
    STATE.manifest.runs.forEach((run) => {
      const v = variantByRun(run);
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = run;
      cb.checked = STATE.galleryRuns.has(run);
      cb.addEventListener("change", () => {
        if (cb.checked) STATE.galleryRuns.add(run);
        else if (STATE.galleryRuns.size > 1) STATE.galleryRuns.delete(run);
        else cb.checked = true;
        presetBtns.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
        renderGallery();
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(v.short_label));
      checks.appendChild(lbl);
    });

    renderGallery();
  }

  function syncGalleryCheckboxes() {
    document.querySelectorAll("#gallery-variant-checks input[type=checkbox]").forEach((cb) => {
      cb.checked = STATE.galleryRuns.has(cb.value);
    });
  }

  function renderGallery() {
    const obj =
      STATE.manifest.objects.find((o) => o.key === STATE.galleryObjKey) ||
      STATE.manifest.objects[0];
    const legend = document.getElementById("gallery-legend");
    legend.innerHTML =
      `<strong style="color:var(--ink);font-size:12.5px;">GT Parts (${obj.num_gt_parts}):</strong>` +
      obj.gt_legend
        .map(
          (g) =>
            `<span class="swatch-pill"><span class="swatch-dot" style="background:${g.hex};"></span>${g.name.replace(/_/g, " ")}</span>`
        )
        .join("");

    const grid = document.getElementById("gallery-grid");
    const gtCard = `
      <div class="render-card is-gt">
        <div class="render-img-wrap">
          <img src="assets/renders/${obj.gt_file}" alt="${obj.category} ${obj.object_id} Ground Truth" loading="lazy" />
        </div>
        <div class="render-meta">
          <div class="render-title">Ground Truth (${obj.category})</div>
          <div class="render-scores">
            <span>#${obj.object_id}</span>
            <span>${obj.num_gt_parts} parts</span>
            <span>10K pts</span>
          </div>
        </div>
      </div>`;

    const predCards = STATE.manifest.runs
      .filter((r) => STATE.galleryRuns.has(r))
      .map((run) => {
        const v = variantByRun(run);
        const info = obj.variants[run];
        const cls = v.recommended ? " is-rec" : "";
        const predNames = (info.legend || [])
          .map((item) => String(item.label || "").replace(/_/g, " "))
          .filter(Boolean)
          .join(", ");
        const titleAttr = predNames
          ? ` title="Predicted parts: ${predNames.replace(/"/g, "&quot;")}"`
          : "";
        return `
          <div class="render-card${cls}"${titleAttr}>
            <div class="render-img-wrap">
              <img src="assets/renders/${info.file}" alt="${obj.category} ${obj.object_id} ${v.label}" loading="lazy" />
            </div>
            <div class="render-meta">
              <div class="render-title">${v.label}</div>
              <div class="render-scores">
                <span>U ${info.miou_unlabeled.toFixed(3)}</span>
                <span>L ${info.miou_label_aware.toFixed(3)}</span>
                <span>${info.num_parts}p</span>
                <span>${fmtM(v.params_total)}</span>
              </div>
            </div>
          </div>`;
      })
      .join("");

    grid.innerHTML = gtCard + predCards;
  }

  /* Interactive SVG Pareto Chart (straight lines, square marks, isolated points) */
  function renderParetoChart() {
    const svg = document.getElementById("pareto-chart");
    if (!svg || !STATE.results) return;
    const W = 920;
    const H = 360;
    const M = { top: 24, right: 32, bottom: 52, left: 64 };
    const iw = W - M.left - M.right;
    const ih = H - M.top - M.bottom;

    const completed = STATE.results.variants.filter((v) => v.status === "completed");
    const metric = STATE.chartMetric;
    const evalMode = STATE.chartEval;
    const baseVal = variantByRun("e0_baseline_bico_detr")[evalMode][metric];
    const outlier = completed.find((v) => v.run_name === "e4_bico_cats_fps_init");
    const plotted = STATE.includeOutlier
      ? completed
      : completed.filter((v) => v.run_name !== "e4_bico_cats_fps_init");

    const ys = plotted.map((v) => v[evalMode][metric]);
    const xMin = 0;
    const xMax = 50;
    const yMinRaw = Math.min(...ys);
    const yMaxRaw = Math.max(...ys);
    const yMin = Math.max(0, Math.floor((yMinRaw - 0.04) * 20) / 20);
    const yMax = Math.min(1, Math.ceil((yMaxRaw + 0.03) * 20) / 20);

    const sx = (x) => M.left + ((x - xMin) / (xMax - xMin)) * iw;
    const sy = (y) => M.top + (1 - (y - yMin) / (yMax - yMin)) * ih;

    // Compute upper-left Pareto frontier (lower params, higher mIoU)
    const sorted = [...plotted].sort((a, b) => a.params_total - b.params_total);
    const frontier = [];
    let bestSoFar = -1;
    sorted.forEach((v) => {
      const val = v[evalMode][metric];
      if (val > bestSoFar) {
        bestSoFar = val;
        frontier.push(v);
      }
    });

    const parts = [];
    // Grid lines
    const ySteps = 5;
    for (let i = 0; i <= ySteps; i++) {
      const yv = yMin + (i / ySteps) * (yMax - yMin);
      const yp = sy(yv);
      parts.push(`<line x1="${M.left}" y1="${yp}" x2="${W - M.right}" y2="${yp}" stroke="rgba(15,23,42,0.08)" />`);
      parts.push(`<text x="${M.left - 10}" y="${yp + 4}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="11" fill="#64748b">${yv.toFixed(2)}</text>`);
    }
    [0, 10, 20, 30, 40, 50].forEach((xv) => {
      const xp = sx(xv);
      parts.push(`<line x1="${xp}" y1="${M.top}" x2="${xp}" y2="${H - M.bottom}" stroke="rgba(15,23,42,0.05)" />`);
      parts.push(`<text x="${xp}" y="${H - M.bottom + 18}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11" fill="#64748b">${xv}M</text>`);
    });

    // Axes
    parts.push(`<line x1="${M.left}" y1="${H - M.bottom}" x2="${W - M.right}" y2="${H - M.bottom}" stroke="#0f172a" stroke-width="1" />`);
    parts.push(`<line x1="${M.left}" y1="${M.top}" x2="${M.left}" y2="${H - M.bottom}" stroke="#0f172a" stroke-width="1" />`);

    // Baseline horizontal rule
    const by = sy(baseVal);
    parts.push(`<line x1="${M.left}" y1="${by}" x2="${W - M.right}" y2="${by}" stroke="#64748b" stroke-width="1" stroke-dasharray="4 4" />`);
    parts.push(`<text x="${W - M.right - 4}" y="${by - 6}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748b">Baseline ${baseVal.toFixed(3)}</text>`);

    // Frontier straight polyline
    if (frontier.length > 1) {
      const pts = frontier.map((v) => `${sx(v.params_total / 1e6)},${sy(v[evalMode][metric])}`).join(" ");
      parts.push(`<polyline points="${pts}" fill="none" stroke="#1e4d8c" stroke-width="1.6" />`);
    }

    // Labels for key points (manual small offsets to prevent collisions)
    const offsets = {
      e0_baseline_bico_detr: [-8, 13, "end"],
      e1_bico_cats_slotnorm: [-8, -9, "end"],
      e2a_bico_cats_ptupd: [9, 4, "start"],
      e2b_bico_cats_ptupd_mlp: [-6, -9, "end"],
      e3_bico_cats_softmax_head: [-8, 14, "end"],
      e4_bico_cats_fps_init: [-8, -8, "end"],
      e5_bico_cats_sharedW: [8, 14, "start"],
      e6_linear_cats_sharedW: [8, 4, "start"],
      e7_linear_cats_sharedW_mlp: [8, -8, "start"],
      e8_linear_cats_weightfree: [8, 4, "start"],
    };

    plotted.forEach((v) => {
      const x = sx(v.params_total / 1e6);
      const y = sy(v[evalMode][metric]);
      const isRec = Boolean(v.recommended);
      const isBase = v.run_name === "e0_baseline_bico_detr";
      const fill = isRec ? "#059669" : isBase ? "#0f172a" : "#1e4d8c";
      const sz = isRec ? 11 : 9;
      const half = sz / 2;
      const off = offsets[v.run_name] || [8, -6, "start"];
      parts.push(
        `<g class="chart-pt" data-run="${v.run_name}" style="cursor:pointer;">` +
          `<rect x="${x - half}" y="${y - half}" width="${sz}" height="${sz}" fill="${fill}" stroke="#ffffff" stroke-width="1.5" />` +
          `<text x="${x + off[0]}" y="${y + off[1]}" text-anchor="${off[2]}" font-family="IBM Plex Sans, sans-serif" font-size="11" fill="${isRec ? "#047857" : "#334155"}" font-weight="${isRec ? "600" : "400"}">${v.short_label}</text>` +
          `</g>`
      );
    });

    if (!STATE.includeOutlier && outlier) {
      const oScore = outlier[evalMode][metric];
      parts.push(
        `<text x="${M.left + 8}" y="${H - M.bottom - 10}" text-anchor="start" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748b">FPS Init (${fmtM(outlier.params_total)}, ${oScore.toFixed(3)}) below zoomed scale</text>`
      );
    }

    // Axis titles
    const metricTitle =
      metric === "unlabeled"
        ? "Unlabeled mIoU"
        : metric === "label_aware"
        ? "Label-Aware mIoU"
        : "Relaxed mIoU";
    parts.push(`<text x="${M.left + iw / 2}" y="${H - 12}" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="12" fill="#475569">Total parameters at 10K (millions) &rarr; lower is smaller</text>`);
    parts.push(`<text transform="translate(18, ${M.top + ih / 2}) rotate(-90)" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="12" fill="#475569">${metricTitle} (${evalMode === "auto_k" ? "Auto-K" : "Oracle-K"}) &uarr;</text>`);

    svg.innerHTML = parts.join("");

    const tooltip = document.getElementById("chart-tooltip");
    svg.querySelectorAll(".chart-pt").forEach((g) => {
      g.addEventListener("mouseenter", (ev) => {
        const v = variantByRun(g.dataset.run);
        const m = v[evalMode];
        tooltip.innerHTML =
          `<strong>${v.label}</strong><br/>` +
          `Params: ${fmtM(v.params_total)} (${fmtDeltaPct(v.delta_params_pct)})<br/>` +
          `Unlab: ${fmtScore(m.unlabeled)} &nbsp; Label: ${fmtScore(m.label_aware)} &nbsp; Relax: ${fmtScore(m.label_relaxed)}` +
          (v.latency ? `<br/>Latency: ${v.latency.mean_ms.toFixed(1)} ms` : "");
        tooltip.classList.add("visible");
        moveTooltip(ev);
      });
      g.addEventListener("mousemove", moveTooltip);
      g.addEventListener("mouseleave", () => tooltip.classList.remove("visible"));
      g.addEventListener("click", () => {
        loadVariantIntoSwitchboard(g.dataset.run);
        setTab("architecture", true);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  function moveTooltip(ev) {
    const tooltip = document.getElementById("chart-tooltip");
    tooltip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 270) + "px";
    tooltip.style.top = ev.clientY - 12 + "px";
  }

  /* Results table */
  function topTwo(vals) {
    const uniq = [...new Set(vals.filter((x) => typeof x === "number"))].sort((a, b) => b - a);
    return { best: uniq[0], second: uniq[1] };
  }

  function renderResultsTable() {
    const tbody = document.getElementById("results-tbody");
    const evalMode = STATE.tableEval;
    const done = STATE.results.variants.filter((v) => v.status === "completed");
    const unlabRank = topTwo(done.map((v) => v[evalMode].unlabeled));
    const labelRank = topTwo(done.map((v) => v[evalMode].label_aware));
    const relaxRank = topTwo(done.map((v) => v[evalMode].label_relaxed));

    const scoreCell = (val, rank) => {
      if (typeof val !== "number") return '<td class="num">&mdash;</td>';
      const cls = val === rank.best ? "cell-best" : val === rank.second ? "cell-second" : "";
      return `<td class="num"><span class="${cls}">${val.toFixed(3)}</span></td>`;
    };

    const hw = STATE.results.latency_hardware;
    if (hw) {
      document.getElementById("latency-hw-note").textContent =
        `${hw.gpu_name} (${hw.dtype}, batch ${hw.batch_size}, ${hw.timed_objects} timed)`;
    }

    tbody.innerHTML = STATE.results.variants
      .map((v) => {
        const trCls = v.recommended ? "row-rec" : v.status === "running" ? "row-running" : "";
        const dCls =
          v.delta_params_pct < 0 ? "delta-pos" : v.delta_params_pct > 0 ? "delta-neg" : "";
        const scores = v[evalMode];
        const statusTag = v.recommended
          ? '<span class="tag tag-recommended">Recommended</span>'
          : v.status === "running"
          ? `<span class="tag tag-running">${v.running_info ? v.running_info.progress : "Running"}</span>`
          : '<span class="tag tag-neutral">Done</span>';
        const inferMs = v.latency ? v.latency.mean_ms.toFixed(1) : "\u2014";
        const vramMb = v.latency ? v.latency.peak_vram_mb.toFixed(0) : "\u2014";
        return `
          <tr class="${trCls}" data-run="${v.run_name}" style="cursor:pointer;">
            <td>${v.label}<span class="run-sub">${v.run_name}</span></td>
            <td class="num">${fmtM(v.params_total)}</td>
            <td class="num ${dCls}">${fmtDeltaPct(v.delta_params_pct)}</td>
            ${scoreCell(scores ? scores.unlabeled : null, unlabRank)}
            ${scoreCell(scores ? scores.label_aware : null, labelRank)}
            ${scoreCell(scores ? scores.label_relaxed : null, relaxRank)}
            <td class="num">${inferMs}</td>
            <td class="num">${vramMb}</td>
            <td>${statusTag}</td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        loadVariantIntoSwitchboard(tr.dataset.run);
        setTab("architecture", true);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  function renderReferenceTable() {
    const tbody = document.getElementById("reference-tbody");
    if (!tbody || !STATE.results.reference_models) return;
    const evalMode = STATE.tableEval;
    const rows = [];
    STATE.results.reference_models.forEach((m) => {
      rows.push({
        label: m.label,
        sub: m.source,
        regime: m.regime,
        backbone: m.backbone,
        params: m.params_total,
        scores: m[evalMode],
        timing: m.timing_note || "\u2014",
        cls: m.id === "hf_all5_100k_bico_7layer" ? "row-rec" : "",
      });
    });
    ["e0_baseline_bico_detr", "e2b_bico_cats_ptupd_mlp", "e7_linear_cats_sharedW_mlp"].forEach((rn) => {
      const v = variantByRun(rn);
      if (!v || !v[evalMode]) return;
      rows.push({
        label: v.label + (v.recommended ? " (Rec.)" : ""),
        sub: v.run_name,
        regime: "PartNet-only (25 ep)",
        backbone: "DINOv2 (768-d)",
        params: v.params_total,
        scores: v[evalMode],
        timing: v.latency
          ? `${v.latency.mean_ms.toFixed(1)} ms, ${v.latency.peak_vram_mb.toFixed(0)} MB on RTX 6000 Ada`
          : "\u2014",
        cls: "",
      });
    });

    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr class="${r.cls}">
          <td>${svgEsc(r.label)}<span class="run-sub">${svgEsc(r.sub)}</span></td>
          <td>${svgEsc(r.regime)}</td>
          <td>${svgEsc(r.backbone)}</td>
          <td class="num">${fmtM(r.params)}</td>
          <td class="num">${fmtScore(r.scores.unlabeled)}</td>
          <td class="num">${fmtScore(r.scores.label_aware)}</td>
          <td class="num">${fmtScore(r.scores.label_relaxed)}</td>
          <td class="mono" style="font-size:12px;color:var(--ink-2);">${svgEsc(r.timing)}</td>
        </tr>`
      )
      .join("");
  }

  function renderCategoryTable() {
    const tbody = document.getElementById("category-tbody");
    const counts = STATE.results.categories.counts;
    const auto = STATE.results.categories.auto_k;
    const b = "e0_baseline_bico_detr";
    const r = "e7_linear_cats_sharedW_mlp";
    const f = "e2b_bico_cats_ptupd_mlp";
    tbody.innerHTML = Object.keys(counts)
      .map((cat) => {
        const row = auto[cat];
        return `
          <tr>
            <td>${cat}</td>
            <td class="num">${counts[cat]}</td>
            <td class="num">${fmtScore(row[b].unlabeled)}</td>
            <td class="num">${fmtScore(row[r].unlabeled)}</td>
            <td class="num">${fmtScore(row[f].unlabeled)}</td>
            <td class="num">${fmtScore(row[b].label_aware)}</td>
            <td class="num">${fmtScore(row[r].label_aware)}</td>
            <td class="num">${fmtScore(row[f].label_aware)}</td>
          </tr>`;
      })
      .join("");
  }

  /* ---------------- TAB 3: PREFERRED SETUP ---------------- */
  function renderBudget100K() {
    const items = STATE.results.param_budget_100k;
    const maxTotal = Math.max(...items.map((x) => x.total));
    const refTotal = items[0].total;

    const bars = document.getElementById("budget-bars");
    bars.innerHTML = items
      .map((x) => {
        const wF = (x.fuser / maxTotal) * 100;
        const wS = (x.slot / maxTotal) * 100;
        const wP = (x.projectors / maxTotal) * 100;
        return `
          <div class="stack-bar-row">
            <span style="color:${x.role === "recommended" ? "var(--st-added-ink)" : "var(--ink)"};font-weight:${x.role === "recommended" ? "600" : "400"};">${x.label}</span>
            <div class="stack-bar-track" title="Fuser ${fmtM(x.fuser)} / Decoder ${fmtM(x.slot)} / Proj ${fmtM(x.projectors)}">
              <div class="seg-fuser" style="width:${wF.toFixed(2)}%;"></div>
              <div class="seg-slot" style="width:${wS.toFixed(2)}%;"></div>
              <div class="seg-proj" style="width:${wP.toFixed(2)}%;"></div>
            </div>
            <span class="mono tabular" style="text-align:right;font-size:12.5px;">${fmtM(x.total)}</span>
          </div>`;
      })
      .join("");

    const tbody = document.getElementById("budget-tbody");
    tbody.innerHTML = items
      .map((x) => {
        const dPct = ((x.total - refTotal) / refTotal) * 100;
        const cls = x.role === "recommended" ? "row-rec" : "";
        const dCls = dPct < 0 ? "delta-pos" : dPct > 0 ? "delta-neg" : "";
        return `
          <tr class="${cls}">
            <td>${x.label}</td>
            <td class="num">${x.layers}</td>
            <td class="num">${x.fused_dim}</td>
            <td class="num">${fmtM(x.fuser)}</td>
            <td class="num">${fmtM(x.slot)}</td>
            <td class="num">${fmtM(x.projectors)}</td>
            <td class="num">${fmtM(x.total)}</td>
            <td class="num ${dCls}">${fmtDeltaPct(dPct)}</td>
          </tr>`;
      })
      .join("");
  }

  /* ---------------- BOOTSTRAP ---------------- */
  function wireControls() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab, true));
    });
    document.querySelectorAll(".inline-tab-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        setTab(a.dataset.tab, true);
      });
    });
    document.getElementById("jump-results-btn").addEventListener("click", (e) => {
      e.preventDefault();
      setTab("results", true);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    document.querySelectorAll("#chart-metric-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.chartMetric = btn.dataset.metric;
        document.querySelectorAll("#chart-metric-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderParetoChart();
      });
    });
    document.querySelectorAll("#chart-eval-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.chartEval = btn.dataset.eval;
        document.querySelectorAll("#chart-eval-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderParetoChart();
      });
    });
    const outlierCb = document.getElementById("chart-include-outlier");
    if (outlierCb) {
      outlierCb.addEventListener("change", () => {
        STATE.includeOutlier = outlierCb.checked;
        renderParetoChart();
      });
    }
    document.querySelectorAll("#table-eval-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.tableEval = btn.dataset.eval;
        document.querySelectorAll("#table-eval-toggle .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderResultsTable();
        renderReferenceTable();
      });
    });

    const copyBtn = document.getElementById("copy-bibtex-btn");
    copyBtn.addEventListener("click", async () => {
      const txt = document.getElementById("bibtex-code").textContent;
      try {
        await navigator.clipboard.writeText(txt);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy BibTeX";
        }, 1600);
      } catch (_err) {
        copyBtn.textContent = "Copy failed";
      }
    });

    window.addEventListener("hashchange", () => {
      const h = location.hash.replace(/^#/, "");
      const mapped = h === "phase2" ? "articulation" : h;
      if (VALID_TABS.has(mapped)) setTab(mapped, false);
    });
  }

  function renderPhase2(data) {
    if (!data) return;
    const frcMap = (data.sapien_frc && data.sapien_frc.frc_by_model) || {};
    const artMeta = {
      a0_frozen_e0_mlp: ["A0", "E0 (frozen)", "MLP (Pl\u00fccker)"],
      a1_frozen_e7_mlp: ["A1", "E7 (frozen)", "MLP (Pl\u00fccker)"],
      a2_frozen_e7_geom: ["A2", "E7 (frozen)", "Geom 14-d (Pl\u00fccker)"],
      a3_frozen_e7_graph_plucker: ["A3", "E7 (frozen)", "Graph 2L (Pl\u00fccker)"],
      a4_frozen_e2b_graph_plucker: ["A4", "E2b (frozen)", "Graph 2L (Pl\u00fccker)"],
      a5_finetune_e7_graph_plucker: ["A5", "E7 (FT + anchor)", "Graph 2L (Pl\u00fccker)"],
      a6_frozen_e7_graph_direct: ["A6", "E7 (frozen)", "Graph 2L (Direct)"],
    };

    const artBody = document.getElementById("p2-art-tbody");
    if (artBody) {
      artBody.innerHTML = (data.articulation || []).map((r) => {
        const m = r.best_metrics || {};
        const meta = artMeta[r.exp_id] || [r.exp_id, r.backbone, r.mode];
        const f = frcMap[r.exp_id];
        const isBestGeo = r.exp_id === "a3_frozen_e7_graph_plucker";
        const isBestFrc = r.exp_id === "a4_frozen_e2b_graph_plucker";
        const parTxt = typeof m.parent_acc === "number" ? (m.parent_acc * 100).toFixed(1) + "%" : "\u2014";
        const frcTxt = f ? f.frc.toFixed(3) + " (" + (f.movable_pass_rate * 100).toFixed(1) + "%)" : "\u2014";
        return `<tr class="${isBestGeo || isBestFrc ? "row-highlight" : ""}">
          <td><strong>${meta[0]}</strong></td>
          <td>${meta[1]}</td>
          <td>${meta[2]}</td>
          <td class="num tabular">${fmtM(r.head_params)}</td>
          <td class="num tabular">${(m.joint_type_acc * 100).toFixed(1)}%</td>
          <td class="num tabular">${(m.movable_f1 * 100).toFixed(1)}%</td>
          <td class="num tabular">${isBestGeo ? "<strong>" + m.axis_err_deg.toFixed(1) + "&deg;</strong>" : m.axis_err_deg.toFixed(1) + "&deg;"}</td>
          <td class="num tabular">${(m.axis_acc_10deg * 100).toFixed(1)}%</td>
          <td class="num tabular">${m.line_dist.toFixed(3)}</td>
          <td class="num tabular">${parTxt}</td>
          <td class="num tabular">${isBestFrc ? "<strong>" + frcTxt + "</strong>" : frcTxt}</td>
        </tr>`;
      }).join("");
    }

    const a5Note = document.getElementById("p2-a5-note");
    if (a5Note && data.a5_partnet72_retention) {
      const a = data.a5_partnet72_retention.autoK || {};
      const g = data.a5_partnet72_retention.gtK || {};
      a5Note.innerHTML =
        `<strong>A5 PartNet 72-test segmentation retention:</strong> Auto-K = <span class="mono">${fmtScore(a.mean_miou_unlabeled)} / ${fmtScore(a.mean_miou_label_aware)} / ${fmtScore(a.mean_miou_label_relaxed)}</span> (Unlabeled / Label-Aware / Relaxed, +0.009 strict label-aware vs. frozen E7 0.573). Oracle-K = <span class="mono">${fmtScore(g.mean_miou_unlabeled)} / ${fmtScore(g.mean_miou_label_aware)} / ${fmtScore(g.mean_miou_label_relaxed)}</span>. All evaluated models achieved 100.0% rigid stability on fixed links in SAPIEN CPU PhysX.`;
    }

    const cfBody = document.getElementById("p2-cf-tbody");
    if (cfBody && data.sapien_frc) {
      cfBody.innerHTML = (data.sapien_frc.counterfactual_vertical_hinge_checks || []).map((c) =>
        `<tr>
          <td class="mono">${c.object_id}</td>
          <td>${c.part || "door"} (<span class="mono">${c.link}</span>)</td>
          <td class="num tabular">${c.gt_disp_mag.toFixed(3)}</td>
          <td class="num tabular">${c.gt_vert_disp.toFixed(3)}</td>
          <td class="num tabular">${c.edited_disp_mag.toFixed(3)}</td>
          <td class="num tabular">${c.edited_vert_disp.toFixed(3)}</td>
          <td class="num tabular">${(c.edited_vert_frac * 100).toFixed(1)}%</td>
        </tr>`
      ).join("");
    }

    const genMap = {};
    (data.generative || []).forEach((r) => { genMap[r.exp_id] = r; });

    const genBody = document.getElementById("p2-gen-tbody");
    if (genBody) {
      const rows = [
        ["g5a_factorized_vae_b01", "G5a", "Factorized \u03b2-VAE (\u03b2=0.1)"],
        ["g5b_factorized_vae_b10", "G5b", "Factorized \u03b2-VAE (\u03b2=1.0)"],
        ["g0_ddpm_unfactorized", "G0", "DDPM (T=250, posterior clip)"],
        ["g1_flow_unfactorized", "G1", "Rectified Flow (50 steps)"],
        ["g2_flow_factorized", "G2", "Factorized Flow + decorr."],
      ];
      genBody.innerHTML = rows.map(([id, tag, label]) => {
        const r = genMap[id];
        if (!r) return "";
        const m = r.metrics || {};
        const hi = id === "g2_flow_factorized";
        const reconTxt = typeof m.recon_3d_cd_l2 === "number" ? m.recon_3d_cd_l2.toFixed(3) : "\u2014";
        return `<tr class="${hi ? "row-highlight" : ""}">
          <td><strong>${tag}</strong></td>
          <td>${label}</td>
          <td class="num tabular">${fmtM(r.params)}</td>
          <td class="num tabular">${m.one_nna.toFixed(3)}</td>
          <td class="num tabular">${(m.cov * 100).toFixed(1)}%</td>
          <td class="num tabular">${m.mmd.toFixed(3)}</td>
          <td class="num tabular">${(m.contact_rate_gen * 100).toFixed(1)}%</td>
          <td class="num tabular">${hi ? "<strong>" + m.decoded_3d_cd_l2_sample.toFixed(3) + "</strong>" : m.decoded_3d_cd_l2_sample.toFixed(3)}</td>
          <td class="num tabular">${reconTxt}</td>
          <td class="num tabular">${m.sampling_ms_per_obj.toFixed(2)}</td>
        </tr>`;
      }).join("");
    }

    const editBody = document.getElementById("p2-edit-tbody");
    if (editBody) {
      const g5a = genMap["g5a_factorized_vae_b01"];
      const g3 = genMap["g3_flow_part_masked_editor"];
      const g4 = genMap["g4_steerable_partlet_sliders"];
      const out = [];
      if (g5a && g5a.metrics && typeof g5a.metrics.art_edit_axis_err_deg === "number") {
        const m = g5a.metrics;
        out.push(`<tr>
          <td><strong>G5a</strong></td>
          <td>Factorized \u03b2-VAE (\u03b2=0.1, latent MLP)</td>
          <td class="num tabular">${fmtM(g5a.params)}</td>
          <td class="num tabular">${m.untouched_part_drift.toFixed(4)}</td>
          <td class="num tabular">${m.untouched_axis_drift.toFixed(4)}</td>
          <td class="num tabular">${m.geo_pose_mae.toFixed(4)}</td>
          <td class="num tabular">${m.art_edit_axis_err_deg.toFixed(2)}&deg;</td>
          <td class="num tabular">${m.geo_edit_3d_cd_l2.toFixed(4)}</td>
          <td class="num tabular">Unclamped decoder</td>
        </tr>`);
      }
      if (g4) {
        const m = g4.metrics;
        out.push(`<tr>
          <td><strong>G4</strong></td>
          <td>Steerable Linear Sliders</td>
          <td class="num tabular">${g4.params}</td>
          <td class="num tabular">${m.untouched_part_drift.toFixed(4)}</td>
          <td class="num tabular">${m.untouched_axis_drift.toFixed(4)}</td>
          <td class="num tabular">${m.geo_pose_mae.toExponential(2)}</td>
          <td class="num tabular">${m.art_edit_axis_err_deg.toFixed(2)}&deg;</td>
          <td class="num tabular">${m.geo_edit_3d_cd_l2.toExponential(2)}</td>
          <td class="num tabular">&rho; = ${m.slider_monotonicity_spearman.toFixed(3)}</td>
        </tr>`);
      }
      if (g3) {
        const m = g3.metrics;
        out.push(`<tr class="row-highlight">
          <td><strong>G3</strong></td>
          <td>Part-Masked Edit Flow</td>
          <td class="num tabular">${fmtM(g3.params)}</td>
          <td class="num tabular">${m.untouched_part_drift.toFixed(4)}</td>
          <td class="num tabular">${m.untouched_axis_drift.toFixed(4)}</td>
          <td class="num tabular">${m.geo_pose_mae.toFixed(4)}</td>
          <td class="num tabular"><strong>${m.art_edit_axis_err_deg.toFixed(2)}&deg;</strong></td>
          <td class="num tabular">${m.geo_edit_3d_cd_l2.toFixed(4)}</td>
          <td class="num tabular">Inpaint CD ${m.part_inpaint_3d_cd_l2.toFixed(4)}</td>
        </tr>`);
      }
      editBody.innerHTML = out.join("");
    }

    // Build side-by-side Blender Cycles pair cards from render_manifest
    const items = (data.render_manifest && data.render_manifest.items) || [];
    const artByObj = {};
    const editByPrefix = {};
    items.forEach((it) => {
      if (it.name.startsWith("art_")) {
        artByObj[it.object_id] = artByObj[it.object_id] || { cat: it.category };
        artByObj[it.object_id][it.role] = it.name + ".png";
      } else if (it.name.startsWith("edit_")) {
        const key = it.name.replace(/_(src|pred)$/, "");
        editByPrefix[key] = editByPrefix[key] || { oid: it.object_id, attr: it.attr };
        editByPrefix[key][it.role] = it.name + ".png";
      }
    });

    const artGal = document.getElementById("p2-art-gallery");
    if (artGal) {
      artGal.innerHTML = Object.entries(artByObj).map(([oid, info]) =>
        `<article class="p2-pair-card">
          <div class="p2-pair-head"><span>${info.cat || "Object"}</span><span class="mono">ID ${oid}</span></div>
          <div class="p2-pair-imgs">
            <figure class="p2-fig"><img src="assets/renders/phase2/${info.gt}" alt="GT articulation ${oid}" loading="lazy" /><figcaption>GT screw axes (green)</figcaption></figure>
            <figure class="p2-fig"><img src="assets/renders/phase2/${info.pred}" alt="Predicted articulation ${oid}" loading="lazy" /><figcaption>A3 pred. axes (red)</figcaption></figure>
          </div>
        </article>`
      ).join("");
    }

    const editGal = document.getElementById("p2-edit-gallery");
    if (editGal) {
      editGal.innerHTML = Object.entries(editByPrefix).map(([key, info]) => {
        const title = info.attr.replaceAll("_", " ");
        const isArt = info.attr.startsWith("door_hinge");
        const srcCap = isArt ? "Source partlet (green hinge)" : "Source partlet";
        const predCap = isArt ? "G3 edited (red hinge)" : "G3 edited target";
        return `<article class="p2-pair-card">
          <div class="p2-pair-head"><span style="text-transform:capitalize;">${title}</span><span class="mono">ID ${info.oid}</span></div>
          <div class="p2-pair-imgs">
            <figure class="p2-fig"><img src="assets/renders/phase2/${info.src}" alt="Source ${key}" loading="lazy" /><figcaption>${srcCap}</figcaption></figure>
            <figure class="p2-fig"><img src="assets/renders/phase2/${info.pred}" alt="Edited ${key}" loading="lazy" /><figcaption>${predCap}</figcaption></figure>
          </div>
        </article>`;
      }).join("");
    }
  }

  /* ---------------- INTERACTIVE PLUCKER / JOINT SIMULATOR ---------------- */
  function initJointSimulator() {
    const svg = document.getElementById("joint-sim-svg");
    const qSlider = document.getElementById("joint-q-slider");
    const lamSlider = document.getElementById("joint-lam-slider");
    const lamRow = document.getElementById("joint-lam-row");
    const qLabel = document.getElementById("joint-q-label");
    const qVal = document.getElementById("joint-q-val");
    const lamVal = document.getElementById("joint-lam-val");
    const simU = document.getElementById("sim-u");
    const simP = document.getElementById("sim-p");
    const simM = document.getElementById("sim-m");
    const simInv = document.getElementById("sim-inv");
    if (!svg || !qSlider || !lamSlider) return;

    let mode = "revolute";
    const fmtVec = (v) => `[${v[0].toFixed(2)}, ${v[1].toFixed(2)}, ${v[2].toFixed(2)}]`;

    function draw() {
      const q = Number(qSlider.value);
      const lam = Number(lamSlider.value);

      if (mode === "revolute") {
        lamRow.style.display = "flex";
        qLabel.textContent = "Joint angle q";
        qVal.textContent = `${q}\u00b0`;
        lamVal.textContent = `${lam >= 0 ? "+" : ""}${lam.toFixed(2)} m`;

        // u = [0, 1, 0], p0 = [0.40, 0, 0.30], p' = [0.40, lam, 0.30]
        const u = [0, 1, 0];
        const p = [0.4, lam, 0.3];
        const m = [
          p[1] * u[2] - p[2] * u[1],
          p[2] * u[0] - p[0] * u[2],
          p[0] * u[1] - p[1] * u[0],
        ];
        simU.textContent = fmtVec(u);
        simP.textContent = fmtVec(p);
        simM.textContent = fmtVec(m);
        const dot = Math.abs(m[0] * u[0] + m[1] * u[1] + m[2] * u[2]);
        simInv.textContent = `m\u00b7u = ${dot.toFixed(3)} (invariant)`;

        // Top-down schematic + side vertical hinge line visual
        const hx = 225, hy = 152, w = 132;
        const rad = (q * Math.PI) / 180;
        const dx = -w * Math.cos(rad);
        const dy = w * Math.sin(rad);
        const arcX = hx - 92 * Math.cos(rad);
        const arcY = hy + 92 * Math.sin(rad);
        const largeArc = 0;

        // Side hinge line (right panel of SVG)
        const axX = 445, axY0 = 42, axY1 = 220;
        const pivY = 131 - lam * 185;

        svg.innerHTML = `
          <!-- Left: Top-down swing -->
          <text x="155" y="24" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">Top-down swing (XZ plane)</text>
          <rect x="93" y="64" width="132" height="88" rx="4" fill="#e2e8f0" stroke="#64748b" stroke-width="1.3" />
          <text x="159" y="112" text-anchor="middle" font-size="11" fill="#475569">Base cabinet</text>
          <!-- Ghost closed door -->
          <line x1="${hx}" y1="${hy}" x2="${hx - w}" y2="${hy}" stroke="#c2410c" stroke-opacity="0.30" stroke-width="8" stroke-linecap="round" />
          <!-- Arc track -->
          <path d="M ${hx - 92} ${hy} A 92 92 0 ${largeArc} 0 ${arcX.toFixed(1)} ${arcY.toFixed(1)}" fill="none" stroke="#059669" stroke-width="2" />
          <!-- Active swung door -->
          <line x1="${hx}" y1="${hy}" x2="${(hx + dx).toFixed(1)}" y2="${(hy + dy).toFixed(1)}" stroke="#c2410c" stroke-width="9" stroke-linecap="round" />
          <circle cx="${hx}" cy="${hy}" r="7" fill="#d97706" stroke="#ffffff" stroke-width="1.5" />
          <text x="${hx + 12}" y="${hy + 4}" font-size="10.5" fill="#92400e" font-family="IBM Plex Mono, monospace">p</text>

          <!-- Divider -->
          <line x1="352" y1="22" x2="352" y2="246" stroke="rgba(15,23,42,0.10)" stroke-width="1" />

          <!-- Right: Side view hinge pin invariance -->
          <text x="445" y="24" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">Pivot slide along u</text>
          <rect x="394" y="64" width="51" height="134" rx="4" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2" />
          <line x1="${axX}" y1="${axY1}" x2="${axX}" y2="${axY0}" stroke="#059669" stroke-width="3.2" />
          <polygon points="${axX - 6},${axY0 + 6} ${axX},${axY0 - 6} ${axX + 6},${axY0 + 6}" fill="#059669" />
          <text x="${axX + 12}" y="${axY0 + 6}" font-size="10.5" font-weight="600" fill="#047857" font-family="IBM Plex Mono, monospace">u</text>
          <!-- Original p0 marker -->
          <circle cx="${axX}" cy="131" r="4" fill="#94a3b8" />
          <text x="${axX - 18}" y="135" text-anchor="end" font-size="9.5" fill="#64748b" font-family="IBM Plex Mono, monospace">p&#8320;</text>
          <!-- Movable p' marker -->
          <circle cx="${axX}" cy="${pivY.toFixed(1)}" r="7.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5" />
          <text x="${axX + 12}" y="${(pivY + 4).toFixed(1)}" font-size="10.5" font-weight="600" fill="#92400e" font-family="IBM Plex Mono, monospace">p&#8242;</text>
          <text x="445" y="246" text-anchor="middle" font-size="10" fill="#047857" font-family="IBM Plex Mono, monospace">m = [-0.30, 0, 0.40]</text>
        `;
      } else {
        lamRow.style.display = "none";
        const travel = q / 200; // 0..0.45 m
        qLabel.textContent = "Linear travel q";
        qVal.textContent = `${travel.toFixed(2)} m`;
        const u = [0, 0, 1];
        simU.textContent = fmtVec(u);
        simP.textContent = "not required";
        simM.textContent = "direction only";
        simInv.textContent = `shift = ${travel.toFixed(2)} m \u00b7 u`;

        const baseX = 110, shiftPx = travel * 280;
        svg.innerHTML = `
          <text x="270" y="26" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">Side view linear slide (YZ plane)</text>
          <!-- Cabinet carcass -->
          <rect x="${baseX}" y="68" width="168" height="132" rx="4" fill="#e2e8f0" stroke="#64748b" stroke-width="1.3" />
          <text x="${baseX + 84}" y="138" text-anchor="middle" font-size="11" fill="#475569">Base cabinet</text>
          <!-- Ghost closed drawer -->
          <rect x="${baseX + 36}" y="84" width="136" height="44" rx="3" fill="rgba(194,65,12,0.12)" stroke="#c2410c" stroke-opacity="0.35" stroke-dasharray="4 3" />
          <!-- Slide rail -->
          <line x1="${baseX + 46}" y1="126" x2="${baseX + 172 + shiftPx}" y2="126" stroke="#1e4d8c" stroke-width="4" />
          <!-- Active drawer -->
          <rect x="${(baseX + 36 + shiftPx).toFixed(1)}" y="84" width="136" height="44" rx="3" fill="#c2410c" fill-opacity="0.92" stroke="#9a3412" stroke-width="1.2" />
          <rect x="${(baseX + 172 + shiftPx).toFixed(1)}" y="99" width="10" height="14" rx="2" fill="#334155" />
          <!-- Unit axis vector u -->
          <line x1="${(baseX + 194 + shiftPx).toFixed(1)}" y1="106" x2="${(baseX + 252 + shiftPx).toFixed(1)}" y2="106" stroke="#1e4d8c" stroke-width="3" />
          <polygon points="${(baseX + 250 + shiftPx).toFixed(1)},100 ${(baseX + 262 + shiftPx).toFixed(1)},106 ${(baseX + 250 + shiftPx).toFixed(1)},112" fill="#1e4d8c" />
          <text x="${(baseX + 267 + shiftPx).toFixed(1)}" y="110" font-size="11" font-weight="600" fill="#1e4d8c" font-family="IBM Plex Mono, monospace">u</text>
          <!-- Travel bracket -->
          <line x1="${baseX + 172}" y1="224" x2="${baseX + 172 + 126}" y2="224" stroke="#1e4d8c" stroke-width="1.6" />
          <line x1="${baseX + 172}" y1="217" x2="${baseX + 172}" y2="231" stroke="#1e4d8c" stroke-width="1.6" />
          <line x1="${baseX + 172 + 126}" y1="217" x2="${baseX + 172 + 126}" y2="231" stroke="#1e4d8c" stroke-width="1.6" />
          <text x="${baseX + 172 + 63}" y="246" text-anchor="middle" font-size="10.5" fill="#1e4d8c" font-family="IBM Plex Mono, monospace">q in [0.00, 0.45] m</text>
        `;
      }
    }

    document.querySelectorAll("#joint-sim-mode .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.dataset.mode;
        document.querySelectorAll("#joint-sim-mode .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        draw();
      });
    });
    qSlider.addEventListener("input", draw);
    lamSlider.addEventListener("input", draw);
    draw();
  }

  function initArtArchPopovers() {
    const artSvg = document.getElementById("art-arch-svg");
    if (!artSvg) return;
    const infoMap = {
      slots: {
        state: "frozen",
        title: "Partlet Tokens S",
        tex: "S \\in \\mathbb{R}^{B\\times K\\times 768}",
        shape: "(B, K, 768)  — converged E7 / E2b / E0 partlet embeddings",
        intuition: "Frozen in A0–A4 & A6; warm-started and fine-tuned jointly with semantic anchor + replay in A5.",
      },
      pooled: {
        state: "frozen",
        title: "Mask-Pooled Point Features",
        tex: "\\bar{p}_i = \\frac{\\sum_{n=1}^{N} w_{in}\\, x_n}{\\sum_{n=1}^{N} w_{in} + \\epsilon}",
        shape: "(B, K, 768)  — soft mask-weighted average of point features",
        intuition: "Grounds each partlet token in the exact 3D points currently assigned to its mask.",
      },
      geom_anchor: {
        state: "added",
        title: "14-d 3D Geometry Anchor",
        tex: "g_i = [\\mu_i,\\, \\sigma_i,\\, p^{\\min}_i,\\, p^{\\max}_i,\\, \\log V_i,\\, \\log A_i]",
        shape: "(B, K, 14)  — centroid(3), std(3), bbox(6), log vol(1), log area(1)",
        intuition: "Provides explicit metric position and scale cues so hinge pivots lock onto physical part edges (A2 cuts <10° misses by +8.7 pp vs. A1).",
      },
      concat_proj: {
        state: "unchanged",
        title: "Concatenation & Input Projection",
        tex: "h_i^{(0)} = \\operatorname{GELU}\\!\\big(W_{\\mathrm{in}}\\,\\operatorname{LN}([s_i \\,\\|\\, \\bar{p}_i \\,\\|\\, g_i]) + b\\big)",
        shape: "(B, K, 1550) → (B, K, 512)",
        intuition: "Projects fused semantic, point, and metric geometry features into the 512-d kinematic hidden space.",
      },
      graph_tf: {
        state: "modified",
        title: "2-Layer Kinematic Graph Transformer",
        tex: "H = \\operatorname{LN}\\!\\big(\\operatorname{TransformerEnc}_{2\\text{L},8\\text{H}}(H^{(0)},\\, \\text{mask}=\\neg\\text{active})\\big)",
        shape: "(B, K, 512) → (B, K, 512)  (head total: 5.27M params)",
        intuition: "Lets every partlet attend to neighboring parts (e.g., door sees cabinet frame) before predicting joint axis and parent edge.",
      },
      head_type: {
        state: "loss",
        title: "Joint Type Head",
        tex: "\\mathcal{L}_{\\mathrm{type}} = \\operatorname{CE}(\\hat{c}_i,\\, c_i), \\quad w = 1.0",
        shape: "(B, K, 512) → logits (B, K, 3)  [fixed, revolute, prismatic]",
        intuition: "Classifies whether each partlet is rigidly fixed (0 DoF), rotating (1 DoF revolute), or sliding (1 DoF prismatic).",
      },
      head_axis: {
        state: "loss",
        title: "Sign-Invariant Unit Axis Head",
        tex: "\\hat{\\mathbf{u}}_i = \\frac{a_i}{\\|a_i\\|_2}, \\quad \\mathcal{L}_{\\mathrm{axis}} = 1 - |\\hat{\\mathbf{u}}_i \\cdot \\mathbf{u}_i|, \\quad w = 2.0",
        shape: "(B, K, 512) → unit vector (B, K, 3) on S²",
        intuition: "Absolute cosine treats +u and −u as the exact same physical line, preventing arbitrary sign flips.",
      },
      head_plucker: {
        state: "loss",
        title: "Plücker Moment & Line-Distance Head",
        tex: "\\hat{\\mathbf{m}}_i = \\mathbf{m}^{\\mathrm{raw}}_i - (\\mathbf{m}^{\\mathrm{raw}}_i \\cdot \\hat{\\mathbf{u}}_i)\\hat{\\mathbf{u}}_i,\\; \\hat{\\mathbf{p}}_i = \\hat{\\mathbf{u}}_i \\times \\hat{\\mathbf{m}}_i",
        shape: "(B, K, 512) → m⊥u (B, K, 3), pivot p (B, K, 3)",
        intuition: "SmoothL1(m, s·m_gt) [w=2.0] with sign s=sign(û·u) plus exact skew/parallel line-to-line distance [w=1.0]. Eliminates pivot ambiguity along the hinge pin.",
      },
      head_limits: {
        state: "loss",
        title: "Motion Range Limits Head",
        tex: "\\mathcal{L}_{\\mathrm{limit}} = \\operatorname{SmoothL1}\\!\\big(|\\hat{q}_{\\max}-\\hat{q}_{\\min}|,\\; |q_{\\max}-q_{\\min}|\\big), \\quad w = 0.5",
        shape: "(B, K, 512) → ordered [q_min, q_max] (B, K, 2)",
        intuition: "Predicts ordered angular sweep (rad, revolute) or linear travel span (m, prismatic) for URDF export.",
      },
      head_parent: {
        state: "loss",
        title: "Pairwise Kinematic Parent Edge Head",
        tex: "\\hat{E}_{ij} = \\operatorname{MLP}([h_i \\,\\|\\, h_j \\,\\|\\, (\\mu_i-\\mu_j) \\,\\|\\, \\|\\mu_i-\\mu_j\\|_2]),\\quad \\mathcal{L}_{\\mathrm{parent}} = \\operatorname{CE}(\\hat{E}_{i\\cdot},\\, \\mathrm{par}(i))",
        shape: "(B, K, K) logits (diagonal masked to −1e4), w = 0.5",
        intuition: "Predicts parent link pointer per movable partlet using relative centroid displacement (achieved 96.7% parent acc on A3).",
      },
    };
    artSvg.querySelectorAll(".svg-node").forEach((g) => {
      const nid = g.dataset.artNode;
      const info = infoMap[nid];
      if (!info) return;
      g.addEventListener("mouseenter", (ev) => showMathPopover(info, ev.clientX, ev.clientY));
      g.addEventListener("mousemove", (ev) => {
        const pop = document.getElementById("math-popover");
        if (pop && pop.classList.contains("visible")) {
          positionMathPopover(pop, ev.clientX, ev.clientY);
        }
      });
      g.addEventListener("mouseleave", hideMathPopover);
    });
  }

  async function init() {
    wireControls();
    const [resResp, manResp, p2Resp] = await Promise.all([
      fetch("static/data/ablation_results.json"),
      fetch("static/data/gallery_manifest.json"),
      fetch("static/data/phase2_overnight.json").catch(() => null),
    ]);
    STATE.results = await resResp.json();
    STATE.manifest = await manResp.json();
    if (p2Resp && p2Resp.ok) {
      renderPhase2(await p2Resp.json());
    }

    document.getElementById("freshness-label").textContent =
      "Updated " + STATE.results.generated_at;

    populateKPIs();
    initArchSelector();
    renderStaticMath();
    initGallery();
    renderResultsTable();
    renderReferenceTable();
    renderCategoryTable();
    renderBudget100K();
    renderParetoChart();
    initJointSimulator();
    initArtArchPopovers();
    window.addEventListener("scroll", hideMathPopover, { passive: true });

    const initialHash = location.hash.replace(/^#/, "");
    const mappedHash = initialHash === "phase2" ? "articulation" : initialHash;
    if (VALID_TABS.has(mappedHash)) {
      setTab(mappedHash, false);
    }
  }

  window.addEventListener("load", () => {
    init().catch((err) => {
      console.error("Dashboard init failed:", err);
    });
  });
})();
