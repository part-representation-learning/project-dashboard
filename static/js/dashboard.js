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

  const VALID_TABS = new Set(["architecture", "results", "preferred", "roadmap", "paper", "log"]);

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

  function setTab(tabName, updateHash) {
    const next = VALID_TABS.has(tabName) ? tabName : "architecture";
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

  function renderArchGraph() {
    const cfg = STATE.archCfg;
    const p = computeExactParams(cfg, STATE.archScale);
    const matched = matchVariant(cfg);
    const semName = STATE.archScale === "100k" ? "Utonia 1386-d" : "DINOv2 768-d";
    const ptsLabel = STATE.archScale === "100k" ? "100K pts" : "10K pts";
    const baseLabel = STATE.archScale === "100k" ? "vs. 100K 7L Ref" : "vs. 10K Base";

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

    // Inspector metadata map
    const fmtK = (n) => (n >= 1e6 ? fmtM(n) : n >= 1000 ? (n / 1000).toFixed(1) + "K" : n + "");
    const specs = {
      encoders: {
        title: "Frozen Feature Encoders",
        state: "frozen",
        meta: `448-d + ${STATE.archScale === "100k" ? "1386-d" : "768-d"}`,
        desc: `Pre-extracted per-point features from PartField (geometry, 448-d) and ${semName} (semantics). Frozen across all experiments; no gradients pass through these backbones.`,
      },
      fusion: {
        title: cfg.fusion === "linear" ? "Linear Modal Fusion" : "BiCoAttn Fusion (16-NN)",
        state: cfg.fusion === "linear" ? "modified" : "unchanged",
        meta: `${fmtInt(p.fuser)} params`,
        desc:
          cfg.fusion === "linear"
            ? "Per-modality LayerNorm followed by a single Linear projection into D=768. Drops the 16-NN graph completely, cutting fusion latency on RTX 6000 Ada from ~13.0 ms to 0.40 ms (32x faster)."
            : "Bi-directional co-attention across Euclidean 16-NN neighborhoods coupling geometry and semantics. Dominates inference latency (~13.0 ms of 16.4 ms total at 10K).",
      },
      slot_init: {
        title: cfg.slot_init === "fps_voronoi" ? "3D FPS Voronoi Init" : "Learned Partlet Prototypes",
        state: cfg.slot_init === "fps_voronoi" ? "modified" : "unchanged",
        meta: cfg.slot_init === "fps_voronoi" ? "0 params (non-parametric)" : `${fmtInt(p.parts.slotInit)} params`,
        desc:
          cfg.slot_init === "fps_voronoi"
            ? "Computes 32 deterministic farthest-point seeds from XYZ and initializes each partlet as the normalized mean of its Voronoi cell. Tested in E4 and failed sharply (0.420 / 0.065)."
            : "32 learned prototype vectors shared across all objects, giving consistent cross-shape semantic slots.",
      },
      slot_sa: {
        title: "Slot Self-Attention",
        state: "unchanged",
        meta: `${fmtInt(p.parts.slotSaL)} / layer (${fmtM(p.parts.slotSaL * p.layers)} total)`,
        desc: "Multi-head self-attention (8 heads, LayerNorm, residual) allowing the 32 partlet tokens to communicate and coordinate part boundaries inside each layer.",
      },
      xattn: {
        title: `Cross-Attn (${cfg.norm === "slots" ? "Slot-Axis" : "Point-Axis"})`,
        state: cfg.norm === "slots" || cfg.proj_mode !== "separate" ? "modified" : "unchanged",
        meta: `${fmtInt(p.parts.xattnL)} / layer (${fmtK(p.parts.xattnL * p.layers)} total)`,
        desc:
          (cfg.norm === "slots"
            ? "CATS slot-axis softmax (sum_i S_pi = 1) with learnable vMF concentration kappa and area-normalized M-step. "
            : "Legacy point-axis softmax (sum_p A_ip = 1) per slot. ") +
          (cfg.proj_mode === "shared_w"
            ? "Uses a single shared matrix W (bias-free, W_q = W_k = W_v = W) preserving metric distance."
            : cfg.proj_mode === "none"
            ? "Weight-free cosine similarity using unit-normalized point and partlet vectors (only kappa scalar per layer)."
            : "Uses separate learned projections W_q, W_k, W_v, and W_o."),
      },
      slot_ffn: {
        title: "Slot FFN",
        state: "unchanged",
        meta: `${fmtInt(p.parts.slotFfnL)} / layer (${fmtM(p.parts.slotFfnL * p.layers)} total)`,
        desc: "Pre-LN residual two-layer GELU feed-forward block (768 -> 3072 -> 768) refining partlet tokens after cross-attention.",
      },
      pt_update: {
        title: "CATS Point Broadcast",
        state: "added",
        meta: `${fmtInt(p.parts.ptUpdL)} / layer (${fmtK(p.parts.ptUpdL * p.layers)} total)`,
        desc: "CATS Steps (3)-(4): re-scores assignment S^(1) against the updated partlets and broadcasts them back to every point: x <- LN(x + alpha * S^(1) * s). Adds minimal parameters while synchronizing point features.",
      },
      pt_mlp: {
        title: "2x Point MLP",
        state: "added",
        meta: `${fmtInt(p.parts.ptMlpL)} / layer (${fmtM(p.parts.ptMlpL * p.layers)} total)`,
        desc: "Pre-LN residual two-layer GELU MLP (768 -> 1536 -> 768) applied to the updated point features inside every decoder layer.",
      },
      mask_head: {
        title: cfg.direct_mask_head
          ? "Direct Cosine Softmax Head"
          : cfg.mask_head === "softmax"
          ? "Softmax Mask Head (Proj.)"
          : "Sigmoid Mask Head",
        state: cfg.direct_mask_head || cfg.mask_head === "softmax" ? "modified" : "unchanged",
        meta: `${fmtInt(p.parts.maskHead)} params`,
        desc: cfg.direct_mask_head
          ? "Computes masks directly from normalized slot-point cosine similarity scaled by 1 learnable scalar kappa, trained with cross-entropy + 0.5x dustbin loss."
          : cfg.mask_head === "softmax"
          ? "Applies Q/K linear projections followed by exclusive slot-axis softmax over 32 slots (cross-entropy + dustbin). Tested in E3 and hurt accuracy (-0.068 label-aware)."
          : "Applies Q/K linear projections followed by independent per-slot sigmoid masks trained with BCE + Dice + coverage + overlap penalties.",
      },
      projectors: {
        title: "Text & Global Projectors",
        state: "unchanged",
        meta: `${fmtInt(p.projectors)} params`,
        desc: "Projects global object features and aligns active partlet tokens to MPNet 768-d text embeddings for open-vocabulary part naming and category prediction.",
      },
    };

    // Build SVG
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

    const nodeSvg = (id, x, y, w, h, title, line1, line2, state) => {
      const st = stateStyle(state);
      const sel = STATE.selectedBlock === id ? " selected" : "";
      return `
        <g class="svg-node${sel}" data-node="${id}">
          <rect class="node-box" x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${st.fill}" stroke="${st.stroke}" stroke-width="1.3" />
          <text x="${x + w / 2}" y="${y + (line2 ? 22 : 24)}" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600" fill="${st.text}">${svgEsc(title)}</text>
          <text x="${x + w / 2}" y="${y + (line2 ? 38 : 40)}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10" fill="${st.sub}">${svgEsc(line1)}</text>
          ${line2 ? `<text x="${x + w / 2}" y="${y + 53}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="${st.sub}">${svgEsc(line2)}</text>` : ""}
        </g>`;
    };

    const ghostSvg = (x, y, w, h, label) => {
      if (!STATE.showGhosts) return "";
      return `
        <g class="svg-ghost" opacity="0.42">
          <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="#f8fafc" stroke="rgba(15,23,42,0.45)" stroke-width="1.1" stroke-dasharray="4 3" />
          <text x="${x + w / 2}" y="${y + h / 2 - 4}" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="10.5" fill="#475569">${svgEsc(label)}</text>
          <text x="${x + w / 2}" y="${y + h / 2 + 11}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#64748b">omitted</text>
        </g>`;
    };

    const wire = (d, color, width, dash, marker) =>
      `<path d="${d}" fill="none" stroke="${color || "#475569"}" stroke-width="${width || 1.5}" ${dash ? `stroke-dasharray="${dash}"` : ""} ${marker ? `marker-end="url(#${marker})"` : ""} />`;

    const els = [];

    // Stream lane labels inside decoder
    els.push(`<text x="330" y="24" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748b">POINT STREAM  x_p [N x 768]</text>`);
    els.push(`<text x="330" y="392" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748b">PARTLET STREAM  s_i [32 x 768]</text>`);

    // Column 1: Input & Frozen Encoders
    els.push(`<rect x="20" y="26" width="96" height="96" rx="8" fill="#ffffff" stroke="rgba(15,23,42,0.12)" />`);
    els.push(`<image href="assets/renders/Chair_39931_input_raw.png" x="23" y="29" width="90" height="90" preserveAspectRatio="xMidYMid meet" />`);
    els.push(`<text x="68" y="136" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="10.5" fill="#64748b">${ptsLabel} (XYZ)</text>`);
    els.push(nodeSvg("encoders", 14, 152, 108, 60, "PartField +", STATE.archScale === "100k" ? "Utonia 1386-d" : "DINOv2 768-d", "Frozen", "frozen"));

    // 16-NN Graph chip (ONLY when BiCo)
    if (cfg.fusion === "bico") {
      els.push(`<g class="svg-node" data-node="fusion"><rect class="node-box" x="20" y="232" width="96" height="32" rx="6" fill="#eef4fb" stroke="#1e4d8c" stroke-width="1.2" /><text x="68" y="252" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10" font-weight="500" fill="#1e4d8c">16-NN Graph</text></g>`);
      els.push(wire("M116,248 L138,248 L138,128 L154,128", "#1e4d8c", 1.4, null, "arr-blue"));
    } else if (STATE.showGhosts) {
      els.push(ghostSvg(20, 232, 96, 32, "16-NN Graph"));
    }

    // Wire Frozen Encoders -> Fusion
    els.push(wire("M122,182 L134,182 L134,104 L154,104", "#475569", 1.5, null, "arr-ink"));

    // Column 2: Fusion & Partlet Init
    const fusTitle = cfg.fusion === "linear" ? "LN + Linear" : "BiCoAttn";
    const fusSub1 = cfg.fusion === "linear" ? "kNN-free" : "16-NN Co-Attn";
    const fusSub2 = fmtM(p.fuser);
    els.push(nodeSvg("fusion", 156, 74, 128, 70, fusTitle, fusSub1, fusSub2, cfg.fusion === "linear" ? "modified" : "unchanged"));

    if (cfg.slot_init === "learned") {
      els.push(nodeSvg("slot_init", 156, 254, 128, 66, "Learned Tokens", "K = 32 x 768", fmtK(p.parts.slotInit), "unchanged"));
    } else {
      els.push(nodeSvg("slot_init", 156, 254, 128, 66, "3D FPS Voronoi", "cell mean (K=32)", "0 params", "modified"));
      // Wire curving down from fused point cloud + XYZ into FPS Voronoi init!
      els.push(wire("M220,144 L220,250", "#1e4d8c", 1.5, "4 3", "arr-blue"));
      els.push(`<rect x="190" y="186" width="60" height="18" rx="4" fill="#eef4fb" /><text x="220" y="198" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#1e4d8c">XYZ + x^0</text>`);
    }

    // Column 3: Decoder Stack container
    els.push(`<rect x="314" y="34" width="510" height="338" rx="10" fill="#f8fafc" stroke="rgba(15,23,42,0.12)" stroke-width="1.2" />`);
    els.push(`<text x="330" y="54" font-family="IBM Plex Sans, sans-serif" font-size="11.5" font-weight="600" fill="#334155">Decoder Stack (${p.layers} layers)</text>`);
    els.push(`<text x="808" y="54" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#64748b">${fmtM(p.slot)} total</text>`);

    // Entrance wires from Column 2 into Decoder
    els.push(wire("M284,109 L314,109", "#475569", 1.6, null, "arr-ink"));
    els.push(wire("M284,287 L314,287", "#475569", 1.6, null, "arr-ink"));

    // Bottom Partlet Highway — dynamically pack active nodes left-to-right!
    const botItems = [];
    if (cfg.slot_sa) {
      botItems.push({ id: "slot_sa", title: "Slot Self-Attn", l1: "8h MHA + LN", l2: fmtK(p.parts.slotSaL) + "/L", state: "unchanged", w: 122 });
    }
    const xSub1 = (cfg.norm === "slots" ? "Slot-Axis" : "Point-Axis") + " / " + (cfg.proj_mode === "shared_w" ? "Shared W" : cfg.proj_mode === "none" ? "Cosine" : "Q,K,V");
    botItems.push({ id: "xattn", title: "Cross-Attn (E-M)", l1: xSub1, l2: fmtK(p.parts.xattnL) + "/L", state: cfg.norm === "slots" || cfg.proj_mode !== "separate" ? "modified" : "unchanged", w: botItems.length === 0 && !cfg.slot_ffn ? 220 : 158 });
    if (cfg.slot_ffn) {
      botItems.push({ id: "slot_ffn", title: "Slot FFN", l1: "768->3072->768", l2: fmtK(p.parts.slotFfnL) + "/L", state: "unchanged", w: 122 });
    }

    const botLeft = 334;
    const botRight = 804;
    const botAvail = botRight - botLeft;
    const sumW = botItems.reduce((s, it) => s + it.w, 0);
    const botGap = botItems.length > 1 ? Math.min(34, (botAvail - sumW) / (botItems.length + 1)) : 0;
    const totalUsed = sumW + botGap * (botItems.length - 1);
    let curX = botLeft + (botAvail - totalUsed) / 2;

    const botPositions = {};
    botItems.forEach((it, idx) => {
      const bx = Math.round(curX);
      const by = 254;
      botPositions[it.id] = { x: bx, y: by, w: it.w, h: 66, cx: bx + it.w / 2 };
      if (idx === 0) {
        els.push(wire(`M314,287 L${bx - 3},287`, "#475569", 1.5, null, "arr-ink"));
      } else {
        const prev = botPositions[botItems[idx - 1].id];
        els.push(wire(`M${prev.x + prev.w},287 L${bx - 3},287`, "#475569", 1.5, null, "arr-ink"));
      }
      els.push(nodeSvg(it.id, bx, by, it.w, 66, it.title, it.l1, it.l2, it.state));
      curX += it.w + botGap;
    });
    const lastBot = botPositions[botItems[botItems.length - 1].id];
    els.push(wire(`M${lastBot.x + lastBot.w},287 L824,287`, "#475569", 1.5, null, "arr-ink"));

    // Optional dropped bottom footprints
    if (!cfg.slot_sa) els.push(ghostSvg(334, 254, 98, 66, "Slot SA"));
    if (!cfg.slot_ffn) els.push(ghostSvg(704, 254, 98, 66, "Slot FFN"));

    // Downward tap wire from Point Stream x_p^l into Cross-Attn (K, V)
    const xPos = botPositions.xattn;
    const tapX = xPos.cx;
    els.push(`<circle cx="${tapX}" cy="109" r="3.5" fill="#1e4d8c" />`);
    els.push(wire(`M${tapX},109 L${tapX},${xPos.y - 3}`, "#1e4d8c", 1.5, null, "arr-blue"));
    els.push(`<rect x="${tapX - 24}" y="176" width="48" height="17" rx="4" fill="#eef4fb" /><text x="${tapX}" y="188" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#1e4d8c">K, V</text>`);

    // Top Point Stream Highway — Static bypass OR live CATS feedback!
    if (!cfg.pt_update) {
      els.push(wire("M314,109 L824,109", "#475569", 1.6, null, "arr-ink"));
      els.push(`<rect x="520" y="96" width="168" height="24" rx="5" fill="#ffffff" stroke="rgba(15,23,42,0.16)" />`);
      els.push(`<text x="604" y="112" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#64748b">Static points (no feedback)</text>`);
      if (STATE.showGhosts) {
        els.push(ghostSvg(510, 128, 126, 44, "Broadcast"));
        els.push(ghostSvg(650, 128, 126, 44, "2x Point MLP"));
      }
    } else {
      // Dynamic feedback arrow rising from bottom Partlet stream output to top Point Broadcast!
      const feedSrcX = Math.min(lastBot.x + lastBot.w - 18, 760);
      if (!cfg.pt_mlp) {
        const bx = 560;
        const bw = 186;
        els.push(wire(`M314,109 L${bx - 3},109`, "#475569", 1.5, null, "arr-ink"));
        els.push(nodeSvg("pt_update", bx, 76, bw, 66, "Re-score + Broadcast", "x <- LN(x + a S^1 s)", fmtK(p.parts.ptUpdL) + "/L", "added"));
        els.push(wire(`M${bx + bw},109 L824,109`, "#059669", 1.6, null, "arr-green"));
        els.push(`<circle cx="${feedSrcX}" cy="287" r="3.5" fill="#059669" />`);
        const entryX = bx + bw / 2;
        els.push(wire(`M${feedSrcX},287 L${feedSrcX},194 L${entryX},194 L${entryX},145`, "#059669", 1.5, null, "arr-green"));
        els.push(`<rect x="${(feedSrcX + entryX) / 2 - 34}" y="185" width="68" height="17" rx="4" fill="#ecfdf5" /><text x="${(feedSrcX + entryX) / 2}" y="197" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#047857">s^(l+1)</text>`);
        if (STATE.showGhosts) els.push(ghostSvg(684, 152, 110, 38, "2x Point MLP"));
      } else {
        const bx = 468;
        const bw = 154;
        const mx = 656;
        const mw = 142;
        els.push(wire(`M314,109 L${bx - 3},109`, "#475569", 1.5, null, "arr-ink"));
        els.push(nodeSvg("pt_update", bx, 76, bw, 66, "Broadcast", "x + a S^1 s", fmtK(p.parts.ptUpdL) + "/L", "added"));
        els.push(wire(`M${bx + bw},109 L${mx - 3},109`, "#059669", 1.5, null, "arr-green"));
        els.push(nodeSvg("pt_mlp", mx, 76, mw, 66, "2x Point MLP", "768->1536->768", fmtK(p.parts.ptMlpL) + "/L", "added"));
        els.push(wire(`M${mx + mw},109 L824,109`, "#059669", 1.6, null, "arr-green"));
        // Upward feedback wire into Broadcast
        const entryX = bx + bw / 2;
        const srcX = Math.max(feedSrcX, bx + 20);
        els.push(`<circle cx="${srcX}" cy="287" r="3.5" fill="#059669" />`);
        els.push(wire(`M${srcX},287 L${srcX},194 L${entryX},194 L${entryX},145`, "#059669", 1.5, null, "arr-green"));
        els.push(`<rect x="${(srcX + entryX) / 2 - 34}" y="185" width="68" height="17" rx="4" fill="#ecfdf5" /><text x="${(srcX + entryX) / 2}" y="197" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#047857">s^(l+1)</text>`);
      }
    }

    // Subtle loop indicator inside decoder bottom
    els.push(`<path d="M780,348 L360,348" fill="none" stroke="rgba(15,23,42,0.22)" stroke-width="1" stroke-dasharray="3 3" marker-end="url(#arr-ink)" />`);
    els.push(`<text x="570" y="362" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#64748b">repeat ${p.layers} layers end-to-end</text>`);

    // Column 4: Output Heads
    els.push(wire("M824,109 L852,109", "#475569", 1.6, null, "arr-ink"));
    els.push(wire("M824,287 L852,287", "#475569", 1.6, null, "arr-ink"));
    // Cross-wire from final partlets s_i up into Mask Head
    els.push(wire("M838,287 L838,128 L852,128", "#475569", 1.3, null, "arr-ink"));

    const mTitle = cfg.direct_mask_head ? "Direct Cosine" : cfg.mask_head === "softmax" ? "Softmax Head" : "Sigmoid Head";
    const mSub1 = cfg.direct_mask_head ? "Softmax (CE)" : cfg.mask_head === "softmax" ? "Proj + CE" : "BCE + Dice";
    const mSub2 = cfg.direct_mask_head ? "1 scalar" : fmtM(p.parts.maskHead);
    els.push(nodeSvg("mask_head", 856, 74, 144, 70, mTitle, mSub1, mSub2, cfg.direct_mask_head || cfg.mask_head === "softmax" ? "modified" : "unchanged"));
    els.push(nodeSvg("projectors", 856, 254, 144, 66, "Text & Global", "MPNet 768-d", fmtM(p.projectors), "unchanged"));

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
    els.push(wire("M1000,109 L1030,109", "#475569", 1.5, null, "arr-ink"));
    els.push(wire("M1000,287 L1018,287 L1018,162 L1030,162", "#475569", 1.3, null, "arr-ink"));
    els.push(`<rect x="1034" y="64" width="110" height="110" rx="8" fill="#ffffff" stroke="${matched && matched.recommended ? "#059669" : "rgba(15,23,42,0.12)"}" stroke-width="${matched && matched.recommended ? "1.6" : "1"}" />`);
    els.push(`<image href="${outThumb}" x="1037" y="67" width="104" height="104" preserveAspectRatio="xMidYMid meet" />`);
    els.push(`<text x="1089" y="191" text-anchor="middle" font-family="IBM Plex Sans, sans-serif" font-size="10.5" font-weight="500" fill="#334155">Chair 39931</text>`);
    els.push(`<text x="1089" y="205" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9.5" fill="#64748b">${svgEsc(outCap)}</text>`);

    svg.innerHTML = defs + els.join("");

    // Wire click inspection on every active SVG node
    if (!specs[STATE.selectedBlock]) {
      STATE.selectedBlock = "xattn";
    }
    svg.querySelectorAll(".svg-node").forEach((g) => {
      g.addEventListener("click", () => {
        STATE.selectedBlock = g.dataset.node;
        svg.querySelectorAll(".svg-node").forEach((n) => n.classList.remove("selected"));
        g.classList.add("selected");
        if (specs[STATE.selectedBlock]) updateInspector(specs[STATE.selectedBlock]);
      });
    });
    updateInspector(specs[STATE.selectedBlock] || specs.xattn);

    // 3-column dynamic summary
    const summary = buildDynamicSummary(cfg, matched, p);
    document.getElementById("delta-removed").innerHTML = summary.removed
      .map((s) => `<li>${svgEsc(s)}</li>`)
      .join("");
    document.getElementById("delta-added").innerHTML = summary.added
      .map((s) => `<li>${svgEsc(s)}</li>`)
      .join("");
    document.getElementById("delta-logic").textContent = summary.logic;
    renderMath(document.getElementById("delta-eq"), summary.eq);
  }

  function updateInspector(spec) {
    document.getElementById("insp-title").textContent =
      spec.title + " (" + stateLabel(spec.state) + ")";
    document.getElementById("insp-desc").textContent = spec.desc;
    document.getElementById("insp-params").textContent = spec.meta;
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
      if (VALID_TABS.has(h)) setTab(h, false);
    });
  }

  async function init() {
    wireControls();
    const [resResp, manResp] = await Promise.all([
      fetch("static/data/ablation_results.json"),
      fetch("static/data/gallery_manifest.json"),
    ]);
    STATE.results = await resResp.json();
    STATE.manifest = await manResp.json();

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

    const initialHash = location.hash.replace(/^#/, "");
    if (VALID_TABS.has(initialHash)) {
      setTab(initialHash, false);
    }
  }

  window.addEventListener("load", () => {
    init().catch((err) => {
      console.error("Dashboard init failed:", err);
    });
  });
})();
