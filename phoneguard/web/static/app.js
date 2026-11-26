(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const i18nEl = $("i18n-bootstrap");
  const ALL_TRANSLATIONS = i18nEl ? JSON.parse(i18nEl.textContent || "{}") : {};
  let currentLang = document.documentElement.getAttribute("data-lang") || "ar";
  let lastToastId = 0;
  let allLibraryItems = [];

  const tr = (key) => (ALL_TRANSLATIONS[currentLang] || ALL_TRANSLATIONS.ar || {})[key] || key;
  const setText = (id, text) => { const node = $(id); if (node) node.textContent = String(text); };
  const fieldVal = (id) => ($(id) || {}).value || "";
  const fieldNum = (id, isInt) => (isInt ? parseInt(fieldVal(id), 10) : parseFloat(fieldVal(id)));
  const fieldChk = (id) => Boolean(($(id) || {}).checked);

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      Object.entries(attrs).forEach(([k, v]) => {
        if (v === undefined || v === null || v === false) return;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = String(v);
        else if (k === "onClick") node.addEventListener("click", v);
        else if (k === "value" && "value" in node) node.value = String(v);
        else if (typeof v === "boolean" && k in node) node[k] = v;
        else node.setAttribute(k, v === true ? "" : String(v));
      });
    }
    children.flat().forEach((c) => {
      if (c !== null && c !== undefined && c !== false) {
        node.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
      }
    });
    return node;
  }

  function applyLanguageToDOM(lang) {
    currentLang = lang === "en" ? "en" : "ar";
    document.documentElement.lang = currentLang;
    document.documentElement.dir = currentLang === "en" ? "ltr" : "rtl";
    document.documentElement.setAttribute("data-lang", currentLang);

    const dict = ALL_TRANSLATIONS[currentLang] || {};
    document.querySelectorAll("[data-i18n]").forEach((n) => {
      const k = n.getAttribute("data-i18n");
      if (k && dict[k]) n.textContent = dict[k];
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((n) => {
      const k = n.getAttribute("data-i18n-placeholder");
      if (k && dict[k]) n.setAttribute("placeholder", dict[k]);
    });

    const langBtn = $("lang-switch-btn");
    if (langBtn) {
      langBtn.setAttribute("data-target-lang", currentLang === "en" ? "ar" : "en");
      langBtn.textContent = tr("lang_switch_label");
    }
  }

  async function apiJson(url, options) {
    const opts = options || {};
    const headers = Object.assign({}, opts.headers || {});
    if (opts.body && typeof opts.body === "string" && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, Object.assign({}, opts, { headers }));
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_e) {
      data = { detail: text };
    }
    if (!res.ok) throw new Error(data.detail || "Request failed");
    return data;
  }

  function showToast(title, msg) {
    const container = $("toast-container");
    if (!container) return;
    const card = el(
      "div",
      { class: "toast-item" },
      el("div", { class: "toast-title", text: title }),
      el("div", { class: "toast-msg", text: msg })
    );
    container.appendChild(card);
    setTimeout(() => card.remove(), 5000);
  }

  // --- Navigation, Language & Hotkey ---
  const mobileBtn = $("mobile-nav-toggle");
  const sidebar = document.querySelector(".sidebar");
  if (mobileBtn && sidebar) mobileBtn.addEventListener("click", () => sidebar.classList.toggle("open"));

  const langBtn = $("lang-switch-btn");
  if (langBtn) {
    langBtn.addEventListener("click", async () => {
      const target = langBtn.getAttribute("data-target-lang") || "en";
      try {
        await apiJson("/api/language", { method: "POST", body: JSON.stringify({ language: target }) });
        applyLanguageToDOM(target);
        if (document.body.getAttribute("data-page") === "achievements") loadAchievements();
      } catch (err) {
        showToast("Error", err.message);
      }
    });
  }

  document.addEventListener("keydown", async (ev) => {
    if (ev.ctrlKey && ev.shiftKey && ev.key.toLowerCase() === "f") {
      ev.preventDefault();
      try {
        const st = await apiJson("/api/focus/hotkey", { method: "POST" });
        updateFocusDOM(st);
        showToast(tr("focus_title"), st.phase + " · " + st.remaining_formatted);
      } catch (err) {
        showToast("Focus", err.message);
      }
    }
  });

  // --- Polling status & toasts ---
  async function refreshStatus() {
    try {
      const status = await apiJson("/api/status");
      setText("topbar-state-badge", status.state);
      setText("topbar-fps", status.fps);
      setText("topbar-playback", status.playback.status);
      setText("sidebar-focus-text", status.focus.phase + " · " + status.focus.remaining_formatted);

      const page = document.body.getAttribute("data-page");
      if (page === "home") {
        setText("home-state", status.state);
        setText("home-fps", status.fps);
        setText("home-cam-status", status.camera.connected ? tr("connected") : (status.camera.paused ? tr("paused") : tr("disconnected")));
        setText("home-camera-note", status.camera.last_error || (status.camera.connected ? tr("connected") : tr("camera_unavailable")));
        setText("home-play-status", status.playback.status);
        setText("stat-daily-det", status.quick_stats.daily_detections);
        setText("stat-daily-plays", status.quick_stats.daily_plays);
        setText("stat-lib-count", status.quick_stats.library_enabled + "/" + status.quick_stats.library_total);
        setText("stat-focus-streak", status.quick_stats.focus_streak);
        if ($("toggle-overlays")) $("toggle-overlays").checked = Boolean(status.overlays_enabled);
        if ($("toggle-privacy-blur")) $("toggle-privacy-blur").checked = Boolean(status.privacy_blur_camera);
        if ($("live-camera-img")) {
          $("live-camera-img").src = "/api/camera/preview?overlays=" + (status.overlays_enabled ? "1" : "0") + "&t=" + Date.now();
        }
      } else if (page === "focus") {
        updateFocusDOM(status.focus);
      }
    } catch (_e) {
      // silent polling backoff
    }
  }

  async function pollToasts() {
    try {
      const data = await apiJson("/api/toasts?since_id=" + lastToastId);
      (data.toasts || []).forEach((t) => {
        lastToastId = Math.max(lastToastId, Number(t.id));
        const title = currentLang === "en" ? t.title_en : t.title_ar;
        const msg = currentLang === "en" ? t.message_en : t.message_ar;
        showToast((t.icon ? t.icon + " " : "") + title, msg);
      });
    } catch (_e) {
      // ignore
    }
  }

  // --- Home / Live controls ---
  function bindHomeControls() {
    const sendControl = (action) =>
      apiJson("/api/control/" + action, { method: "POST" })
        .then((res) => { if (res && res.ok === false) showToast(tr("system_state"), tr("vision_offline_notice")); return refreshStatus(); })
        .catch((err) => showToast("Error", err.message));

    [
      ["btn-det-start", "start"],
      ["btn-det-pause", "pause"],
      ["btn-det-stop", "stop"],
      ["btn-meme-skip", "skip_meme"],
      ["btn-meme-mute", "toggle_mute"],
    ].forEach(([id, act]) => {
      if ($(id)) $(id).addEventListener("click", () => sendControl(act));
    });

    [
      ["toggle-overlays", "/api/control/overlays"],
      ["toggle-privacy-blur", "/api/control/privacy_blur"],
    ].forEach(([id, url]) => {
      if ($(id)) {
        $(id).addEventListener("change", () =>
          apiJson(url, { method: "POST", body: JSON.stringify({ enabled: $(id).checked }) })
            .then(refreshStatus)
            .catch((err) => showToast("Error", err.message))
        );
      }
    });
  }

  // --- Library Page ---
  function renderLibraryGrid() {
    const grid = $("library-grid");
    if (!grid) return;
    const query = fieldVal("lib-search").trim().toLowerCase();
    const rarityFilter = (fieldVal("lib-rarity-filter") || "all").toLowerCase();

    const filtered = allLibraryItems.filter((item) => {
      if (rarityFilter !== "all" && item.rarity !== rarityFilter) return false;
      return !query || (item.title + " " + (item.tags || []).join(" ")).toLowerCase().includes(query);
    });

    grid.textContent = "";
    if (!filtered.length) {
      grid.appendChild(el("div", { class: "card empty-state", text: tr("no_data") }));
      return;
    }

    filtered.forEach((item) => {
      const titleInput = el("input", { type: "text", class: "input-control", value: item.title, "aria-label": "Title " + item.title });
      const raritySelect = el(
        "select",
        { class: "input-control" },
        ["common", "rare", "epic", "legendary"].map((r) => el("option", { value: r, text: r, selected: item.rarity === r }))
      );
      const weightInput = el("input", { type: "number", step: "0.1", min: "0.1", class: "input-control", value: item.weight, title: tr("weight") });
      const tagsInput = el("input", { type: "text", class: "input-control", placeholder: tr("tags"), value: (item.tags || []).join(", ") });
      const volInput = el("input", {
        type: "number", min: "0", max: "100", placeholder: tr("volume_override"), class: "input-control",
        value: item.volume_override === null || item.volume_override === undefined ? "" : item.volume_override,
      });

      const resText = item.width > 0 ? item.width + "x" + item.height : "--";
      const metaText = (item.duration_sec || 0) + "s · " + resText + " · " + item.orientation + " · " + tr("plays") + ": " + item.play_count;

      grid.appendChild(
        el(
          "article",
          { class: "meme-card" },
          el(
            "div",
            { class: "meme-thumb-wrap" },
            el("img", { class: "meme-thumb", src: item.thumbnail_url, alt: item.title }),
            el("input", { type: "checkbox", class: "meme-select-box", "data-video-id": item.id, "aria-label": "Select " + item.title })
          ),
          el(
            "div",
            { class: "meme-body" },
            titleInput,
            el("div", { class: "meme-meta-row", text: metaText }),
            el("div", { class: "meme-edit-grid" }, raritySelect, weightInput, tagsInput, volInput),
            el(
              "div",
              { class: "btn-group" },
              el("button", {
                type: "button", class: "btn btn-primary btn-sm", text: tr("save"),
                onClick: async () => {
                  try {
                    await apiJson("/api/library/" + item.id, {
                      method: "PATCH",
                      body: JSON.stringify({
                        title: titleInput.value,
                        rarity: raritySelect.value,
                        weight: parseFloat(weightInput.value || "1"),
                        tags: tagsInput.value,
                        volume_override: volInput.value === "" ? null : parseInt(volInput.value, 10),
                      }),
                    });
                    showToast(tr("library_title"), tr("save") + ": " + titleInput.value);
                    loadLibrary();
                  } catch (err) {
                    showToast("Error", err.message);
                  }
                },
              }),
              el("button", {
                type: "button", class: "btn btn-secondary btn-sm", text: item.enabled ? tr("enabled") : tr("disabled"),
                onClick: async () => {
                  await apiJson("/api/library/" + item.id, { method: "PATCH", body: JSON.stringify({ enabled: !item.enabled }) });
                  loadLibrary();
                },
              }),
              el("button", { type: "button", class: "btn btn-secondary btn-sm", text: tr("preview"), onClick: () => openMediaPreview(item) }),
              el("button", {
                type: "button", class: "btn btn-danger btn-sm", text: tr("delete"),
                onClick: async () => { await apiJson("/api/library/" + item.id, { method: "DELETE" }); loadLibrary(); },
              })
            )
          )
        )
      );
    });
  }

  function openMediaPreview(item) {
    const modal = $("preview-modal");
    const bodyEl = $("preview-modal-body");
    if (!modal || !bodyEl) return;
    setText("preview-modal-title", item.title);
    bodyEl.textContent = "";
    const media = (item.mime_type || "").includes("gif")
      ? el("img", { src: item.stream_url, alt: item.title })
      : el("video", { src: item.stream_url, controls: true, autoplay: true });
    bodyEl.appendChild(media);
    if (typeof modal.showModal === "function") modal.showModal();
  }

  async function loadLibrary() {
    try {
      const data = await apiJson("/api/library");
      allLibraryItems = data.items || [];
      renderLibraryGrid();
    } catch (_e) {
      // ignore
    }
  }

  function uploadFiles(fileList) {
    if (!fileList || !fileList.length) return;
    const form = new FormData();
    if ($("upload-rarity")) form.append("rarity", $("upload-rarity").value);
    if ($("upload-tags") && $("upload-tags").value) form.append("tags", $("upload-tags").value);
    Array.from(fileList).forEach((f) => form.append("files", f));

    const wrap = $("upload-progress-wrap");
    const bar = $("upload-progress-bar");
    const fb = $("upload-feedback");
    if (wrap) wrap.classList.remove("hidden");
    if (bar) bar.style.width = "10%";

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/library/upload");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && bar) bar.style.width = Math.round((ev.loaded / ev.total) * 100) + "%";
    };
    xhr.onload = () => {
      if (bar) bar.style.width = "100%";
      try {
        const res = JSON.parse(xhr.responseText || "{}");
        const errList = (res.errors || []).map((e) => e.filename + ": " + e.error);
        if (fb) {
          fb.textContent =
            tr("upload_done_prefix") + " " + (res.uploaded || []).length +
            (errList.length ? " | " + tr("upload_errors_prefix") + " " + errList.join("; ") : "");
        }
      } catch (_e) {
        if (fb) fb.textContent = "Upload finished (HTTP " + xhr.status + ")";
      }
      loadLibrary();
    };
    xhr.send(form);
  }

  function bindLibraryPage() {
    loadLibrary();
    const input = $("upload-file-input");
    const dropzone = $("upload-dropzone");
    if (input) input.addEventListener("change", () => uploadFiles(input.files));
    if (dropzone) {
      dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files) uploadFiles(e.dataTransfer.files);
      });
    }
    if ($("lib-search")) $("lib-search").addEventListener("input", renderLibraryGrid);
    if ($("lib-rarity-filter")) $("lib-rarity-filter").addEventListener("change", renderLibraryGrid);
    if ($("btn-scan-library")) $("btn-scan-library").addEventListener("click", () => apiJson("/api/library/scan", { method: "POST" }).then(loadLibrary));
    if ($("btn-auto-rarity")) $("btn-auto-rarity").addEventListener("click", () => apiJson("/api/library/auto-rarity", { method: "POST", body: "{}" }).then(loadLibrary));
    if ($("close-preview-modal")) {
      $("close-preview-modal").addEventListener("click", () => {
        const modal = $("preview-modal");
        if (modal && typeof modal.close === "function") modal.close();
      });
    }

    const bulk = (action) => async () => {
      const ids = Array.from(document.querySelectorAll(".meme-select-box:checked")).map((c) => Number(c.getAttribute("data-video-id")));
      if (!ids.length) return;
      await apiJson("/api/library/bulk", { method: "POST", body: JSON.stringify({ ids, action }) });
      loadLibrary();
    };
    [["btn-bulk-enable", "enable"], ["btn-bulk-disable", "disable"], ["btn-bulk-delete", "delete"]].forEach(([id, act]) => {
      if ($(id)) $(id).addEventListener("click", bulk(act));
    });
  }

  // --- Focus Mode Page ---
  function updateFocusDOM(st) {
    setText("focus-phase-badge", st.phase);
    setText("focus-countdown", st.remaining_formatted);
    if ($("focus-progress-bar")) $("focus-progress-bar").style.width = Math.round((st.progress || 0) * 100) + "%";
    setText("focus-suppression-note", st.suppress_playback ? tr("focus_suppression_badge") : tr("focus_break_badge"));
    setText("focus-round-val", st.current_round + "/" + st.rounds_before_long_break);
    setText("focus-completed-val", st.completed_rounds);
    setText("focus-streak-val", st.current_streak);
    setText("focus-interrupts-val", st.total_interruptions);
  }

  function bindFocusPage() {
    [
      ["btn-focus-start", "/api/focus/start"],
      ["btn-focus-pause", "/api/focus/pause"],
      ["btn-focus-resume", "/api/focus/resume"],
      ["btn-focus-skip", "/api/focus/skip"],
      ["btn-focus-stop", "/api/focus/stop"],
    ].forEach(([id, url]) => {
      if ($(id)) $(id).addEventListener("click", () => apiJson(url, { method: "POST" }).then(updateFocusDOM));
    });

    const form = $("focus-config-form");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          const res = await apiJson("/api/focus/config", {
            method: "PUT",
            body: JSON.stringify({
              focus_minutes: fieldNum("cfg-focus-min", true),
              short_break_minutes: fieldNum("cfg-short-break", true),
              long_break_minutes: fieldNum("cfg-long-break", true),
              rounds_before_long_break: fieldNum("cfg-focus-rounds", true),
              phone_behavior_during_focus: fieldVal("cfg-focus-behavior"),
              break_allow_memes: fieldChk("cfg-break-memes"),
            }),
          });
          updateFocusDOM(res);
          showToast(tr("focus_title"), tr("settings_saved"));
        } catch (err) {
          showToast("Error", err.message);
        }
      });
    }
  }

  // --- Achievements Page ---
  async function loadAchievements() {
    const grid = $("achievements-grid");
    if (!grid) return;
    const data = await apiJson("/api/achievements");
    setText("ach-summary-chip", data.unlocked_count + " / " + data.total);
    grid.textContent = "";

    (data.items || []).forEach((ach) => {
      const metaText = ach.unlocked && ach.unlocked_at ? tr("unlocked_at") + ": " + ach.unlocked_at : ach.progress + " / " + ach.target;
      grid.appendChild(
        el(
          "article",
          { class: "ach-card" + (ach.unlocked ? " unlocked" : "") },
          el("div", { class: "ach-head" }, el("span", { class: "ach-icon", text: ach.icon }), el("span", { class: "badge", text: ach.unlocked ? tr("unlocked") : tr("locked") })),
          el("div", { class: "card-title", text: currentLang === "en" ? ach.title_en : ach.title_ar }),
          el("div", { class: "muted-text", text: currentLang === "en" ? ach.description_en : ach.description_ar }),
          el("div", { class: "muted-text", text: metaText })
        )
      );
    });
  }

  // --- History & Stats Page ---
  async function loadHistoryAndStats() {
    const params = new URLSearchParams();
    const search = fieldVal("hist-search").trim();
    const eventType = fieldVal("hist-type") || "all";
    const rarity = fieldVal("hist-rarity") || "all";
    if (search) params.set("search", search);
    if (eventType !== "all") params.set("event_type", eventType);
    if (rarity !== "all") params.set("rarity", rarity);
    if (fieldVal("hist-from")) params.set("date_from", fieldVal("hist-from"));
    if (fieldVal("hist-to")) params.set("date_to", fieldVal("hist-to"));

    if ($("btn-export-csv")) $("btn-export-csv").href = "/api/history/export.csv?" + params.toString();

    const [hist, stats] = await Promise.all([apiJson("/api/history?" + params.toString()), apiJson("/api/stats")]);
    setText("st-day-det", stats.daily.detections);
    setText("st-day-play", stats.daily.meme_plays);
    setText("st-wk-det", stats.weekly.detections);
    setText("st-wk-play", stats.weekly.meme_plays);
    setText("st-most-played", stats.most_played_meme ? stats.most_played_meme.title + " (" + stats.most_played_meme.plays + ")" : "--");

    const rarityBars = $("rarity-bars");
    if (rarityBars) {
      rarityBars.textContent = "";
      const dist = stats.rarity_distribution || {};
      const maxVal = Math.max(1, ...Object.values(dist).map((n) => Number(n || 0)));
      ["common", "rare", "epic", "legendary"].forEach((tier) => {
        const fill = el("div", { class: "bar-fill" });
        fill.style.width = Math.round(((dist[tier] || 0) / maxVal) * 100) + "%";
        rarityBars.appendChild(
          el("div", { class: "bar-item" }, el("span", { text: tier }), el("div", { class: "bar-track" }, fill), el("strong", { text: dist[tier] || 0 }))
        );
      });
    }

    const weeklyChart = $("weekly-chart");
    if (weeklyChart) {
      weeklyChart.textContent = "";
      const series = stats.daily_series || [];
      const maxDay = Math.max(1, ...series.map((s) => Number(s.detections || 0) + Number(s.plays || 0)));
      series.forEach((pt) => {
        const total = Number(pt.detections || 0) + Number(pt.plays || 0);
        const bar = el("div", { class: "chart-bar", title: pt.date + ": " + pt.detections + " det / " + pt.plays + " plays" });
        bar.style.height = Math.max(6, Math.round((total / maxDay) * 80)) + "px";
        weeklyChart.appendChild(el("div", { class: "chart-col" }, bar, el("span", { class: "chart-lbl", text: String(pt.date || "").slice(5) })));
      });
    }

    const tbody = $("history-tbody");
    const timeline = $("history-timeline-wrap");
    const emptyEl = $("history-empty");
    const items = hist.items || [];
    if (tbody) tbody.textContent = "";
    if (timeline) timeline.textContent = "";
    if (emptyEl) emptyEl.classList.toggle("hidden", items.length > 0);
    if (!items.length) return;

    items.forEach((rec) => {
      if (tbody) {
        const cells = [
          rec.id, rec.created_at, rec.event_type, rec.meme_title || "--", rec.rarity || "--",
          rec.play_count === null || rec.play_count === undefined ? "--" : rec.play_count,
          JSON.stringify(rec.details || {}),
        ];
        tbody.appendChild(el("tr", null, cells.map((v) => el("td", { text: v }))));
      }
      if (timeline) {
        timeline.appendChild(
          el(
            "div",
            { class: "timeline-item" },
            el("strong", { text: rec.event_type + (rec.meme_title ? " · " + rec.meme_title : "") }),
            el("span", { class: "muted-text", text: rec.created_at })
          )
        );
      }
    });
  }

  function bindHistoryPage() {
    loadHistoryAndStats();
    ["hist-search", "hist-type", "hist-rarity", "hist-from", "hist-to"].forEach((id) => {
      const node = $(id);
      if (node) node.addEventListener(node.tagName === "SELECT" ? "change" : "input", loadHistoryAndStats);
    });

    const tWrap = $("history-table-wrap");
    const tlWrap = $("history-timeline-wrap");
    if ($("btn-view-table") && $("btn-view-timeline") && tWrap && tlWrap) {
      $("btn-view-table").addEventListener("click", () => { tWrap.classList.remove("hidden"); tlWrap.classList.add("hidden"); });
      $("btn-view-timeline").addEventListener("click", () => { tlWrap.classList.remove("hidden"); tWrap.classList.add("hidden"); });
    }

    const dlg = $("confirm-clear-dialog");
    if ($("btn-clear-history") && dlg) $("btn-clear-history").addEventListener("click", () => dlg.showModal && dlg.showModal());
    if ($("btn-cancel-clear") && dlg) $("btn-cancel-clear").addEventListener("click", () => dlg.close && dlg.close());
    if ($("btn-confirm-clear") && dlg) {
      $("btn-confirm-clear").addEventListener("click", async () => {
        await apiJson("/api/history/clear", { method: "POST", body: JSON.stringify({ confirm: true }) });
        if (dlg.close) dlg.close();
        loadHistoryAndStats();
      });
    }
  }

  // --- Settings Page ---
  function bindSettingsPage() {
    const form = $("settings-form");
    const fb = $("settings-feedback");
    if (!form) return;
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        camera: { source: fieldVal("set-cam-source"), width: fieldNum("set-cam-width", true), height: fieldNum("set-cam-height", true), fps: fieldNum("set-cam-fps", true) },
        detection: {
          model_path: fieldVal("set-det-model"), device: fieldVal("set-det-device"), strategy: fieldVal("set-det-strategy"),
          confidence_threshold: fieldNum("set-det-conf"), confirm_frames: fieldNum("set-det-frames", true),
        },
        playback: {
          mode: fieldVal("set-play-mode"), fit_mode: fieldVal("set-play-fit"), preferred_backend: fieldVal("set-play-backend"),
          monitor_index: fieldNum("set-play-monitor", true), cooldown_sec: fieldNum("set-play-cooldown"),
          volume: fieldNum("set-play-volume", true), muted: fieldChk("set-play-muted"),
        },
        meme_engine: {
          reel_mode_enabled: fieldChk("set-reel-mode"),
          rarity_probabilities: {
            common: fieldNum("set-prob-common"), rare: fieldNum("set-prob-rare"),
            epic: fieldNum("set-prob-epic"), legendary: fieldNum("set-prob-legendary"),
          },
        },
        gestures: { enabled: fieldChk("set-gest-enabled") },
        head_pose: {
          explicit_opt_in: fieldChk("set-head-optin"), enabled: fieldChk("set-head-enabled"),
          mapped_tag: fieldVal("set-head-tag").trim() || null, rarity_boost_tier: fieldVal("set-head-boost") || null,
        },
        dashboard: {
          privacy_blur_camera: fieldChk("set-priv-blur"), privacy_hide_paths: fieldChk("set-priv-paths"), language: fieldVal("set-dash-lang"),
        },
      };
      try {
        const res = await apiJson("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
        applyLanguageToDOM(res.config.dashboard.language);
        if (fb) fb.textContent = tr("settings_saved");
        showToast(tr("settings_title"), tr("settings_saved"));
      } catch (err) {
        if (fb) fb.textContent = err.message;
        showToast("Error", err.message);
      }
    });
  }

  // --- Bootstrap active page ---
  const pageHooks = {
    home: bindHomeControls,
    library: bindLibraryPage,
    focus: bindFocusPage,
    achievements: loadAchievements,
    history: bindHistoryPage,
    settings: bindSettingsPage,
  };
  const activePage = document.body.getAttribute("data-page");
  if (pageHooks[activePage]) pageHooks[activePage]();

  setInterval(refreshStatus, 2000);
  setInterval(pollToasts, 2500);
})();
