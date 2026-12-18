/**
 * app.js — Main application entry point for C-UAS Micro-Doppler Radar Showcase.
 * Boots data bundle, dedicated DSP Web Worker, i18n, theme, hash router, and 4 tabs.
 */

import { applyDomTranslations, getLang, onLangChange, setLang } from "./i18n/i18n.js";
import { initOverviewTab } from "./ui/overviewTab.js";
import { initDemoTab } from "./ui/demoTab.js";
import { initSimulatorTab } from "./ui/simulatorTab.js";
import { initResultsTab } from "./ui/resultsTab.js";

function createDspWorkerClient() {
  const worker = new Worker("./js/dsp/worker.js", { type: "module" });
  const pending = new Map();
  let nextId = 1;

  worker.onmessage = (ev) => {
    const { id, ok, data, error } = ev.data;
    const job = pending.get(id);
    if (!job) return;
    pending.delete(id);
    if (ok) job.resolve(data);
    else {
      const e = new Error(error?.message || "Worker DSP error");
      e.code = error?.code || "runtime_error";
      e.detail = error?.detail || null;
      job.reject(e);
    }
  };

  worker.onerror = (ev) => {
    for (const [, job] of pending) {
      job.reject(new Error(ev.message || "Worker crashed"));
    }
    pending.clear();
  };

  return {
    call(type, payload, transfer = []) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, type, payload }, transfer);
      });
    },
  };
}

function initTheme(onThemeChange) {
  let theme = "dark";
  try {
    const saved = localStorage.getItem("cuas_theme");
    if (saved === "light" || saved === "dark") theme = saved;
  } catch (_) {}

  const apply = (next) => {
    theme = next;
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("cuas_theme", theme); } catch (_) {}
    document.getElementById("theme-dark-btn")?.classList.toggle("active", theme === "dark");
    document.getElementById("theme-light-btn")?.classList.toggle("active", theme === "light");
    onThemeChange(theme);
  };

  document.getElementById("theme-dark-btn")?.addEventListener("click", () => apply("dark"));
  document.getElementById("theme-light-btn")?.addEventListener("click", () => apply("light"));
  apply(theme);
}

async function boot() {
  document.documentElement.lang = getLang();
  applyDomTranslations();

  // Language switcher buttons
  const syncLangBtns = (lang) => {
    document.getElementById("lang-vi-btn")?.classList.toggle("active", lang === "vi");
    document.getElementById("lang-en-btn")?.classList.toggle("active", lang === "en");
  };
  syncLangBtns(getLang());
  document.getElementById("lang-vi-btn")?.addEventListener("click", () => setLang("vi"));
  document.getElementById("lang-en-btn")?.addEventListener("click", () => setLang("en"));

  // Load pre-computed official Python data bundle
  const resp = await fetch("./data/bundle.json");
  if (!resp.ok) throw new Error(`Failed to load ./data/bundle.json (HTTP ${resp.status})`);
  const bundle = await resp.json();

  const dspWorker = createDspWorkerClient();

  const tabs = {};
  let activeTabId = "overview";

  function navigateTo(tabId, pushHash = true) {
    if (!["overview", "demo", "simulator", "results"].includes(tabId)) tabId = "overview";
    activeTabId = tabId;
    document.querySelectorAll(".tab-view").forEach((sec) => {
      sec.classList.toggle("hidden", sec.id !== `tab-${tabId}`);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    if (pushHash && window.location.hash !== `#${tabId}`) {
      history.replaceState(null, "", `#${tabId}`);
    }
    window.scrollTo({ top: 0, behavior: "instant" });
    // Trigger render on next frame so newly visible canvases measure real width
    requestAnimationFrame(() => {
      tabs[tabId]?.onActivate?.();
    });
  }

  tabs.overview = initOverviewTab(bundle, navigateTo);
  tabs.demo = initDemoTab(bundle, dspWorker);
  tabs.simulator = initSimulatorTab(bundle, dspWorker, (simSample) => {
    navigateTo("demo");
    requestAnimationFrame(() => tabs.demo.inspectSimulated(simSample));
  });
  tabs.results = initResultsTab(bundle, (sampleId) => {
    navigateTo("demo");
    requestAnimationFrame(() => tabs.demo.inspectSample(sampleId));
  });

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.tab));
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "") || "overview";
    navigateTo(h, false);
  });

  onLangChange((lang) => {
    syncLangBtns(lang);
    Object.values(tabs).forEach((ctrl) => ctrl.onLangChange?.());
  });

  initTheme(() => {
    tabs[activeTabId]?.onThemeChange?.();
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      tabs[activeTabId]?.onResize?.();
    }, 100);
  });

  const initialHash = window.location.hash.replace("#", "") || "overview";
  navigateTo(initialHash, false);
}

boot().catch((err) => {
  console.error(err);
  const banner = document.getElementById("boot-error");
  if (banner) {
    banner.classList.remove("hidden");
    banner.textContent = `Boot error: ${err.message}. Make sure you serve web/ via HTTP (e.g. python -m http.server -d web 8080).`;
  }
});
