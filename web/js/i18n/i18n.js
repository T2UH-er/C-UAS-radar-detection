/**
 * i18n.js — Lightweight reactive bilingual engine (VI / EN).
 */

import { vi } from "./vi.js";
import { en } from "./en.js";

const DICTS = { vi, en };
const listeners = new Set();

function detectInitialLang() {
  try {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("lang");
    if (q === "vi" || q === "en") return q;
    const saved = localStorage.getItem("cuas_lang");
    if (saved === "vi" || saved === "en") return saved;
  } catch (_) {
    // ignore storage restrictions
  }
  return "vi";
}

let currentLang = detectInitialLang();

export function getLang() {
  return currentLang;
}

export function setLang(lang) {
  if (lang !== "vi" && lang !== "en") return;
  if (lang === currentLang) return;
  currentLang = lang;
  try {
    localStorage.setItem("cuas_lang", lang);
  } catch (_) {}
  document.documentElement.lang = lang;
  applyDomTranslations();
  for (const fn of listeners) fn(lang);
}

export function onLangChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function t(key, vars = null) {
  const dict = DICTS[currentLang] || DICTS.vi;
  let val = dict[key] ?? DICTS.en[key] ?? key;
  if (vars && typeof val === "string") {
    for (const [k, v] of Object.entries(vars)) {
      val = val.replaceAll(`{${k}}`, String(v));
    }
  }
  return val;
}

export function applyDomTranslations(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    el.textContent = t(key);
  });
  root.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.getAttribute("data-i18n-html");
    el.innerHTML = t(key);
  });
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    el.setAttribute("placeholder", t(key));
  });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const key = el.getAttribute("data-i18n-title");
    el.setAttribute("title", t(key));
  });
}
