// SPDX-License-Identifier: LGPL-3.0-or-later
document.documentElement.classList.add("js");

const menu = document.querySelector(".menu");
const topLinks = document.querySelector("#top-links");
function openMenu(visible) {
  menu.setAttribute("aria-expanded", visible);
  topLinks.classList.toggle("open", visible);
}
menu.addEventListener("click", () => openMenu(!topLinks.classList.contains("open")));
document.addEventListener("click", e => {
  if (!menu.contains(e.target)) openMenu(false);
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && topLinks.classList.contains("open")) {
    openMenu(false);
    menu.focus();
  }
});

for (const button of document.querySelectorAll(".copy")) {
  const code = button.closest(".install, .listing").querySelector("code");
  let reset;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      button.textContent = "Selected";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { button.textContent = "Copy"; }, 1600);
  });
}

const chapters = document.querySelector(".chapters details");
if (chapters) {
  const small = matchMedia("(max-width: 880px)");
  const collapse = () => { chapters.open = !small.matches; };
  small.addEventListener("change", collapse);
  collapse();
}

const search = document.querySelector(".search-panel");
const query = document.querySelector("#query");
const results = search.querySelector(".results");
function lookup() {
  if (!window.manualIndex) return;
  const words = query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const hits = [];
  for (const [href, chapter, heading, body] of window.manualIndex) {
    const title = heading.toLowerCase();
    const text = (chapter + " " + heading + " " + body).toLowerCase();
    if (!words.length && href.includes("#")) continue;
    if (!words.every(word => text.includes(word))) continue;
    const score = words.filter(word => title.includes(word)).length;
    hits.push({ href, chapter, heading, score });
  }
  results.replaceChildren();
  for (const hit of hits.sort((a, b) => b.score - a.score).slice(0, 24)) {
    const link = document.createElement("a");
    link.href = hit.href;
    link.textContent = hit.heading;
    const small = document.createElement("small");
    small.textContent = hit.chapter;
    link.append(small);
    link.addEventListener("click", () => search.close());
    results.append(link);
  }
  if (!hits.length) results.textContent = "No matching sections. Try a shorter term.";
  results.scrollTop = 0;
}

function openSearch() {
  openMenu(false);
  search.showModal();
  query.select();
  if (window.manualIndex) return lookup();
  results.textContent = "Loading the manual…";
  const script = document.createElement("script");
  script.src = "search-index.js";
  script.onload = lookup;
  script.onerror = () => { results.textContent = "Search failed to load. Open the manual from the navigation bar."; };
  document.head.append(script);
}
document.querySelector(".search-button").addEventListener("click", openSearch);
query.addEventListener("input", lookup);
search.addEventListener("keydown", e => {
  if (e.isComposing) return;
  if (e.key === "Escape") {
    // A search input can consume Escape to clear its text before the dialog closes.
    e.preventDefault();
    search.close();
    return;
  }
  if (e.key === "Enter" && e.target === query) results.firstElementChild?.click();
  if (e.key === "ArrowDown") {
    e.preventDefault();
    (e.target === query ? results.firstElementChild : e.target.nextElementSibling)?.focus();
  }
  if (e.key === "ArrowUp" && results.contains(e.target)) {
    e.preventDefault();
    (e.target.previousElementSibling || query).focus();
  }
});
document.addEventListener("keydown", e => {
  if (e.key === "/" && !search.open && !e.metaKey && !e.ctrlKey && !e.altKey) {
    e.preventDefault();
    openSearch();
  }
});
