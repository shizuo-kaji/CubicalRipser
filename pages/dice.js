// SPDX-License-Identifier: LGPL-3.0-or-later
// These three T-construction intervals are reproduced by demo/dice.py.
// Integer hundredths keep the half-open endpoints exact on the slider.
(() => {
  const figure = document.querySelector("#dice figure");
  const range = figure.querySelector("input");
  const cases = [
    {row: 1, p: 5},
    {row: 3, p: 49},
    {row: 3, p: 5}
  ];
  const decimal = n => (n / 100).toFixed(2);
  for (const example of cases) {
    const {row, p} = example;
    // The ring appears at 1 - 0.95 and fills when the center enters.
    // The missing edge pixel stays connected to the exterior.
    const death = row === 3 ? 100 - p : null;
    const panel = document.createElement("div");
    const lifetime = death === null ? "—" : decimal(death - 5);
    panel.innerHTML = `
      <h3>${row === 1 ? "Edge" : "Center"} <span>p = ${decimal(p)}</span></h3>
      <div class="dice-mask" aria-hidden="true"></div>
      <p>Dice <strong></strong></p>
      <p class="hole-state"></p>
      <div class="barcode" aria-hidden="true"></div>
      <p>Lifetime <b>${lifetime}</b></p>`;
    const grid = panel.querySelector(".dice-mask");
    for (let i = 0; i < 7; i++) {
      for (let j = 0; j < 7; j++) {
        const cell = document.createElement("span");
        const inside = i > 0 && i < 6 && j > 0 && j < 6;
        const changed = i === row && j === 3;
        cell.dataset.p = changed ? p : (inside ? 95 : 5);
        if (inside) cell.classList.add("target");
        if (changed) cell.classList.add("changed");
        grid.append(cell);
      }
    }
    if (death !== null) panel.querySelector(".barcode").style.setProperty("--end", death + "%");
    figure.querySelector(".dice-cases").append(panel);
    example.panel = panel;
    example.death = death;
  }

  function render() {
    const t = Number(range.value);
    const label = `${decimal(t)} · p ≥ ${decimal(100 - t)}`;
    figure.querySelector("output").textContent = label;
    range.setAttribute("aria-valuetext", label);
    figure.style.setProperty("--level", t + "%");
    for (const {panel, death} of cases) {
      let count = 0, overlap = 0;
      panel.querySelectorAll(".dice-mask span").forEach(cell => {
        const selected = Number(cell.dataset.p) >= 100 - t;
        cell.classList.toggle("selected", selected);
        if (selected) {
          count++;
          if (cell.classList.contains("target")) overlap++;
        }
      });
      const dice = (2 * overlap / (25 + count)).toFixed(4);
      const score = panel.querySelector("strong");
      if (score.textContent !== dice) score.textContent = dice;
      const state = death === null || t < 5 ? "No hole" : t < death ? "Open hole" : "Hole filled";
      const status = panel.querySelector(".hole-state");
      if (status.textContent !== state) status.textContent = state;
    }
  }
  range.addEventListener("input", render);
  for (const button of figure.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      range.value = button.dataset.level;
      render();
    });
  }
  render();
  figure.hidden = false;
})();
