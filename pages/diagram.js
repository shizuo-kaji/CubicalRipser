// SPDX-License-Identifier: LGPL-3.0-or-later
// A row stores a distinct (birth, death) pair and its multiplicity. Filtering
// the displayed intervals does not change the original filtration.
(() => {
  const panel = document.querySelector(".diagram");
  const data = JSON.parse(document.querySelector("#bonsai-pairs").textContent);
  const range = panel.querySelector("input");
  const buttons = panel.querySelectorAll("[data-construction]");
  let construction = "V";
  function plot() {
    const minimum = Number(range.value);
    let included = "", excluded = "";
    for (const [key, pairs] of Object.entries(data)) {
      let shown = 0;
      for (const [birth, death, count] of pairs) {
        const keep = death - birth >= minimum;
        if (keep) shown += count;
        if (key !== construction) continue;
        // Round caps give point markers in the original intensity coordinates.
        const point = `M${birth} ${death}h0`;
        if (keep) included += point;
        else excluded += point;
      }
      const label = shown.toLocaleString("en-US");
      document.getElementById("loops-" + key).textContent = label;
      if (key === construction) {
        panel.querySelector("#count").value = key + " · " + label + (shown === 1 ? " loop" : " loops");
      }
    }
    panel.querySelector("#included").setAttribute("d", included);
    panel.querySelector("#excluded").setAttribute("d", excluded);
    panel.querySelector("#cutoff").setAttribute("d", minimum > 1 ?
      `M0 ${minimum}L${255 - minimum} 255` : "");
    panel.querySelector("#minimum").value = minimum;
    range.style.setProperty("--progress", (minimum - 1) / (range.max - 1) * 100 + "%");
  }
  range.addEventListener("input", plot);
  for (const button of buttons) {
    button.addEventListener("click", () => {
      construction = button.dataset.construction;
      for (const b of buttons) b.setAttribute("aria-pressed", b === button);
      plot();
    });
  }
  panel.hidden = false;
  plot();
})();
