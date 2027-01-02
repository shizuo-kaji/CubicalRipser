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
    let shown = 0, included = "", excluded = "";
    for (const [birth, death, count] of data[construction]) {
      // Round caps give point markers in the original intensity coordinates.
      const point = `M${birth} ${death}h0`;
      if (death - birth >= minimum) {
        included += point;
        shown += count;
      } else {
        excluded += point;
      }
    }
    panel.querySelector("#included").setAttribute("d", included);
    panel.querySelector("#excluded").setAttribute("d", excluded);
    panel.querySelector("#cutoff").setAttribute("d", minimum > 1 ?
      `M0 ${minimum}L${255 - minimum} 255` : "");
    panel.querySelector("#minimum").value = minimum;
    panel.querySelector("#count").value = shown.toLocaleString("en-US") + (shown === 1 ? " loop" : " loops");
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
