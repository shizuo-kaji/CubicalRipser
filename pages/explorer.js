// SPDX-License-Identifier: LGPL-3.0-or-later
// Render the same fixed 11 × 11 example as the README. A tile belongs
// to the sublevel set exactly when the threshold reaches its pixel value.
(() => {
  const figure = document.querySelector(".explorer");
  const image = JSON.parse(figure.dataset.image);
  const range = document.querySelector("#threshold");
  const play = figure.querySelector(".play");
  const surface = document.querySelector("#surface");
  const values = document.querySelector("#values");
  const callouts = document.querySelector("#callouts");
  const alive = document.querySelector("#alive");
  const palette = ["", "#1c4acb", "#2668fb", "#3789ff", "#51a6fb", "#6fbbfa",
    "#76ceee", "#85dce9", "", "#8fddd7", "#c1dcea"];
  const cells = [];
  const mesh = [];
  const marks = figure.querySelector(".marks");
  for (let i = 0; i <= 10; i++) {
    const mark = document.createElement("span");
    mark.textContent = i;
    mark.style.left = 10 * i + "%";
    marks.append(mark);
  }
  // Unit steps along projected columns and rows are (27, 15.5) and (-27, 15.5).
  for (let i = 1; i < image.length; i++) {
    mesh.push(`M${320 - 27*i} ${47.5 + 15.5*i}l297 170.5 M${320 + 27*i} ${47.5 + 15.5*i}l-297 170.5`);
  }
  document.querySelector("#mesh").setAttribute("d", mesh.join(""));
  // Row and column numbers match NumPy indexing.
  for (let i = 0; i < image.length; i++) {
    const xy = 34 * i + 17;
    values.insertAdjacentHTML("beforeend", `<text class="index" x="${133 + xy}" y="11">${i}</text>
      <text class="index" x="118" y="${15 + xy + 5}">${i}</text>`);
  }
  image.forEach((row, i) => row.forEach((v, j) => {
    const event = i === 5 && (j === 9 || j === 5);
    const x = 320 + (j - i) * 27;
    const y = 192.5 + (i + j - 10) * 15.5;
    const tile = document.createElementNS(surface.namespaceURI, "use");
    tile.setAttribute("href", event ? "#event-tile" : "#tile");
    tile.setAttribute("transform", `translate(${x} ${y})`);
    tile.style.color = palette[v];
    surface.append(tile);
    const cell = document.createElementNS(values.namespaceURI, "g");
    cell.setAttribute("transform", `translate(${133 + 34*j} ${15 + 34*i})`);
    cell.setAttribute("class", event ? "event" : v > 2 ? "light" : "");
    cell.style.color = palette[v];
    cell.innerHTML = `<rect width="33" height="33" rx="2" fill="#e5ecf4"/>
      <text class="value" x="16.5" y="22">${v}</text>`;
    values.append(cell);
    cells.push({ value: v, tile, cell });
  }));

  function update() {
    const t = Number(range.value);
    for (const { value, tile, cell } of cells) {
      tile.style.display = value <= t ? "" : "none";
      cell.classList.toggle("active", value <= t);
    }
    document.querySelector("#level").value = t;
    const status = t === 0 ? "No pixels yet" : t === 1 ? "Gap open" : t === 2 ?
      "Loop born" : t < 9 ? "One loop" : t === 9 ? "Loop filled" : "All pixels included";
    figure.querySelector(".loop-state").textContent = status;
    range.setAttribute("aria-valuetext", `${t}, ${status}`);
    for (const mark of marks.children) mark.classList.toggle("current", Number(mark.textContent) === t);
    const born = t >= 2, filled = t >= 9;
    // In the birth/death plane the right edge is included and the
    // lower edge excluded, just like the two ends of the slider bar.
    const cut = t * 28;
    alive.setAttribute("width", cut);
    alive.setAttribute("height", 280 - cut);
    document.querySelector("#birth-limit").setAttribute("d", `M${cut} -280V${-cut}`);
    document.querySelector("#death-limit").setAttribute("d", `M0 ${-cut}H${cut}`);
    document.querySelector("#pair").setAttribute("fill", born && !filled ? "#ff6d2e" : "#fff");
    document.querySelector("#birth-test").textContent = born ? `Yes, 2 ≤ ${t}` : `No, 2 > ${t}`;
    document.querySelector("#death-test").textContent = filled ? `No, ${t} ≥ 9` : `Yes, ${t} < 9`;
    const y = t < 6 ? 218 : 192.5;
    const b = t === 0 ? 280 : 254.5;
    callouts.innerHTML = `
      <path d="M320 ${y}V68H162" stroke="white" stroke-width="3" fill="none"/>
      <path d="M320 ${y}V68H162" stroke="#193659" stroke-width="1.25" fill="none"/>
      <circle cx="320" cy="${y}" r="5" fill="${filled ? "#ff652a" : "#fff"}" stroke="#193659" stroke-width="1.7"/>
      <text x="162" y="58" text-anchor="end">Death at 9</text>
      <path d="M428 ${b}V338H514" stroke="white" stroke-width="3" fill="none"/>
      <path d="M428 ${b}V338H514" stroke="#193659" stroke-width="1.25" fill="none"/>
      <circle cx="428" cy="${b}" r="5" fill="${born ? "#ff652a" : "#fff"}" stroke="#193659" stroke-width="1.7"/>
      <text x="522" y="344">Birth at 2</text>`;
  }

  let timer;
  let replay = true;
  function stop() {
    clearInterval(timer);
    timer = null;
    play.classList.remove("playing");
    play.setAttribute("aria-label", "Play thresholds");
  }
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (range.value === range.max || replay) range.value = 0;
    replay = false;
    update();
    play.classList.add("playing");
    play.setAttribute("aria-label", "Pause thresholds");
    timer = setInterval(() => {
      range.stepUp();
      update();
      if (range.value === range.max) stop();
    }, 850);
  });
  range.addEventListener("input", () => { replay = false; stop(); update(); });
  for (const button of figure.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => {
      for (const view of figure.querySelectorAll("[data-view]")) {
        view.setAttribute("aria-pressed", view === button);
        document.getElementById(view.dataset.view).toggleAttribute("hidden", view !== button);
      }
      const scene = figure.querySelector(".scene");
      const flat = button.dataset.view === "values";
      const diagram = button.dataset.view === "interval";
      document.querySelector("#image-note").hidden = diagram;
      document.querySelector("#diagram-note").hidden = !diagram;
      document.querySelector("#scene-title").textContent = diagram ? "H₁ diagram and interval" :
        flat ? "Pixel values in array order" : "Thresholded image";
      scene.classList.toggle("numbered", flat);
      scene.setAttribute("viewBox", flat ? "98 -6 444 415" : "0 0 640 404");
    });
  }
  document.addEventListener("visibilitychange", stop);
  update();
  figure.querySelector(".interactive").hidden = false;
  figure.querySelector(".fallback").hidden = true;
})();
