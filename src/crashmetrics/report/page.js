// One clock for the page: the time cursor of every chart, the picture of the
// model, and the values under the pointer. Nothing here loads or sends data.
(() => {
  "use strict";
  const root = document.documentElement;
  const all = (q, at = document) => [...at.querySelectorAll(q)];
  const one = (q, at = document) => at.querySelector(q);
  const end = Number(root.dataset.end) || 0;
  const clock = (t) => `${t.toFixed(Number(root.dataset.decimals) || 1)} ms`;
  const WIDTH = 20000, HEIGHT = 10000;
  const tip = one("#tip");
  root.classList.add("js");

  // --- The clock -------------------------------------------------------------

  const films = all(".film").map((f) => ({
    times: f.dataset.times.split(",").map(Number),
    images: all("img", f),
  }));
  const tracks = all(".plot.tracks");
  const slider = one(".track input");
  const readouts = all(".clock");
  const follow = one(".follow");
  let now = end;

  function nearest(times, t) {
    let best = 0;
    times.forEach((v, i) => {
      if (Math.abs(v - t) < Math.abs(times[best] - t)) best = i;
    });
    return best;
  }

  function setTime(t) {
    now = Math.min(Math.max(t, 0), end);
    root.style.setProperty("--t", `${((100 * now) / end).toFixed(3)}%`);
    films.forEach((film, i) => {
      const k = nearest(film.times, now);
      film.images.forEach((img, j) => img.classList.toggle("on", j === k));
      if (i === 0 && follow) one("img", follow).src = film.images[k].src;
    });
    readouts.forEach((r) => { r.textContent = clock(now); });
    for (const plot of tracks) {
      for (const line of curves(plot)) {
        const x = at(line, now, line.x), y = at(line, now, line.y);
        line.dot.hidden = !Number.isFinite(x);
        line.dot.style.left = `${100 * share(x, plot.dataset.left, plot.dataset.right)}%`;
        line.dot.style.bottom = `${100 * share(y, plot.dataset.low, plot.dataset.high)}%`;
      }
    }
    if (slider) slider.value = now;
  }

  function user(t) {
    root.classList.add("timed");
    setTime(t);
  }

  if (slider) slider.addEventListener("input", () => { stop(); user(Number(slider.value)); });
  all("[data-t]").forEach((b) => b.addEventListener("click", () => { stop(); user(Number(b.dataset.t)); }));

  const play = one(".play");
  let running = 0;
  function stop() {
    if (!running) return;
    cancelAnimationFrame(running);
    running = 0;
    play.textContent = "Play";
  }
  if (play) {
    play.addEventListener("click", () => {
      if (running) return stop();
      const from = now >= end - 1e-6 ? 0 : now;
      const began = performance.now();
      play.textContent = "Stop";
      const step = (instant) => {
        // The whole crash in six seconds.
        const t = from + ((instant - began) / 6000) * end;
        user(t);
        if (t >= end) { running = 1; return stop(); }
        running = requestAnimationFrame(step);
      };
      running = requestAnimationFrame(step);
    });
  }

  if (follow && films.length && "IntersectionObserver" in window) {
    new IntersectionObserver(([e]) => { follow.hidden = e.isIntersecting; })
      .observe(one(".films"));
  }

  // --- Values under the pointer ------------------------------------------------

  const share = (v, a, b) => (v - Number(a)) / (Number(b) - Number(a));
  // Without the minus of a rounded zero.
  const fixed = (v, digits) => v.toFixed(Number(digits)).replace(/^-(?=[0.]+$)/, "");

  // The points of the curves: time t, value y, and x: the time, or what the
  // chart is drawn over.
  function curves(plot) {
    if (plot.curves) return plot.curves;
    const low = Number(plot.dataset.low), high = Number(plot.dataset.high);
    const left = Number(plot.dataset.left || 0), right = Number(plot.dataset.right || end);
    // The run first: the baseline is drawn first, to lie behind it.
    const paths = all(".line", plot);
    paths.sort((a, b) => a.classList.contains("base") - b.classList.contains("base"));
    plot.curves = paths.map((path) => {
      const x = [], y = [];
      for (const piece of path.getAttribute("d").split("M").slice(1)) {
        const n = piece.match(/-?\d+/g).map(Number);
        let a = n[0], b = n[1];
        if (x.length) { x.push(x[x.length - 1]); y.push(NaN); }
        for (let i = 0; i < n.length; i += 2) {
          if (i) { a += n[i]; b += n[i + 1]; }
          x.push(left + (a / WIDTH) * (right - left));
          y.push(high - (b / HEIGHT) * (high - low));
        }
      }
      const colour = path.classList[1];
      const line = { name: path.dataset.name, colour, step: path.classList.contains("step"), x, y, t: x };
      if (path.dataset.t) {
        let sum = 0;
        line.t = path.dataset.t.split(" ").map((d) => ((sum += Number(d)) / WIDTH) * end);
        line.dot = element("i", undefined, `dot moving ${colour}`);
        plot.append(line.dot);
      }
      return line;
    });
    return plot.curves;
  }

  // What a curve has at a time: its value, or its place across.
  function at(line, time, of = line.y) {
    const { t } = line;
    const n = t.length;
    if (!n || time < t[0] - 0.01 * end || time > t[n - 1] + 0.01 * end) return NaN;
    let a = 0, b = n - 1;
    while (b - a > 1) {
      const m = (a + b) >> 1;
      if (t[m] <= time) a = m; else b = m;
    }
    if (line.step) return time >= t[b] ? of[b] : of[a];
    const span = t[b] - t[a];
    const part = span > 0 ? Math.min(Math.max((time - t[a]) / span, 0), 1) : 0;
    return of[a] + part * (of[b] - of[a]);
  }

  // The time at the pointer. On a curve over the crush: that of the nearest point.
  function timeAt(plot, e) {
    const box = plot.getBoundingClientRect();
    const across = (e.clientX - box.left) / box.width;
    if (!tracks.includes(plot)) return across * end;
    const up = (box.bottom - e.clientY) / box.height;
    const { left, right, low, high } = plot.dataset;
    let best = Infinity, time = now;
    for (const line of curves(plot)) {
      line.t.forEach((t, i) => {
        const d = Math.hypot((share(line.x[i], left, right) - across) * box.width,
          (share(line.y[i], low, high) - up) * box.height);
        if (d < best) { best = d; time = t; }
      });
    }
    return time;
  }

  function place(x, y) {
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${x + 16 + w > innerWidth - 8 ? Math.max(8, x - w - 16) : x + 16}px`;
    tip.style.top = `${Math.min(Math.max(8, y - h / 2), innerHeight - h - 8)}px`;
  }

  function element(name, text, css) {
    const e = document.createElement(name);
    if (text !== undefined) e.textContent = text;
    if (css) e.className = css;
    return e;
  }

  function tell(plot, x, y) {
    const { unit, digits, acrossUnit, acrossDigits } = plot.dataset;
    tip.replaceChildren(element("b", clock(now)));
    for (const line of curves(plot)) {
      const v = at(line, now);
      const row = element("div");
      let text = Number.isFinite(v) ? `${fixed(v, digits)}${unit ? ` ${unit}` : ""}` : "–";
      if (line.dot && Number.isFinite(v)) {
        text += ` at ${fixed(at(line, now, line.x), acrossDigits)} ${acrossUnit}`;
      }
      row.append(element("i", undefined, `k ${line.colour}`), element("b", text), element("span", line.name));
      tip.append(row);
    }
    place(x, y);
  }

  const hide = () => { tip.hidden = true; };
  for (const plot of all(".plot")) {
    const move = (e) => {
      stop();
      user(timeAt(plot, e));
      tell(plot, e.clientX, e.clientY);
    };
    plot.addEventListener("pointermove", move);
    plot.addEventListener("pointerdown", move);
    plot.addEventListener("pointerleave", hide);
    plot.addEventListener("blur", hide);
    plot.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!step) return;
      e.preventDefault();
      stop();
      user(now + step * (e.shiftKey ? 0.1 : 0.01) * end);
      const box = (curves(plot)[0]?.dot || plot).getBoundingClientRect();
      const x = tracks.includes(plot) ? box.right : box.left + (now / end) * box.width;
      tell(plot, x, box.top + box.height / 2);
    });
    // The plotted points as a file, for a spreadsheet.
    const save = element("button", "CSV", "save");
    save.type = "button";
    save.title = "Save the points of this chart as a CSV file";
    save.addEventListener("click", () => {
      const lines = curves(plot);
      const { unit, digits, across, acrossUnit, acrossDigits } = plot.dataset;
      const quote = (s) => `"${s.trim().replaceAll('"', '""')}"`;
      const columns = lines.flatMap((l) => [
        ...(l.dot ? [[`${l.name} ${across} ${acrossUnit}`, l, l.x, acrossDigits]] : []),
        [`${l.name} ${unit}`, l, l.y, digits],
      ]);
      const rows = [["time_ms", ...columns.map(([name]) => quote(name))].join(",")];
      const times = [...new Set(lines.flatMap((l) => l.t.map((v) => Number(v.toPrecision(6)))))].sort((a, b) => a - b);
      for (const t of times) {
        rows.push([t, ...columns.map(([, l, of, places]) => {
          const v = at(l, t, of);
          return Number.isFinite(v) ? fixed(v, Number(places) + 1) : "";
        })].join(","));
      }
      const link = element("a");
      link.href = URL.createObjectURL(new Blob([rows.join("\r\n")], { type: "text/csv" }));
      link.download = `${document.title} ${plot.dataset.title}.csv`.replace(/[^\w .()-]+/g, "_");
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    });
    const caption = one("figcaption", plot.parentElement);
    caption.append(save);
    if (!one(".keys", caption)) save.style.marginLeft = "auto";
  }

  for (const item of all("[data-tip]")) {
    const show = (x, y) => {
      const [head, ...rest] = item.dataset.tip.split("\n");
      tip.replaceChildren(element("b", head), ...rest.map((r) => element("p", r)));
      place(x, y);
    };
    item.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
    item.addEventListener("focus", () => {
      const box = item.getBoundingClientRect();
      show(box.right, box.top + box.height / 2);
    });
    item.addEventListener("pointerleave", hide);
    item.addEventListener("blur", hide);
  }

  // The intrusion map: the value at the pointer.
  for (const map of all(".probe[data-values]")) {
    const raw = atob(map.dataset.values);
    const w = Number(map.dataset.w), h = Number(map.dataset.h);
    const value = (i) => {
      const v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
      return v > 32767 ? v - 65536 : v;
    };
    map.addEventListener("pointermove", (e) => {
      const box = map.getBoundingClientRect();
      const i = Math.min(Math.max(Math.floor(((e.clientX - box.left) / box.width) * w), 0), w - 1);
      const j = Math.min(Math.max(Math.floor(((e.clientY - box.top) / box.height) * h), 0), h - 1);
      const v = value(j * w + i);
      if (v === -32768) return hide();
      tip.replaceChildren(element("b", `${fixed(v / 10, 0)} mm`));
      place(e.clientX, e.clientY);
    });
    map.addEventListener("pointerleave", hide);
  }
  addEventListener("scroll", hide, { passive: true });

  // --- Tables: sort by a column --------------------------------------------------

  for (const table of all("table.sort")) {
    const heads = all("thead th", table);
    const body = one("tbody", table);
    const value = (row, j) => {
      const cell = row.cells[j];
      if (cell.dataset.v !== undefined) return Number(cell.dataset.v);
      const n = parseFloat(cell.textContent);
      return cell.classList.contains("n") ? (Number.isFinite(n) ? n : -1e300) : cell.textContent;
    };
    heads.forEach((head, j) => head.addEventListener("click", () => {
      const down = head.getAttribute("aria-sort") !== "descending";
      heads.forEach((h) => h.removeAttribute("aria-sort"));
      head.setAttribute("aria-sort", down ? "descending" : "ascending");
      const rows = [...body.rows].map((row) => [value(row, j), row]);
      rows.sort(([a], [b]) => (typeof a === "string" ? a.localeCompare(b) : a - b) * (down ? -1 : 1));
      body.append(...rows.map(([, row]) => row));
    }));
  }

  // --- Contents ----------------------------------------------------------

  const links = new Map(all(".rail a[href^='#']").map((a) => [a.hash.slice(1), a]));
  if ("IntersectionObserver" in window) {
    const seen = new Set();
    const watch = new IntersectionObserver((entries) => {
      entries.forEach((e) => (e.isIntersecting ? seen.add(e.target.id) : seen.delete(e.target.id)));
      const first = [...links.keys()].find((id) => seen.has(id));
      if (first) links.forEach((a, id) => a.classList.toggle("here", id === first));
    }, { rootMargin: "-10% 0px -60% 0px" });
    links.forEach((_, id) => { const s = document.getElementById(id); if (s) watch.observe(s); });
  }
  setTime(end);
})();
