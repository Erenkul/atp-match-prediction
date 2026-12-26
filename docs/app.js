// ATP Maç Tahmini: build_site.py'nin yazdığı data/*.json dosyalarını okur ve gösterir.
"use strict";

const PAGE_SIZE = 40;
const SURFACE_TR = { Hard: "Sert", Clay: "Toprak", Grass: "Çim", Carpet: "Halı" };
const SURFACE_COLOR = { Hard: "#3b6fb6", Clay: "#c8643b", Grass: "#3f9a4c", Carpet: "#8a6bb8" };
const nf = new Intl.NumberFormat("tr-TR");
const pctf = new Intl.NumberFormat("tr-TR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const $ = (id) => document.getElementById(id);

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function trDate(iso) {
  const [y, m, d] = iso.split("-");
  return `${d}.${m}.${y}`;
}

function rankText(rank) { return rank == null ? "sırasız" : `#${rank}`; }

async function load(name) {
  const res = await fetch(`data/${name}.json`);
  if (!res.ok) throw new Error(`${name}.json yüklenemedi`);
  return res.json();
}

// --- Modelin tarayıcıdaki hali: build_site.py'deki ön işleme ve Logistic Regression ----------
// side: { rank, pts } ve koşullar: { Surface, Court, Series, Round, Tournament, "Best of" }.
function probabilityAWins(model, a, b, conditions) {
  const value = { Rank_A: a.rank, Rank_B: b.rank, Pts_A: a.pts, Pts_B: b.pts };
  let z = model.intercept;
  model.numeric.forEach((col, i) => {
    const v = value[col];
    const missing = v == null || Number.isNaN(v);
    z += model.weights[i] * ((missing ? model.median[i] : v) - model.mean[i]) / model.scale[i];
    z += model.missingWeights[i] * (missing ? 1 : 0);
  });
  // Bilinmeyen ya da belirtilmeyen kategori: one-hot'ta bütün sütunlar sıfır (handle_unknown="ignore").
  for (const [col, weights] of Object.entries(model.categories || {})) {
    const chosen = conditions[col];
    if (chosen != null && weights[chosen] != null) z += weights[chosen];
  }
  if (model.bestOfWeight != null) z += model.bestOfWeight * Number(conditions["Best of"] || 3);
  return 1 / (1 + Math.exp(-z));
}

// Eğitimde A oyuncusu adı alfabede önce gelen oyuncuydu; aynı sıra burada da korunur.
function predictPair(model, one, two, conditions) {
  const oneFirst = one.name.toLocaleLowerCase("en") <= two.name.toLocaleLowerCase("en");
  const [a, b] = oneFirst ? [one, two] : [two, one];
  const pA = probabilityAWins(model, a, b, conditions);
  return oneFirst ? pA : 1 - pA;
}

// "alcaraz", "Alcaraz C", "sinner j." gibi yazılanlardan en iyi oyuncuyu bulur.
const simple = (t) => t.toLocaleLowerCase("tr").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9 ]/g, " ").replace(/\s+/g, " ").trim();
function findPlayer(players, typed) {
  const q = simple(typed);
  if (!q) return null;
  const scored = [];
  for (const p of players) {
    const n = simple(p.name);
    const score = n === q ? 0 : n.startsWith(q) ? 1 : n.split(" ").some((w) => w.startsWith(q)) ? 2 : n.includes(q) ? 3 : -1;
    if (score >= 0) scored.push([score, p.rank == null ? 1e9 : p.rank, p]);
  }
  scored.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  return scored.length ? scored[0][2] : null;
}

// --- Tablo satırı: tahmin, olasılık, gerçek sonuç ---------------------------------------------
function matchRow(m, withEvent) {
  const pickA = m.model === 1;
  const pick = pickA ? m.a : m.b;
  const conf = pickA ? m.pA : 1 - m.pA;
  const winner = m.actual === 1 ? m.a : m.b;
  const right = m.model === m.actual;
  const player = (name, rank, pts) =>
    `<span class="${name === winner ? "win" : ""}">${esc(name)}${name === winner ? " 🏆" : ""}</span>` +
    `<small>${rankText(rank)}${pts != null ? " · " + nf.format(pts) + " puan" : ""}</small>`;
  const event = withEvent
    ? `<td class="event">${esc(m.tournament)}<small><span class="surface-dot" style="background:${SURFACE_COLOR[m.surface] || "#999"}"></span>${esc(SURFACE_TR[m.surface] || m.surface)} · ${esc(m.round)}</small></td>`
    : "";
  return `<tr>
    <td class="when">${trDate(m.date)}</td>${event}
    <td class="players pa">${player(m.a, m.rankA, m.ptsA)}</td>
    <td class="players pb">${player(m.b, m.rankB, m.ptsB)}</td>
    <td class="pick"><small class="lbl">Tahmin </small><span class="pct">%${Math.round(conf * 100)}</span> ${esc(pick)}</td>
    <td class="res"><span class="tag ${right ? "ok" : "no"}">${right ? "✓ Tuttu" : "✗ Tutmadı"}</span>${m.score ? `<small class="muted"><br>${esc(m.score)}</small>` : ""}</td>
  </tr>`;
}

function tableHead(withEvent) {
  return `<thead><tr><th>Tarih</th>${withEvent ? '<th class="event">Turnuva</th>' : ""}<th>Oyuncu</th><th>Oyuncu</th><th>Model tahmini</th><th>Sonuç</th></tr></thead>`;
}

// --- Özet çubukları ----------------------------------------------------------------------------
function bars(el, rows) {
  el.innerHTML = rows.map((r) => `
    <div class="row-bar" title="${nf.format(r.n)} maç">
      <span>${esc(r.label)}</span>
      <div class="track"><div class="fill" style="width:${(r.acc * 100).toFixed(1)}%"></div>${r.rule != null ? `<div class="mark" style="left:${(r.rule * 100).toFixed(1)}%"></div>` : ""}</div>
      <span class="val">${pctf.format(r.acc)}</span>
    </div>`).join("") +
    (rows.some((r) => r.rule != null) ? '<p class="legend"><i style="background:var(--court)"></i>Model<i style="background:var(--clay)"></i>Sıralama kuralı</p>' : "");
}

function groupAccuracy(matches, keyOf, order) {
  const groups = new Map();
  for (const m of matches) {
    const key = keyOf(m);
    if (key == null) continue;
    const g = groups.get(key) || { n: 0, right: 0, rule: 0 };
    g.n++; g.right += m.model === m.actual ? 1 : 0; g.rule += m.rule === m.actual ? 1 : 0;
    groups.set(key, g);
  }
  const keys = order || [...groups.keys()].sort();
  return keys.filter((k) => groups.has(k)).map((k) => {
    const g = groups.get(k);
    return { key: k, n: g.n, acc: g.right / g.n, rule: g.rule / g.n };
  });
}

// --- Başlangıç ---------------------------------------------------------------------------------
async function main() {
  const [cols, model, players, davis, bundle] = await Promise.all([load("matches"), load("model"), load("players"), load("davis"), load("models")]);
  const { models, choices } = bundle;

  // Sütunlu veriyi satırlara çevir; en yeni maç en üstte.
  const matches = cols.date.map((_, i) => Object.fromEntries(Object.keys(cols).map((k) => [k, cols[k][i]])));
  matches.reverse();

  $("stats").innerHTML = [
    [pctf.format(model.accuracy), "modelin test doğruluğu"],
    [pctf.format(model.ruleAccuracy), "\"iyi sıralı kazanır\" kuralı"],
    [nf.format(model.testMatches), "modelin hiç görmediği maç"],
    [`${model.testStart.slice(0, 4)}–${model.testEnd.slice(0, 4)}`, "test dönemi"],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
  $("periodNote").textContent =
    `${trDate(model.testStart)} – ${trDate(model.testEnd)} arası ${nf.format(model.testMatches)} maç. ` +
    `Model ${trDate(model.trainEnd)} tarihine kadarki ${nf.format(model.trainMatches)} maçla eğitildi.`;

  // Kendi maçını dene.
  const COURT_TR = { Indoor: "Kapalı salon", Outdoor: "Açık hava" };
  const ROUND_TR = { "1st Round": "1. tur", "2nd Round": "2. tur", "3rd Round": "3. tur", "4th Round": "4. tur",
    "Quarterfinals": "Çeyrek final", "Semifinals": "Yarı final", "The Final": "Final", "Round Robin": "Grup aşaması" };
  const fill = (sel, values, names, pick) => {
    sel.innerHTML += values.map((v) => `<option value="${esc(v)}"${v === pick ? " selected" : ""}>${esc((names && names[v]) || v)}</option>`).join("");
  };
  fill($("cSurface"), choices.Surface, SURFACE_TR, "Hard");
  fill($("cCourt"), choices.Court, COURT_TR, "Outdoor");
  fill($("cSeries"), choices.Series, null, "ATP250");
  fill($("cRound"), choices.Round, ROUND_TR, "1st Round");
  fill($("cTournament"), choices.Tournament, null, null);

  $("players").innerHTML = players.map((p) => `<option value="${esc(p.name)}">${rankText(p.rank)}</option>`).join("");
  const sides = [{ input: "p1", rank: "r1", pts: "t1", found: "f1" }, { input: "p2", rank: "r2", pts: "t2", found: "f2" }];
  const chosen = [null, null];
  const pickPlayer = (i) => {
    const s = sides[i], p = findPlayer(players, $(s.input).value);
    chosen[i] = p;
    const note = $(s.found);
    if (p) {
      $(s.rank).value = p.rank ?? ""; $(s.pts).value = p.pts ?? "";
      note.textContent = `${p.name} · son maç ${trDate(p.last)}`; note.classList.remove("bad");
    } else {
      note.textContent = $(s.input).value.trim() ? "Bu adla son bir yılda oynamış oyuncu bulunamadı; sıralamayı elle yazabilirsin." : "";
      note.classList.add("bad");
    }
    tryIt();
  };
  const numberOf = (id) => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
  const tryIt = () => {
    const out = $("tryResult");
    const usePoints = $("usePoints").checked, useConditions = $("useConditions").checked;
    $("conditions").hidden = !useConditions;
    document.querySelectorAll('[data-needs="points"]').forEach((el) => { el.hidden = !usePoints; });
    const key = "rank" + (usePoints ? "_points" : "") + (useConditions ? "_conditions" : "");
    const model = models[key];
    $("tryNote").textContent = `Kullanılan model: ${usePoints ? "sıralama + ATP puanı" : "yalnız sıralama"}${useConditions ? " + maç koşulları" : ""} · test doğruluğu ${pctf.format(model.accuracy)}.`;

    const side = (i) => ({
      name: chosen[i] ? chosen[i].name : ($(sides[i].input).value.trim() || `Oyuncu ${i + 1}`),
      rank: numberOf(sides[i].rank), pts: usePoints ? numberOf(sides[i].pts) : null,
    });
    const one = side(0), two = side(1);
    if (one.rank == null || two.rank == null || one.name === two.name) { out.hidden = true; return; }
    const conditions = {
      Surface: $("cSurface").value, Court: $("cCourt").value, Series: $("cSeries").value,
      Round: $("cRound").value, "Best of": $("cBestOf").value, Tournament: $("cTournament").value || null,
    };
    const p = predictPair(model, one, two, conditions);
    const fav = p >= .5 ? one : two, favP = Math.max(p, 1 - p);
    const label = (pl, cls) => `<div class="${cls}">${esc(pl.name)}<small>${rankText(pl.rank)}${pl.pts != null ? " · " + nf.format(pl.pts) + " puan" : ""}</small></div>`;
    out.innerHTML = `
      <div class="duel">${label(one, "")}${label(two, "right-side")}</div>
      <div class="bar"><div class="one" style="width:${(p * 100).toFixed(1)}%">%${Math.round(p * 100)}</div><div class="two" style="width:${((1 - p) * 100).toFixed(1)}%">%${Math.round((1 - p) * 100)}</div></div>
      <p class="verdict">Model <b>${esc(fav.name)}</b> diyor (%${Math.round(favP * 100)}).
        ${favP < .6 ? "Başa baş bir maç: model pek emin değil." : favP > .8 ? "Model bu maçta oldukça emin." : ""}</p>`;
    out.hidden = false;
  };
  sides.forEach((s, i) => {
    $(s.input).addEventListener("input", () => pickPlayer(i));
    $(s.input).addEventListener("change", () => pickPlayer(i));
    [s.rank, s.pts].forEach((id) => $(id).addEventListener("input", tryIt));
  });
  ["usePoints", "useConditions", "cSurface", "cCourt", "cSeries", "cRound", "cBestOf", "cTournament"].forEach((id) => $(id).addEventListener("input", tryIt));
  $("p1").value = "Alcaraz"; $("p2").value = "Sinner"; pickPlayer(0); pickPlayer(1);

  // Davis Cup.
  const davisRight = davis.filter((m) => m.model === m.actual).length;
  $("davisTable").innerHTML = tableHead(false) + "<tbody>" + davis.map((m) => matchRow(m, false)).join("") + "</tbody>" +
    `<tfoot><tr><td colspan="5" class="muted small">${davis.length} maçta ${davisRight} doğru tahmin.</td></tr></tfoot>`;

  // Özetler.
  const surfaces = groupAccuracy(matches, (m) => m.surface, ["Hard", "Clay", "Grass", "Carpet"]);
  bars($("bySurface"), surfaces.map((g) => ({ ...g, label: SURFACE_TR[g.key] || g.key })));
  bars($("byYear"), groupAccuracy(matches, (m) => m.date.slice(0, 4)).map((g) => ({ ...g, label: g.key })));
  const bucket = (m) => { const c = Math.max(m.pA, 1 - m.pA); return c < .6 ? "%50–60" : c < .7 ? "%60–70" : c < .8 ? "%70–80" : c < .9 ? "%80–90" : "%90+"; };
  bars($("byConfidence"), groupAccuracy(matches, bucket, ["%50–60", "%60–70", "%70–80", "%80–90", "%90+"]).map((g) => ({ ...g, label: g.key, rule: null })));

  // Bütün maçlar: süzgeçler ve sayfalar.
  const surfaceSel = $("surface"), yearSel = $("year");
  surfaces.forEach((g) => surfaceSel.insertAdjacentHTML("beforeend", `<option value="${g.key}">${SURFACE_TR[g.key] || g.key}</option>`));
  [...new Set(matches.map((m) => m.date.slice(0, 4)))].forEach((y) => yearSel.insertAdjacentHTML("beforeend", `<option>${y}</option>`));

  let page = 0, filtered = matches;
  const fold = (s) => s.toLocaleLowerCase("tr");
  const apply = () => {
    const q = fold($("q").value.trim()), surface = surfaceSel.value, year = yearSel.value, outcome = $("outcome").value;
    filtered = matches.filter((m) => {
      if (surface && m.surface !== surface) return false;
      if (year && !m.date.startsWith(year)) return false;
      const right = m.model === m.actual;
      if (outcome === "right" && !right) return false;
      if (outcome === "wrong" && right) return false;
      if (outcome === "upset" && (right || Math.max(m.pA, 1 - m.pA) < .7)) return false;
      if (outcome === "beatrule" && !(right && m.rule !== m.actual)) return false;
      return !q || fold(m.a).includes(q) || fold(m.b).includes(q) || fold(m.tournament).includes(q);
    });
    page = 0;
    const right = filtered.filter((m) => m.model === m.actual).length;
    $("filterSummary").textContent = outcome === "upset" || outcome === "wrong"
      ? `${nf.format(filtered.length)} maçta model yanıldı.`
      : filtered.length
      ? `${nf.format(filtered.length)} maç · model ${nf.format(right)} tanesini bildi (${pctf.format(right / filtered.length)})`
      : "Bu süzgeçle maç yok.";
    render();
  };
  const render = () => {
    const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
    const slice = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
    $("allTable").innerHTML = tableHead(true) + "<tbody>" + slice.map((m) => matchRow(m, true)).join("") + "</tbody>";
    $("page").textContent = `${page + 1} / ${pages}`;
    $("prev").disabled = page === 0;
    $("next").disabled = page >= pages - 1;
  };
  ["q", "surface", "year", "outcome"].forEach((id) => $(id).addEventListener("input", apply));
  $("prev").addEventListener("click", () => { page--; render(); $("all").scrollIntoView({ behavior: "smooth" }); });
  $("next").addEventListener("click", () => { page++; render(); $("all").scrollIntoView({ behavior: "smooth" }); });
  apply();
}

main().catch((err) => {
  document.querySelector("main").insertAdjacentHTML("afterbegin", `<p class="card">Veri yüklenemedi: ${esc(err.message)}</p>`);
});
