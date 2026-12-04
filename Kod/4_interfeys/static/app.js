// ChurnGuard - interfeys mantig'i
const $ = id => document.getElementById(id);
const api = (url, opts) => fetch(url, opts).then(r => r.json());
const F = Charts.fmt;
const COLOR = { "Past": "#26a69a", "O'rta": "#ffa726", "Yuqori": "#e53935" };
const CLS = { "Past": "low", "O'rta": "mid", "Yuqori": "high" };
const CONTRACT = { "Month-to-month": "Oyma-oy", "One year": "1 yillik", "Two year": "2 yillik" };
const PAGES = [
  ["Bosh sahifa", "Abonentlar bazasining umumiy holati"],
  ["Mijozni tekshirish", "Bitta abonentning ketish xavfi, sabablari va tavsiya"],
  ["Xavfli mijozlar", "Ushlab qolish kampaniyasi uchun abonentlar ro'yxati"],
  ["Kampaniya foydasi", "Kampaniyaning iqtisodiy hisob-kitobi"],
  ["Model haqida", "Modellar natijalari va metodologiya"],
  ["Jonli monitoring", "Yangi abonentlar fayli kelishi bilan avtomatik tozalash va baholash"],
];
let S = null, GROUP = "Yuqori";
const debounce = (fn, ms = 200) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

document.querySelectorAll("#menu a").forEach(a => a.onclick = () => show(+a.dataset.p));
function show(i) {
  document.querySelectorAll(".page").forEach((p, j) => p.classList.toggle("on", i == j));
  document.querySelectorAll("#menu a").forEach(a => a.classList.toggle("on", +a.dataset.p == i));
  [$("title").textContent, $("subtitle").textContent] = PAGES[i];
  history.replaceState(null, "", "#" + i);
  if (i == 2) loadCustomers();
  if (i == 3) eco();
  if (i == 1 && !$("result")._done) predict();
  if (i == 5) loadLive(true);
}

// ---------------- jonli monitoring (avtomatik rejim) ----------------
let LIVE_STAMP = null;
function toast(html) { const t = $("toast"); t.innerHTML = html; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 5000); }

function renderLive(d) {
  const next = d.demo.find(x => !x.yuklangan);
  $("demoBtn").disabled = !next;
  $("demoBtn").textContent = next ? `▶ Demo: "${next.nom.replace("abonentlar_", "").replace(".csv", "")}" faylini yuborish` : "✓ Barcha demo oylar yuborilgan";
  $("demoBtn").dataset.name = next ? next.nom : "";
  const g = d.guruhlar, last = d.jurnal.find(e => e.roc_auc);
  $("lKpis").innerHTML = [
    ["#f3e5f5", "👥", F(d.jami, 0), "baholangan abonent"],
    ["#ffebee", "⚠️", F(g["Yuqori"], 0), "yuqori xavfli abonent"],
    ["#fce4ec", "💸", F(d.xavf_ostidagi_daromad, 0) + " $", "xavf ostidagi oylik daromad"],
    ["#e8f5e9", "🎯", last ? F(last.roc_auc, 3) : "—", last ? `model aniqligi (ROC-AUC, ${last.fayl.replace("abonentlar_", "").replace(".csv", "")})` : "aniqlik: natijali fayl kelganda"],
  ].map(([bg, ic, b, t]) => `<div class="kpi"><div class="ic" style="background:${bg}">${ic}</div><div><b>${b}</b><span>${t}</span></div></div>`).join("");
  $("lSub").textContent = d.jami ? `Yangilandi: ${d.yangilandi.slice(11)} · kampaniya (yuqori xavf): ${F(d.kampaniya.kontaktlar, 0)} kontakt, kutilgan sof foyda ${F(d.kampaniya.sof_foyda, 0)} $` : "Hali yangi ma'lumot yo'q — demo tugmasini bosing yoki fayl yuklang";
  Charts.donut($("cLiveDonut"), { items: ["Past", "O'rta", "Yuqori"].map(k => ({ label: k + " xavf", value: g[k] || 0, color: COLOR[k] })), centerLabel: "abonent" });
  $("lState").innerHTML = `Holat: <span class="ok">● avtomatik rejim yoqilgan</span><br>Navbatda: <b>${d.kutilmoqda}</b> fayl · o'rtacha ketish ehtimoli: <b>${F(d.ortacha_ehtimol * 100, 1)} %</b>`;
  $("tRisk").innerHTML = "<thead><tr><th>Mijoz ID</th><th>Ehtimol</th><th>Oylik to'lov</th><th>Asosiy sabablar</th></tr></thead><tbody>" +
    (d.eng_xavfli.length ? d.eng_xavfli.map(c => `<tr><td><b>${c.customerID}</b></td><td><span class="badge b-${CLS[c.risk]}">${F(c.churn_prob * 100, 1)} %</span></td><td>${F(c.MonthlyCharges, 2)} $</td><td class="reasons">${c.sabablar}</td></tr>`).join("")
      : `<tr><td colspan="4" style="color:var(--muted)">Ma'lumot kutilmoqda</td></tr>`) + "</tbody>";
  const red = v => v ? `<span class="bad">${v}</span>` : "0";
  $("tLog").innerHTML = "<thead><tr><th>Fayl</th><th>Vaqt</th><th>Abonent</th><th>Takror</th><th>Bo'sh</th><th>Noto'g'ri</th><th>Yozuv xatosi</th><th>Yuqori xavf</th><th>Aniqlik</th></tr></thead><tbody>" +
    (d.jurnal.length ? d.jurnal.map(e => e.holat == "muvaffaqiyatli"
      ? `<tr><td><b>${e.fayl}</b></td><td>${e.vaqt.slice(11)}</td><td>${e.abonentlar}${e.yangilangan_abonent ? ` (${e.yangilangan_abonent} yangilandi)` : ""}</td><td>${red(e.takrorlar)}</td><td>${red(e.nan)}</td><td>${red(e.notogri_qiymat)}</td><td>${red(e.tuzatilgan_yozuvlar)}</td><td>${e.yuqori_xavf}</td><td>${e.roc_auc ? `<span class="ok">AUC ${F(e.roc_auc, 3)}</span>` : "—"}</td></tr>`
      : `<tr><td><b>${e.fayl}</b></td><td>${e.vaqt.slice(11)}</td><td colspan="7"><span class="bad">✗ ${e.xabar}</span></td></tr>`).join("")
      : `<tr><td colspan="9" style="color:var(--muted)">Hali fayl kelmagan</td></tr>`) + "</tbody>";
}

async function loadLive(force) {
  const d = await api("/api/live");
  if (force || d.yangilandi != LIVE_STAMP) {
    if (LIVE_STAMP && !force && d.jurnal[0]) toast(`🔄 Yangi fayl avtomatik ishlandi: <b>${d.jurnal[0].fayl}</b>`);
    LIVE_STAMP = d.yangilandi; renderLive(d);
  }
}

async function sendLive(url, body) {
  ["demoBtn", "resetBtn"].forEach(id => $(id).disabled = true);
  const d = await fetch(url, { method: "POST", body }).then(r => r.json());
  LIVE_STAMP = d.yangilandi; renderLive(d); $("resetBtn").disabled = false;
  const n = d.natija;
  if (n) toast(n.holat == "muvaffaqiyatli"
    ? `✓ <b>${n.fayl}</b>: ${n.abonentlar} abonent baholandi · tozalandi: ${n.takrorlar} takror, ${n.nan} bo'sh, ${n.notogri_qiymat} noto'g'ri, ${n.tuzatilgan_yozuvlar} yozuv xatosi${n.roc_auc ? ` · aniqlik AUC ${F(n.roc_auc, 3)}` : ""}`
    : `✗ ${n.fayl}: ${n.xabar}`);
}
$("demoBtn").onclick = () => sendLive(`/api/demo?name=${encodeURIComponent($("demoBtn").dataset.name)}`);
$("resetBtn").onclick = () => sendLive("/api/reset");
$("drop").onclick = () => $("file").click();
$("file").onchange = () => { const f = $("file").files[0]; if (f) sendLive(`/api/upload?name=${encodeURIComponent(f.name)}`, f); $("file").value = ""; };
["dragover", "dragleave", "drop"].forEach(ev => $("drop").addEventListener(ev, e => {
  e.preventDefault(); $("drop").classList.toggle("over", ev == "dragover");
  if (ev == "drop" && e.dataTransfer.files[0]) { const f = e.dataTransfer.files[0]; sendLive(`/api/upload?name=${encodeURIComponent(f.name)}`, f); }
}));
setInterval(() => { if ($("p5").classList.contains("on")) loadLive(); }, 5000);

async function predictRaw(b) {
  return api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
}

// ---------------- bosh sahifa ----------------
function dashboard() {
  const best = S.modellar.find(m => m.model == S.eng_yaxshi_model), high = S.guruhlar.find(g => g.risk == "Yuqori");
  $("chip").textContent = `${S.eng_yaxshi_model} · ROC-AUC ${best.roc_auc.toFixed(3)}`;
  const k = [
    ["#f3e5f5", "👥", F(S.jami, 0), "jami abonent", 2],
    ["#fce4ec", "📉", F(S.ketish_ulushi, 1) + " %", "haqiqiy ketish ulushi", 4],
    ["#ffebee", "⚠️", F(high.mijozlar, 0), "yuqori xavfli abonent →", 2],
    ["#e8f5e9", "🎯", F(best["recall@0.5"] * 100, 0) + " %", "ketuvchilarni topish (recall) →", 4],
  ];
  $("kpis").innerHTML = k.map(([bg, ic, b, t, p]) => `<div class="kpi" onclick="show(${p})"><div class="ic" style="background:${bg}">${ic}</div><div><b>${b}</b><span>${t}</span></div></div>`).join("");

  Charts.donut($("cDonut"), {
    items: S.guruhlar.map(g => ({ label: g.risk + " xavf", value: g.mijozlar, color: COLOR[g.risk], key: g.risk })),
    centerLabel: "abonent", hint: "Bosing — ro'yxat ochiladi",
    onClick: i => { setGroup(S.guruhlar[i].risk); show(2); },
  });
  const top = S.shap.slice(0, 8);
  Charts.bars($("cShap"), {
    horizontal: true, labels: top.map(x => x.nom),
    series: [{ name: "O'rtacha ta'sir (|SHAP|)", data: top.map(x => x.mean_abs_shap), color: "#ab47bc" }],
    note: () => "Qancha katta bo'lsa, omil bashoratga shuncha ko'p ta'sir qiladi",
  });
  Charts.bars($("cGroups"), {
    labels: S.guruhlar.map(g => g.risk + " xavf"),
    series: [{ name: "Haqiqiy ketish", data: S.guruhlar.map(g => g.haqiqiy_ketish_foizi), colors: S.guruhlar.map(g => COLOR[g.risk]) }],
    vfmt: v => F(v, 1) + " %", yfmt: v => F(v, 0) + "%",
    note: i => `${F(S.guruhlar[i].mijozlar, 0)} abonent · o'rtacha oylik to'lov ${F(S.guruhlar[i].oylik_tolov, 0)} $. Bosing — ro'yxat`,
    onClick: i => { setGroup(S.guruhlar[i].risk); show(2); },
  });

  const quick = debounce(async () => {
    $("qTv").textContent = $("qT").value; $("qMv").textContent = $("qM").value;
    const r = await predictRaw({ tenure: +$("qT").value, MonthlyCharges: +$("qM").value, contract: $("qC").value, internet: $("qI").value });
    $("qP").textContent = F(r.ehtimol * 100, 1) + "%"; $("qP").style.color = COLOR[r.guruh];
    $("qG").innerHTML = `<span class="badge b-${CLS[r.guruh]}">${r.guruh} xavf</span>`;
    $("qR").textContent = "Asosiy sabab: " + r.sabablar[0].nom.toLowerCase() + (r.sabablar[0].ta_sir > 0 ? " (xavfni oshiradi)" : " (xavfni kamaytiradi)");
  }, 120);
  ["qC", "qI", "qT", "qM"].forEach(id => $(id).addEventListener("input", quick));
  quick();
}

// ---------------- mijozni tekshirish ----------------
function example(risky) {
  const v = risky ? [3, 95, "Month-to-month", "Fiber optic", 0, 0, 1, 1, 1, 0, 0] : [48, 55, "Two year", "DSL", 1, 1, 0, 0, 0, 1, 1];
  [$("tenure").value, $("mc").value, $("contract").value, $("internet").value] = v;
  ["tech", "sec", "pap", "ech", "sen", "par", "dep"].forEach((id, i) => $(id).checked = !!v[4 + i]);
  $("tV").textContent = v[0]; $("mV").textContent = v[1];
  predict();
}

async function predict() {
  const r = await predictRaw({
    tenure: +$("tenure").value, MonthlyCharges: +$("mc").value, contract: $("contract").value, internet: $("internet").value,
    tech_support: $("tech").checked, online_security: $("sec").checked, paperless: $("pap").checked,
    electronic_check: $("ech").checked, senior: $("sen").checked, partner: $("par").checked, dependents: $("dep").checked,
  });
  const max = Math.max(...r.sabablar.map(s => Math.abs(s.ta_sir)));
  $("result")._done = true;
  $("result").innerHTML = `<h3>Natija</h3><p class="sub">Model: ${S.eng_yaxshi_model}</p>
    <div class="gauge" id="cGauge"></div>
    <div style="text-align:center;margin:6px 0 12px"><span class="badge b-${CLS[r.guruh]}" style="font-size:.9rem;padding:6px 16px">${r.guruh} xavf</span></div>
    <div style="font-weight:700;margin-bottom:4px">Asosiy sabablar</div>
    ${r.sabablar.map(s => `<div class="reason"><span class="nm">${s.nom}</span><div class="bar" style="width:110px"><i style="width:${100 * Math.abs(s.ta_sir) / max}%;background:${s.ta_sir > 0 ? "#e53935" : "#26a69a"}"></i></div><span class="${s.ta_sir > 0 ? "up" : "down"}">${s.ta_sir > 0 ? "▲ oshiradi" : "▼ kamaytiradi"}</span></div>`).join("")}
    <div class="advice">💡 <b>Tavsiya:</b> ${r.tavsiya}</div>`;
  Charts.gauge($("cGauge"), { value: r.ehtimol, color: COLOR[r.guruh], label: "ketish ehtimoli" });
}

// ---------------- xavfli mijozlar ----------------
function setGroup(g) {
  GROUP = g;
  document.querySelectorAll("#seg button").forEach(b => b.classList.toggle("on", b.dataset.g == g));
}
document.querySelectorAll("#seg button").forEach(b => b.onclick = () => { setGroup(b.dataset.g); loadCustomers(); });
$("q").addEventListener("input", debounce(() => loadCustomers()));

async function loadCustomers() {
  const r = await api(`/api/customers?guruh=${encodeURIComponent(GROUP)}&limit=200&qidiruv=${encodeURIComponent($("q").value)}`);
  $("count").textContent = `${F(r.jami, 0)} ta abonent topildi${r.jami > 200 ? " · eng xavfli 200 tasi ko'rsatilgan" : ""}`;
  $("tCust").innerHTML = "<thead><tr><th>Mijoz ID</th><th>Ketish ehtimoli</th><th>Xavf</th><th>Oylik to'lov</th><th>Muddat</th><th>Shartnoma</th></tr></thead><tbody>" +
    r.royxat.map(c => `<tr><td><b>${c.customerID}</b></td>
      <td><div style="display:flex;align-items:center;gap:8px"><div class="bar" style="width:110px"><i style="width:${c.churn_prob * 100}%;background:${COLOR[c.risk]}"></i></div>${F(c.churn_prob * 100, 1)} %</div></td>
      <td><span class="badge b-${CLS[c.risk]}">${c.risk}</span></td><td>${F(c.MonthlyCharges, 2)} $</td><td>${c.tenure} oy</td><td>${CONTRACT[c.Contract] || c.Contract}</td></tr>`).join("") + "</tbody>";
}

// ---------------- kampaniya foydasi ----------------
const eco = debounce(async () => {
  const v = id => +$(id).value;
  $("thrV").textContent = v("thr").toFixed(2); $("monV").textContent = v("mon"); $("marV").textContent = v("mar"); $("costV").textContent = v("cost"); $("sucV").textContent = v("suc");
  const r = await api(`/api/economics?chegara=${v("thr")}&oylar=${v("mon")}&marja=${v("mar") / 100}&xarajat=${v("cost")}&muvaffaqiyat=${v("suc") / 100}`);
  const t = r.tanlangan;
  $("ecoSub").textContent = `Eng foydali chegara: ${r.eng_yaxshi.chegara.toFixed(2)} → sof foyda ${F(r.eng_yaxshi.sof_foyda, 0)} $`;
  $("ecoOut").innerHTML = [[F(t.kontaktlar, 0), "qamrab olinadigan abonent"], [F(t.xarajat, 0) + " $", "xarajat"], [F(t.sof_foyda, 0) + " $", "sof foyda"], [F(t.roi, 0) + " %", "ROI"]]
    .map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
  const xs = r.egri.map(e => e.chegara.toFixed(2));
  Charts.line($("cEco"), {
    labels: xs, padL: 60, min: Math.min(0, ...r.egri.map(e => e.sof_foyda)),
    series: [{ name: "Sof foyda", data: r.egri.map(e => e.sof_foyda), color: "#7b1fa2", width: 2.5, fill: true }],
    marker: xs.indexOf(v("thr").toFixed(2)), yfmt: x => F(x / 1000, 0) + "k", vfmt: x => F(x, 0) + " $",
    tfmt: l => "Chegara " + l, clickable: true,
    onClick: i => { $("thr").value = xs[i]; eco(); },
  });
}, 80);
["thr", "mon", "mar", "cost", "suc"].forEach(id => $(id).addEventListener("input", eco));

// ---------------- model haqida ----------------
function models() {
  const m = S.modellar;
  Charts.bars($("cModels"), {
    labels: m.map(x => x.model), yfmt: v => v.toFixed(2),
    series: [{ name: "ROC-AUC", data: m.map(x => x.roc_auc), colors: m.map(x => x.model == S.eng_yaxshi_model ? "#7b1fa2" : "#ce93d8") },
             { name: "PR-AUC", data: m.map(x => x.pr_auc), color: "#f48fb1" }],
    vfmt: v => v.toFixed(3),
  });
  $("tModels").innerHTML = "<thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Recall</th><th>Precision</th></tr></thead><tbody>" +
    m.map(x => `<tr class="${x.model == S.eng_yaxshi_model ? "best" : ""}"><td>${x.model == S.eng_yaxshi_model ? "🏆 " : ""}${x.model}</td><td>${x.roc_auc.toFixed(3)}</td><td>${x.pr_auc.toFixed(3)}</td><td>${x["f1@0.5"].toFixed(3)}</td><td>${x["recall@0.5"].toFixed(3)}</td><td>${x["precision@0.5"].toFixed(3)}</td></tr>`).join("") + "</tbody>";
}

window.addEventListener("load", async () => {
  S = await api("/api/summary");
  const i = Number(location.hash.slice(1)) || 0;
  show(i);
  dashboard();
  models();
});
