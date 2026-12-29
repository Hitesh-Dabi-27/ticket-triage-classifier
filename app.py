import time
from flask import Flask, jsonify, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_THRESHOLD = 0.25

SEED_TICKETS = [
    ("Refund not received after cancellation", "Billing"),
    ("Charged twice on monthly invoice", "Billing"),
    ("Need GST invoice for subscription payment", "Billing"),
    ("App crashes with 500 error on export", "Bug"),
    ("Dashboard charts fail to load on Chrome", "Bug"),
    ("Save button freezes when editing notes", "Bug"),
    ("Cannot login after password reset", "Account"),
    ("Two-factor authentication code not working", "Account"),
    ("Need to update workspace owner email", "Account"),
    ("Add dark mode support for reports", "Feature"),
    ("Allow CSV bulk upload for contacts", "Feature"),
    ("Support Slack webhooks for alerts", "Feature"),
]

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
texts, labels = zip(*SEED_TICKETS)
pipeline.fit(list(texts), list(labels))

app = Flask(__name__)

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TicketAI Studio</title>
  <style>
    :root {
      --bg: #060a12;
      --sidebar: #0c121e;
      --card: #0e1626;
      --card-2: #121d33;
      --border: #1e2d47;
      --text: #e6edf7;
      --muted: #8fa1bd;
      --accent: #ef4444;
      --blue: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
    }
    .sidebar {
      width: 290px;
      flex-shrink: 0;
      background: var(--sidebar);
      border-right: 1px solid var(--border);
      padding: 22px 18px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .brand-row { display: flex; align-items: center; gap: 10px; }
    .logo {
      width: 28px; height: 28px; border-radius: 8px;
      background: radial-gradient(circle at 30% 30%, #fb7185, #e11d48);
      display: grid; place-items: center; font-weight: 800; font-size: 13px; color: #fff;
    }
    .brand-title { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
    .brand-sub { font-size: 10px; letter-spacing: 0.14em; color: var(--muted); text-transform: uppercase; margin-top: 2px; }
    .divider { height: 1px; background: var(--border); }
    .sec-title { font-size: 13px; font-weight: 700; margin-bottom: 10px; display: flex; align-items: center; justify-content: space-between; }
    .lbl { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .help { font-size: 12px; color: var(--muted); line-height: 1.45; margin-top: 8px; }
    .radio-group { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
    .radio-item { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--text); cursor: pointer; }
    .radio-item input { accent-color: var(--accent); }
    .info-list { display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
    .info-row strong { color: var(--text); }
    .info-row span { color: var(--muted); }
    .main {
      flex: 1;
      padding: 24px 30px 44px;
      overflow-y: auto;
    }
    .topbar {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 18px; gap: 12px; flex-wrap: wrap;
    }
    .pill-row { display: flex; gap: 8px; flex-wrap: wrap; }
    .pill {
      font-size: 12px; font-family: ui-monospace, monospace;
      color: var(--muted); background: var(--card); border: 1px solid var(--border);
      padding: 5px 11px; border-radius: 8px;
    }
    .hero {
      background: linear-gradient(125deg, #101d38 0%, #0b1324 55%, #17152c 100%);
      border: 1px solid #263b63;
      border-radius: 18px;
      padding: 28px 30px;
      margin-bottom: 22px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    }
    .hero-tag { font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--blue); font-weight: 700; margin-bottom: 10px; }
    .hero h1 { margin: 0 0 8px; font-size: 32px; letter-spacing: -0.03em; display: flex; align-items: center; gap: 12px; }
    .hero p { margin: 0; color: var(--muted); font-size: 14px; }
    .workspace-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 10px; }
    .workspace-head h2 { margin: 0; font-size: 18px; }
    .presets { display: flex; gap: 8px; flex-wrap: wrap; }
    .preset {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 12px; font-size: 12px; cursor: pointer;
    }
    .preset:hover { border-color: var(--blue); }
    .drop-card {
      background: var(--card);
      border: 1.5px dashed #2d4369;
      border-radius: 16px;
      padding: 22px;
      margin-bottom: 20px;
    }
    textarea {
      width: 100%; min-height: 130px; resize: vertical;
      background: #070c16; color: var(--text); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px; font-size: 14px; font-family: inherit; outline: none;
    }
    textarea:focus { border-color: var(--blue); }
    .actions { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; flex-wrap: wrap; gap: 10px; }
    .btn-row { display: flex; gap: 10px; }
    .btn-ghost {
      background: transparent; color: var(--muted); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px 16px; font-weight: 600; cursor: pointer;
    }
    .btn-primary {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      color: #fff; border: 0; border-radius: 10px; padding: 10px 20px; font-weight: 600; cursor: pointer;
    }
    .grid-2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 18px; }
    @media (max-width: 1020px) {
      body { flex-direction: column; }
      .sidebar { width: 100%; border-right: 0; border-bottom: 1px solid var(--border); }
      .grid-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 16px; padding: 20px;
    }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }
    .tile { background: var(--card-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .tile-l { font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }
    .tile-v { font-size: 20px; font-weight: 700; font-family: ui-monospace, monospace; color: var(--ok); }
    .tile-v.warn { color: var(--warn); }
    .bar-top { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
    .bar { height: 9px; border-radius: 999px; background: #070c16; border: 1px solid var(--border); overflow: hidden; margin-bottom: 16px; }
    .fill { height: 100%; width: 0%; background: linear-gradient(90deg, #f59e0b, #22c55e); transition: width 0.25s; }
    pre {
      margin: 0; background: #070c16; border: 1px solid var(--border);
      border-radius: 12px; padding: 14px; color: #7dd3fc; font-size: 12.5px; overflow-x: auto;
    }
    .history { display: flex; flex-direction: column; gap: 10px; max-height: 295px; overflow-y: auto; }
    .hist-item {
      background: var(--card-2); border: 1px solid var(--border); border-radius: 11px;
      padding: 11px 13px; display: flex; justify-content: space-between; gap: 12px; align-items: center;
      cursor: pointer;
    }
    .hist-item:hover { border-color: var(--blue); }
    .hist-txt { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .tag {
      font-size: 11px; font-family: ui-monospace, monospace; padding: 3px 8px; border-radius: 999px;
      background: rgba(34, 197, 94, 0.14); color: var(--ok); border: 1px solid rgba(34, 197, 94, 0.35); flex-shrink: 0;
    }
    .tag.warn { background: rgba(245, 158, 11, 0.14); color: var(--warn); border-color: rgba(245, 158, 11, 0.35); }
    .foot { text-align: center; color: var(--muted); font-size: 12px; margin-top: 28px; }
  </style>
</head>
<body>
  <aside class="sidebar">
    <div class="brand-row">
      <div class="logo">T</div>
      <div>
        <div class="brand-title">TicketAI</div>
        <div class="brand-sub">Support Triage Platform</div>
      </div>
    </div>

    <div class="divider"></div>

    <div>
      <div class="sec-title"><span>Routing Settings</span></div>
      <div class="lbl"><span>Confidence Threshold</span><span id="thrVal">{{ threshold }}</span></div>
      <input id="thrSlider" type="range" min="0.10" max="0.90" step="0.05" value="{{ threshold }}" oninput="onThresholdChange()">
      <div class="help">Higher threshold means fewer auto-routes and more <strong>Needs Review</strong> fallbacks.</div>
    </div>

    <div>
      <div class="lbl"><span>Input Mode</span></div>
      <div class="radio-group">
        <label class="radio-item"><input type="radio" name="mode" value="single" checked> Single Ticket Text</label>
        <label class="radio-item"><input type="radio" name="mode" value="batch"> Batch Lines (1 per line)</label>
      </div>
    </div>

    <div class="divider"></div>

    <div>
      <div class="sec-title"><span>Model Information</span></div>
      <div class="info-list">
        <div class="info-row"><strong>Model:</strong> <span>TF-IDF + LogReg</span></div>
        <div class="info-row"><strong>Runtime:</strong> <span>Scikit-learn Pipeline</span></div>
        <div class="info-row"><strong>Features:</strong> <span>Unigrams + Bigrams</span></div>
        <div class="info-row"><strong>Classes:</strong> <span>Billing, Bug, Account, Feature</span></div>
      </div>
    </div>
  </aside>

  <main class="main">
    <div class="topbar">
      <div class="pill-row">
        <span class="pill" id="statusPill">200 OK</span>
        <span class="pill" id="latencyPill">0 ms</span>
      </div>
      <div class="pill-row">
        <span class="pill">POST /predict</span>
        <span class="pill">Flask + Sklearn</span>
      </div>
    </div>

    <section class="hero">
      <div class="hero-tag">AI Powered Support Routing</div>
      <h1>Ticket Triage Studio</h1>
      <p>Classify, route, and inspect confidence scores for incoming support tickets in real time.</p>
    </section>

    <div class="workspace-head">
      <h2>Triage Workspace</h2>
      <div class="presets">
        <button class="preset" onclick="usePreset('Billing')">Billing</button>
        <button class="preset" onclick="usePreset('Bug')">Bug</button>
        <button class="preset" onclick="usePreset('Account')">Account</button>
        <button class="preset" onclick="usePreset('Feature')">Feature</button>
      </div>
    </div>

    <section class="drop-card">
      <textarea id="ticketInput">Refund not received after cancellation</textarea>
      <div class="actions">
        <span class="help" style="margin:0;">Tip: Press <strong>Ctrl + Enter</strong> to classify immediately.</span>
        <div class="btn-row">
          <button class="btn-ghost" onclick="clearInput()">Clear</button>
          <button class="btn-primary" onclick="runPredict()">Classify Ticket</button>
        </div>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <div class="metrics">
          <div class="tile"><div class="tile-l">Predicted</div><div id="predVal" class="tile-v">-</div></div>
          <div class="tile"><div class="tile-l">Raw Label</div><div id="rawVal" class="tile-v" style="color:#e6edf7">-</div></div>
          <div class="tile"><div class="tile-l">Confidence</div><div id="confVal" class="tile-v" style="color:#e6edf7">0.000</div></div>
        </div>
        <div class="bar-top"><span>Confidence Bar</span><span id="pctVal">0%</span></div>
        <div class="bar"><div id="barFill" class="fill"></div></div>
        <pre id="jsonOut">{ "status": "ready" }</pre>
      </div>

      <div class="card">
        <div class="sec-title"><span>Recent Predictions</span><span id="histCount" class="help" style="margin:0;">0 items</span></div>
        <div id="historyList" class="history"></div>
      </div>
    </section>

    <div class="foot">TICKETAI TRIAGE SYSTEM • Powered by Flask • Scikit-learn • TF-IDF</div>
  </main>

  <script>
    const PRESETS = {
      Billing: "Refund not received after cancellation",
      Bug: "Export button throws 500 error on dashboard",
      Account: "Two-factor authentication code not working",
      Feature: "Please add dark mode and Slack webhooks"
    };
    const historyData = [];

    function getThreshold() {
      return parseFloat(document.getElementById("thrSlider").value);
    }

    function onThresholdChange() {
      document.getElementById("thrVal").textContent = getThreshold().toFixed(2);
      runPredict();
    }

    function usePreset(k) {
      document.getElementById("ticketInput").value = PRESETS[k];
      runPredict();
    }

    function clearInput() {
      document.getElementById("ticketInput").value = "";
      document.getElementById("jsonOut").textContent = '{ "status": "cleared" }';
    }

    function renderHistory() {
      const box = document.getElementById("historyList");
      document.getElementById("histCount").textContent = historyData.length + " items";
      box.innerHTML = historyData.map((item, idx) => `
        <div class="hist-item" onclick="loadHistory(${idx})">
          <div class="hist-txt">${item.text}</div>
          <span class="tag ${item.predicted_label === 'Needs Review' ? 'warn' : ''}">${item.predicted_label}</span>
        </div>
      `).join("");
    }

    function loadHistory(idx) {
      const item = historyData[idx];
      if (!item) return;
      document.getElementById("ticketInput").value = item.text;
      applyResult(item);
    }

    function applyResult(data) {
      document.getElementById("statusPill").textContent = "200 OK";
      document.getElementById("latencyPill").textContent = Math.round(data.latency_ms) + " ms";

      const predEl = document.getElementById("predVal");
      predEl.textContent = data.predicted_label;
      predEl.className = "tile-v" + (data.predicted_label === "Needs Review" ? " warn" : "");

      document.getElementById("rawVal").textContent = data.raw_label;
      document.getElementById("confVal").textContent = Number(data.confidence).toFixed(3);

      const pct = Math.max(0, Math.min(100, Math.round(data.confidence * 100)));
      document.getElementById("pctVal").textContent = pct + "%";
      document.getElementById("barFill").style.width = pct + "%";
      document.getElementById("jsonOut").textContent = JSON.stringify(data, null, 2);
    }

    async function runPredict() {
      const rawText = document.getElementById("ticketInput").value;
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const threshold = getThreshold();

      const lines = mode === "batch"
        ? rawText.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean)
        : [rawText.trim()];

      if (!lines.length || !lines[0]) return;

      document.getElementById("statusPill").textContent = "RUNNING...";
      const results = [];
      for (const line of lines) {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: line, threshold })
        });
        const data = await res.json();
        results.push({ text: line, ...data });
      }

      const latest = results[results.length - 1];
      applyResult(latest);
      if (mode === "batch") {
        document.getElementById("jsonOut").textContent = JSON.stringify(results, null, 2);
      }

      for (const r of results) {
        historyData.unshift(r);
        if (historyData.length > 15) historyData.pop();
      }
      renderHistory();
    }

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runPredict();
    });

    runPredict();
  </script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(HTML_PAGE, threshold=f"{DEFAULT_THRESHOLD:.2f}")


@app.post("/predict")
def predict_ticket():
    t0 = time.perf_counter()
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))

    if not text:
        return jsonify({
            "predicted_label": "Needs Review",
            "raw_label": "None",
            "confidence": 0.0,
            "threshold": threshold,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }), 200

    probs = pipeline.predict_proba([text])[0]
    idx = int(probs.argmax())
    raw_label = str(pipeline.classes_[idx])
    confidence = float(probs[idx])
    predicted_label = raw_label if confidence >= threshold else "Needs Review"

    return jsonify({
        "confidence": round(confidence, 3),
        "predicted_label": predicted_label,
        "raw_label": raw_label,
        "threshold": threshold,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
