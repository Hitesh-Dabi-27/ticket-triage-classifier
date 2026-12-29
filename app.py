import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load("model.joblib")
THRESHOLD = 0.40

UI_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ticket Triage Studio</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #111827;
      --panel-2: #0f172a;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #2563eb;
      --ok: #22c55e;
      --warn: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top, #13203d 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 28px;
      border-bottom: 1px solid var(--border);
      background: rgba(11, 16, 32, 0.85);
      backdrop-filter: blur(8px);
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; letter-spacing: 0.2px; }
    .dot { width: 9px; height: 9px; border-radius: 999px; background: var(--ok); box-shadow: 0 0 10px var(--ok); }
    .meta { display: flex; flex-wrap: wrap; gap: 8px; font-family: var(--mono); font-size: 12px; color: var(--muted); }
    .chip { padding: 5px 12px; border-radius: 999px; background: var(--panel); border: 1px solid var(--border); }

    .container {
      max-width: 1280px;
      margin: 34px auto;
      padding: 0 24px;
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 24px;
    }
    @media (max-width: 920px) { .container { grid-template-columns: 1fr; } }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 26px;
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.38);
      display: flex;
      flex-direction: column;
    }
    .card-title {
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.9px;
      color: var(--muted);
      margin: 0 0 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .presets { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }
    .preset-btn {
      font-family: var(--mono);
      font-size: 12.5px;
      padding: 8px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      cursor: pointer;
    }
    .preset-btn:hover { border-color: var(--accent); color: var(--accent); }

    textarea {
      width: 100%;
      min-height: 240px;
      resize: vertical;
      padding: 18px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      font-family: var(--mono);
      font-size: 14.5px;
      line-height: 1.65;
      outline: none;
    }
    textarea:focus { border-color: var(--accent); }

    .actions {
      margin-top: 18px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .hint { font-family: var(--mono); font-size: 12.5px; color: var(--muted); }
    .btn-row { display: flex; gap: 12px; }
    button.primary {
      padding: 12px 22px;
      border-radius: 10px;
      border: 0;
      background: linear-gradient(135deg, var(--accent-2), var(--accent));
      color: #fff;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
    }
    button.ghost {
      padding: 12px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--muted);
      font-size: 14px;
      cursor: pointer;
    }

    .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 20px; }
    .kpi {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 16px;
      min-height: 92px;
    }
    .kpi .label { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi .val { margin-top: 10px; font-family: var(--mono); font-size: 19px; font-weight: 700; }

    .meter-wrap { margin-bottom: 20px; }
    .meter-head { display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); margin-bottom: 8px; font-family: var(--mono); }
    .meter { height: 12px; border-radius: 999px; background: var(--panel-2); overflow: hidden; border: 1px solid var(--border); }
    .meter > div { height: 100%; width: 0%; background: linear-gradient(90deg, var(--warn), var(--accent), var(--ok)); transition: width 0.25s ease; }

    pre {
      margin: 0;
      padding: 18px;
      border-radius: 12px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: #93c5fd;
      font-family: var(--mono);
      font-size: 13.5px;
      line-height: 1.6;
      overflow-x: auto;
      min-height: 210px;
      flex: 1;
    }
    .badge-ok { color: var(--ok); }
    .badge-warn { color: var(--warn); }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="dot"></span>
      <span>Ticket Triage Studio</span>
    </div>
    <div class="meta">
      <span class="chip">POST /predict</span>
      <span class="chip">TF-IDF + LogReg</span>
      <span class="chip">threshold: 0.40</span>
    </div>
  </header>

  <main class="container">
    <section class="card">
      <div class="card-title">
        <span>Input Payload</span>
        <span id="latency" class="hint">ready</span>
      </div>
      <div class="presets">
        <button class="preset-btn" onclick="setSample('Refund not received after cancellation')">Billing</button>
        <button class="preset-btn" onclick="setSample('App crashes when opening settings')">Bug</button>
        <button class="preset-btn" onclick="setSample('Cannot reset my password link expired')">Account</button>
        <button class="preset-btn" onclick="setSample('Add keyboard shortcuts for triage')">Feature</button>
      </div>
      <textarea id="ticket">Refund not received after cancellation</textarea>
      <div class="actions">
        <span class="hint">Ctrl + Enter to run</span>
        <div class="btn-row">
          <button class="ghost" onclick="clearBox()">Clear</button>
          <button class="primary" onclick="runPredict()">Classify Ticket</button>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-title">
        <span>Inference Output</span>
        <span id="statusCode" class="hint">200 OK</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="label">Predicted</div>
          <div class="val" id="predVal">—</div>
        </div>
        <div class="kpi">
          <div class="label">Raw Label</div>
          <div class="val" id="rawVal">—</div>
        </div>
        <div class="kpi">
          <div class="label">Confidence</div>
          <div class="val" id="confVal">—</div>
        </div>
      </div>
      <div class="meter-wrap">
        <div class="meter-head">
          <span>Confidence Bar</span>
          <span id="barPct">0%</span>
        </div>
        <div class="meter"><div id="barFill"></div></div>
      </div>
      <pre id="jsonOut">{ "status": "waiting for request" }</pre>
    </section>
  </main>

  <script>
    const ta = document.getElementById("ticket");
    function setSample(txt) { ta.value = txt; runPredict(); }
    function clearBox() { ta.value = ""; }
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runPredict();
    });

    async function runPredict() {
      const text = ta.value.trim();
      if (!text) return;
      const t0 = performance.now();
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const ms = Math.round(performance.now() - t0);
      const data = await res.json();

      document.getElementById("latency").textContent = `${ms} ms`;
      document.getElementById("statusCode").textContent = `${res.status} ${res.ok ? "OK" : "ERR"}`;

      const predEl = document.getElementById("predVal");
      predEl.textContent = data.predicted_label ?? "Error";
      predEl.className = "val " + (data.predicted_label === "Needs Review" ? "badge-warn" : "badge-ok");

      document.getElementById("rawVal").textContent = data.raw_label ?? "—";
      const conf = Number(data.confidence ?? 0);
      document.getElementById("confVal").textContent = conf.toFixed(3);
      const pct = Math.min(100, Math.max(0, Math.round(conf * 100)));
      document.getElementById("barPct").textContent = `${pct}%`;
      document.getElementById("barFill").style.width = `${pct}%`;
      document.getElementById("jsonOut").textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return UI_HTML

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    probs = model.predict_proba([text])[0]
    best_idx = probs.argmax()
    confidence = float(probs[best_idx])
    label = str(model.classes_[best_idx])

    final_label = label if confidence >= THRESHOLD else "Needs Review"
    return jsonify({
        "predicted_label": final_label,
        "raw_label": label,
        "confidence": round(confidence, 3),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)
