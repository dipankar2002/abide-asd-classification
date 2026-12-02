"""Local browser GUI: upload a processed CC200 ROI time-series and estimate ASD/TD patterns.

The app binds only to 127.0.0.1, processes uploads in memory, and does not save
them. Train the NYU-held-out model first with codes/train_demo_model.py.
"""
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/demo_cc200_svm.joblib"
DATASET_PATH = ROOT / "outputs/data/cc200_fmri/dataset.npz"
PCP_DIR = ROOT / "data/sample_timeseries"
HOST, PORT = "127.0.0.1", 8765

PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABIDE fMRI pattern estimate</title><style>
body{margin:0;background:#f2f5f8;color:#17212c;font:16px/1.5 system-ui,Segoe UI,sans-serif}.top{background:#123a63;color:#fff;padding:22px max(18px,calc((100vw - 900px)/2))}.top h1{margin:0;font-size:28px}.top p{margin:4px 0 0;color:#dcebf8}.wrap{max-width:900px;margin:24px auto;padding:0 16px}.box{background:#fff;border:1px solid #dce4ec;border-radius:12px;padding:20px;margin:14px 0;box-shadow:0 2px 9px #123a630c}.drop{border:2px dashed #9bb2c8;border-radius:10px;padding:26px;text-align:center;background:#f9fbfd}.btn{display:inline-block;background:#1d6fa5;color:white;border:0;border-radius:7px;padding:10px 15px;font:inherit;font-weight:650;cursor:pointer}.btn:disabled{opacity:.55}.secondary{background:#218477}.file{margin:14px 0}.result{display:none;border-left:5px solid #27866f;background:#eff9f5;padding:16px;border-radius:8px;margin-top:16px}.result.bad{border-color:#bf5b53;background:#fff4f2}.prediction{font-size:26px;font-weight:750}.prob-grid{display:grid;grid-template-columns:1fr auto;gap:8px 14px;align-items:center;margin:18px 0 10px}.prob-label{font-weight:650}.prob-value{font-size:20px;font-weight:750;font-variant-numeric:tabular-nums}.bar{grid-column:1/-1;height:12px;border-radius:999px;background:#e5ebf0;overflow:hidden;margin-top:-5px;margin-bottom:5px}.bar span{display:block;height:100%;border-radius:999px;background:#23866f}.bar.td span{background:#557ca8}.warn{background:#fff7df;border-left:4px solid #d2a120;padding:12px 14px;border-radius:5px}.small{font-size:13px;color:#5d6c7b}.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}details{margin-top:15px}code{background:#edf1f5;padding:2px 5px;border-radius:4px}footer{font-size:13px;color:#657382;padding:8px 2px 25px}
</style></head><body><div class="top"><h1>ABIDE fMRI pattern estimate</h1><p>Upload one preprocessed CC200 resting-state fMRI file</p></div>
<main class="wrap"><section class="box"><h2>Test a participant</h2><p>The model reads a processed ROI time-series file and predicts ASD-like or TD-like. It does not accept raw MRI scans. For a generalization demo, use a participant from the NYU site, which was held out when this demo model was trained.</p>
<div class="drop"><b>Select a file</b><div class="small">Accepted: .1D, .txt, or .csv · 200 ROI columns, time points in rows</div><input class="file" id="file" type="file" accept=".1D,.txt,.csv,text/plain,text/csv"></div>
<div class="actions"><button class="btn" id="predict" onclick="predictFile()">Predict uploaded file</button><button class="btn secondary" id="sample" onclick="sample()">Try one held-out NYU example</button></div>
<div id="status" class="small" aria-live="polite"></div><div id="result" class="result"></div></section>
<section class="box"><h2>What file should I use?</h2><ol><li>Use a processed ABIDE PCP file whose name ends in <code>_rois_cc200.1D</code>.</li><li>Its rows are time points and its 200 columns are the CC200 brain-region signals.</li><li>For the example button, the app chooses an ABIDE NYU participant. The demo model was trained without NYU data.</li></ol>
<details><summary>Can I upload a raw .nii or .nii.gz scan?</summary><p>No. Raw scans need the fMRI preprocessing and CC200 parcellation steps first. This demo accepts already processed regional time-series only. T1 anatomical scans are not used by this demo model.</p></details></section>
<div class="warn"><b>Important:</b> this is an educational research prototype, not a diagnostic tool. A single example does not establish accuracy. The supported aggregate result is the held-out-site evaluation across all sites, reported separately in the project results.</div>
<footer>Local-only app: upload data is processed in memory and not saved by the server. The percentages are calibrated model estimates, not a diagnosis or an individual’s clinical probability.</footer></main>
<script>
async function send(path,payload){let r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});let j=await r.json();if(!r.ok)throw new Error(j.error||'Request failed');return j}
function show(j){const d=document.getElementById('result');d.style.display='block';d.className='result'+(j.correct===false?' bad':'');const pa=Number(j.probability_asd),pt=Number(j.probability_td);let extra=j.actual?`<p>Reference label: <b>${j.actual}</b> · Example site: ${j.site}</p><p>${j.correct?'This example was classified correctly.':'This example was misclassified.'}</p>`:'';d.innerHTML=`<div class="small">Model estimate</div><div class="prediction">The model leans toward: ${j.prediction}</div><div class="prob-grid"><div class="prob-label">ASD-like pattern</div><div class="prob-value">${(pa*100).toFixed(1)}%</div><div class="bar"><span style="width:${(pa*100).toFixed(1)}%"></span></div><div class="prob-label">Typical-development (TD)-like pattern</div><div class="prob-value">${(pt*100).toFixed(1)}%</div><div class="bar td"><span style="width:${(pt*100).toFixed(1)}%"></span></div></div><p><b>How to read this:</b> these percentages show how the calibrated model distributes its estimate between the two ABIDE groups. They are not the chance that a person has ASD, and they are not a diagnosis.</p><p>File: ${j.filename||'held-out example'} · ${j.n_timepoints} time points · ${j.n_rois} brain regions</p>${extra}<p class="small">${j.note||''}</p>`}
async function predictFile(){let f=document.getElementById('file').files[0];if(!f){alert('Choose a processed .1D/.txt/.csv file first.');return}busy(true,'Reading and checking the file…');try{show(await send('/predict',{text:await f.text(),filename:f.name}));status('Prediction complete.')}catch(e){status(e.message,true)}finally{busy(false)}}
async function sample(){busy(true,'Loading one NYU participant that was excluded from model training…');try{show(await send('/sample',{}));status('Held-out example complete.')}catch(e){status(e.message,true)}finally{busy(false)}}
function busy(v,msg){document.getElementById('predict').disabled=v;document.getElementById('sample').disabled=v;status(msg)}function status(s,bad=false){let e=document.getElementById('status');e.textContent=s;e.style.color=bad?'#a6332c':''}
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, content_type):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        self._send(404, "Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path not in ("/predict", "/sample"):
            return self._send(404, json.dumps({"error": "Not found"}), "application/json")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 20_000_000:
                raise ValueError("File is too large (maximum upload is 20 MB).")
            payload = json.loads(self.rfile.read(size) or b"{}")
            if self.path == "/sample":
                result = self._predict_sample()
            else:
                result = self._predict_text(payload.get("text", ""),
                                            {"filename": Path(payload.get("filename", "uploaded file")).name})
            self._send(200, json.dumps(result), "application/json; charset=utf-8")
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}), "application/json; charset=utf-8")

    def _predict_text(self, text, extra=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The uploaded file is empty.")
        # PCP files are whitespace-delimited; also permit comma-separated CSV.
        try:
            ts = np.loadtxt(io.StringIO(text), comments="#", dtype=np.float64)
        except ValueError:
            ts = np.loadtxt(io.StringIO(text), delimiter=",", comments="#", dtype=np.float64)
        if ts.ndim == 1:
            raise ValueError("Expected rows of time points and 200 ROI columns; got one row/vector.")
        if ts.shape[1] != 200:
            raise ValueError(f"Expected 200 CC200 ROI columns; found {ts.shape[1]} columns.")
        if ts.shape[0] < 70:
            raise ValueError(f"Only {ts.shape[0]} time points found; at least 70 are required.")
        if not np.isfinite(ts).all():
            raise ValueError("The file contains missing or non-numeric values.")
        ok_roi = (np.std(ts, axis=0) > 1e-6).mean()
        if ok_roi < 0.95:
            raise ValueError("At least 95% of ROI columns must have non-constant values.")
        corr = np.corrcoef(ts, rowvar=False)
        # nilearn ConnectivityMeasure(vectorize=True) stores the strict lower
        # triangle in row-major order. Keep the same order used to train the model.
        edge_idx = np.tril_indices(200, k=-1)
        x = np.nan_to_num(corr[edge_idx], nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
        calibrated = MODEL["probability_model"]
        probabilities = calibrated.predict_proba(x)[0]
        asd_index = int(np.flatnonzero(calibrated.classes_ == 1)[0])
        p_asd = float(probabilities[asd_index])
        p_td = 1.0 - p_asd
        prediction = "ASD-like pattern" if p_asd >= 0.5 else "typical-development-like pattern (TD)"
        result = {"prediction": prediction, "probability_asd": p_asd,
                  "probability_td": p_td, "n_timepoints": int(ts.shape[0]),
                  "n_rois": int(ts.shape[1]),
                  "note": "Calibrated model estimates; not a diagnosis or an individual's clinical probability."}
        if extra:
            result.update(extra)
        return result

    def _predict_sample(self):
        d = np.load(DATASET_PATH, allow_pickle=True)
        ids, sites, labels = d["sub_id"], d["site"].astype(str), d["y"].astype(int)
        indices = np.flatnonzero(sites == "NYU")
        if not len(indices):
            raise ValueError("No NYU example found in the processed cohort.")
        # Fixed first eligible ID: avoids choosing a favorable example by hand.
        i = int(indices[np.argmin(ids[indices])])
        sid = int(ids[i])
        files = sorted(PCP_DIR.glob(f"*_{sid:07d}_rois_cc200.1D"))
        if not files:
            raise ValueError(f"No local CPAC CC200 time-series found for NYU subject {sid}.")
        text = files[0].read_text(errors="strict")
        yhat = self._predict_text(text)
        actual = "ASD" if labels[i] == 1 else "TD"
        predicted = "ASD" if yhat["probability_asd"] >= 0.5 else "TD"
        yhat.update({"actual": actual, "site": "NYU (held out during model training)",
                     "filename": files[0].name,
                     "correct": predicted == actual,
                     "note": "One fixed NYU example; all NYU participants were excluded from model training."})
        return yhat

    def log_message(self, fmt, *args):
        return


def main():
    global MODEL
    if not MODEL_PATH.exists():
        raise SystemExit("Model file is missing. Run: /home/avilash/aiml/bin/python codes/train_demo_model.py")
    MODEL = joblib.load(MODEL_PATH)
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"Prediction GUI is running at {url}. Press Ctrl+C to stop.", flush=True)
    threading.Timer(0.8, lambda: webbrowser.open_new_tab(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("Stopping prediction GUI.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
