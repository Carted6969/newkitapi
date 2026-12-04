import json, mimetypes, os, random, re, time
from urllib.parse import unquote, urlparse
import requests
from flask import Flask, Response, jsonify, request, stream_with_context

app = Flask(__name__)

API = "https://arpeggi.io/api/v2"
JOBS_URL = f"{API}/ml-inference-jobs"
PROJ_URL = f"{API}/projects"
VOICES_URL = f"{API}/ml-voice-models"
MAX_BYTES = 15 * 1024 * 1024
UA = "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
PRESETS = {"default": ("1477747", "Default Voice"), "juniper": ("2071799", "Juniper - Polished Pop")}
HOSTS = (".r2.cloudflarestorage.com", ".amazonaws.com", ".cloudfront.net", ".storage.googleapis.com", ".kits.ai", ".arpeggi.io")
PENDING = ("running", "queued", "pending", "processing", "starting")


def body():
    d = request.get_json(silent=True)
    if isinstance(d, dict):
        return d
    try:
        p = json.loads(request.get_data(as_text=True) or "{}")
        return p if isinstance(p, dict) else {}
    except Exception:
        return {}


def get_token(d=None):
    t = str((d or {}).get("token") or os.environ.get("KITS_TOKEN") or "").strip()
    return t[7:].strip() if t.lower().startswith("bearer ") else t


def kits_hdr(tok):
    return {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://app.kits.ai",
        "Referer": "https://app.kits.ai/",
        "User-Agent": UA,
    }


def num_id(raw):
    s = str(raw or "").strip()
    if not s or s.lower() == "latest":
        return ""
    m = re.search(r"(?:projectId|jobId)=(\d+)", s) or re.search(r"(\d{4,})", s)
    return m.group(1) if m else ""


def find_url(obj):
    if isinstance(obj, str) and obj.startswith("http") and ".json" not in obj.lower().split("?")[0]:
        return obj
    if isinstance(obj, dict):
        for k in ("url", "signedUrl", "downloadUrl", "fileUrl", "src", "presignedUrl", "href"):
            v = obj.get(k)
            if isinstance(v, str) and v.startswith("http") and ".json" not in v.lower().split("?")[0]:
                return v
        for v in obj.values():
            u = find_url(v)
            if u:
                return u
    if isinstance(obj, list):
        for i in obj:
            u = find_url(i)
            if u:
                return u
    return None


def job_audio(job):
    for k in ("lossyOutputFile", "outputFile", "lossyRecombinedAudioFile", "recombinedAudioFile"):
        u = find_url(job.get(k))
        if u:
            return u
    for k, v in job.items():
        kl = k.lower()
        if k not in ("inputFile", "backingAudioFile", "voiceModel", "metadata") and "pitch" not in kl:
            if any(w in kl for w in ("output", "lossy", "recombined", "converted")):
                u = find_url(v)
                if u:
                    return u
    return None


def safe_mp3(job):
    orig = (job.get("metadata") or {}).get("originalInputFileName") or f"kits_{job.get('id')}"
    base = re.sub(r"\.[^.]+$", "", str(orig))
    return re.sub(r"[^a-zA-Z0-9._-]", "_", base) + "_kits.mp3"


def ready_payload(job, voice_name=""):
    if not job_audio(job):
        dbg = {k: str(v)[:60] for k, v in job.items() if any(w in k.lower() for w in ("file", "url", "out", "lossy"))}
        return {"ok": False, "error": f"No audio URL found. Keys: {json.dumps(dbg)[:220]}"}, 502
    base = request.url_root.rstrip("/")
    if base.startswith("http://") and not base.startswith("http://127.0.0.1"):
        base = "https://" + base[7:]
    pid = job.get("projectId") or ""
    q = f"id={job.get('id')}" + (f"&pid={pid}" if pid else "")
    vm = ((job.get("voiceModel") or {}).get("title")) or voice_name or "Kits.ai Voice"
    return {
        "ok": True,
        "done": True,
        "job_id": job.get("id"),
        "project_id": pid,
        "voice_name": vm,
        "filename": safe_mp3(job),
        "duration_sec": round((job.get("audioDurationMs") or 0) / 1000, 1),
        "download_url": f"{base}/api/kits-proxy?{q}",
    }, 200


def fetch_job(jid, hdr, pid=""):
    last_err = None
    queries = []
    if pid:
        queries.append({"projectId": str(pid), "orderBy": "createdAt", "order": "desc", "preloadVoiceModel": "true", "perPage": "20", "page": "1"})
    queries.append({"orderBy": "createdAt", "order": "desc", "preloadVoiceModel": "true", "perPage": "25", "page": "1"})
    for params in queries:
        r = requests.get(JOBS_URL, params=params, headers=hdr, timeout=(4, 8))
        if r.status_code == 401:
            return None, (401, "KITS_TOKEN expired (401).")
        if not r.ok:
            last_err = (r.status_code, r.text[:180])
            continue
        items = r.json().get("data") or []
        if jid:
            for item in items:
                if str(item.get("id")) == str(jid):
                    return item, None
        elif items:
            done = [j for j in items if str(j.get("jobStatus") or j.get("status") or "").lower() == "success"]
            return (done[0] if done else items[0]), None
    return None, (last_err or (404, "Job not found in Kits.ai list."))

def poll_job(jid, hdr, deadline, pid=""):
    last = None
    while time.time() < deadline:
        time.sleep(1.2)
        j, err = fetch_job(jid, hdr, pid)
        if err and err[0] == 401:
            return None, "auth_error"
        if not j:
            continue
        last = j
        st = str(j.get("jobStatus") or j.get("status") or "").lower()
        if st == "success":
            return j, "success"
        if st not in PENDING:
            return j, st
    return last, "running"


def resolve_voice(raw, hdr):
    q = str(raw or "").strip()
    if not q:
        return PRESETS["default"]
    if q.lower() in PRESETS:
        return PRESETS[q.lower()]
    if q.isdigit():
        return (q, f"Voice #{q}")
    r = requests.get(VOICES_URL, params={"search": q, "perPage": "10", "page": "1"}, headers=hdr, timeout=(4, 8))
    if r.ok:
        ms = r.json().get("data") or []
        free = [m for m in ms if m.get("isFreeModel") or str(m.get("tier") or "").lower() == "free"]
        pick = (free or ms)[0] if (free or ms) else None
        if pick and pick.get("id"):
            return (str(pick["id"]), pick.get("title") or f"Voice #{pick['id']}")
    return (None, None)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "ok": True,
        "service": "newkitapi",
        "kits_token_configured": bool(os.environ.get("KITS_TOKEN")),
        "endpoints": ["/api/kits-convert", "/api/kits-dl", "/api/kits-proxy"],
    })


@app.route("/api/kits-convert", methods=["POST"])
def kits_convert():
    t0 = time.time()
    d = body()
    audio_url = str(d.get("audio_url") or "").strip()
    raw_voice = str(d.get("voice") or "").strip()
    tok = get_token(d)
    if not tok:
        return jsonify({"ok": False, "error": "KITS_TOKEN is not set in Vercel."}), 500
    parsed = urlparse(audio_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return jsonify({"ok": False, "error": "Attach an audio file to convert."}), 400
    hdr = kits_hdr(tok)
    try:
        vid, vname = resolve_voice(raw_voice, hdr)
        if not vid:
            return jsonify({"ok": False, "error": f"No free voice matched '{raw_voice}'."}), 404
        with requests.get(audio_url, stream=True, headers={"User-Agent": UA}, timeout=(4, 8)) as dl:
            if not dl.ok:
                return jsonify({"ok": False, "error": f"Attachment fetch failed ({dl.status_code})."}), 400
            buf = bytearray()
            for ch in dl.iter_content(131072):
                if ch:
                    buf.extend(ch)
                    if len(buf) > MAX_BYTES:
                        return jsonify({"ok": False, "error": "Audio exceeds 15 MB limit."}), 413
            audio_bytes = bytes(buf)
            ctype = (dl.headers.get("Content-Type") or "").split(";")[0].strip()
        if not audio_bytes:
            return jsonify({"ok": False, "error": "Attached file was empty."}), 400
        fname = re.sub(r"[^a-zA-Z0-9._-]", "_", unquote(os.path.basename(parsed.path)) or "audio.mp3")
        if "." not in fname:
            fname += ".mp3"
        if not ctype or ctype == "application/octet-stream":
            ctype = mimetypes.guess_type(fname)[0] or "audio/mpeg"
        pname = re.sub(r"\.[^.]+$", "", fname) or "Recording"
        pfields = {
            "name": pname, "metadata[inputType]": "recording",
            "metadata[settings][compressor]": "false", "metadata[settings][reverb]": "false",
            "metadata[settings][pitchCorrection]": "false", "metadata[settings][pitchCorrectionStrength]": "0.5",
            "metadata[settings][pitchCorrectionSmoothness]": "15", "metadata[settings][autoEQ]": "false",
            "metadata[settings][autoEQStrength]": "0.5", "metadata[settings][delay]": "false",
            "metadata[settings][widen]": "false", "metadata[settings][widenDepth]": "4",
            "metadata[settings][widenRate]": "0.8", "metadata[settings][dereverb]": "false",
            "metadata[settings][deharmony]": "false", "metadata[settings][accentStrength]": "20",
            "metadata[settings][volumeBlend]": "15", "metadata[settings][vibrato]": "false",
            "metadata[settings][vibratoSpeed]": "4.375", "metadata[settings][vibratoDepth]": "38",
            "metadata[splitInstrumental]": "false", "metadata[isAcapella]": "true",
            "originalInputFileName": fname,
        }
        pr = requests.post(PROJ_URL, headers=hdr, data=pfields, files={"soundFile": (fname, audio_bytes, ctype)}, timeout=(5, 10))
        if pr.status_code == 401:
            return jsonify({"ok": False, "error": "KITS_TOKEN expired (401)."}), 401
        if not pr.ok:
            return jsonify({"ok": False, "error": f"Upload failed ({pr.status_code}): {pr.text[:200]}"}), pr.status_code
        pid = pr.json().get("id")
        if not pid:
            return jsonify({"ok": False, "error": "No project ID returned."}), 502
        jfields = [
            ("type", (None, "project")), ("voiceModelId", (None, str(vid))), ("projectId", (None, str(pid))),
            ("metadata[strength]", (None, "0.2")), ("metadata[rms_mix_rate]", (None, "0.15")),
            ("metadata[autoPitch]", (None, "true")), ("metadata[dereverb]", (None, "false")),
            ("metadata[splitHarmony]", (None, "false")), ("metadata[diffusionSteps]", (None, "30")),
            ("cacheKey", (None, str(random.randint(-2000000000, 2000000000)))),
        ]
        jr = requests.post(f"{JOBS_URL}?type=project", headers=hdr, files=jfields, timeout=(5, 10))
        if not jr.ok:
            return jsonify({"ok": False, "error": f"Convert start failed ({jr.status_code}): {jr.text[:200]}"}), jr.status_code
        jid = jr.json().get("id")
        if not jid:
            return jsonify({"ok": False, "error": "No job ID returned."}), 502
        done, st = poll_job(jid, hdr, t0 + 8.5, pid)
        if st == "auth_error":
            return jsonify({"ok": False, "error": "KITS_TOKEN expired (401)."}), 401
        if st == "success" and done:
            res, code = ready_payload(done, vname)
            return jsonify(res), code
        if st != "running":
            return jsonify({"ok": False, "error": f"Conversion failed ({st})."}), 502
        return jsonify({"ok": True, "done": False, "job_id": jid, "project_id": pid, "voice_name": vname})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500

@app.route("/api/kits-dl", methods=["POST"])
def kits_dl():
    t0 = time.time()
    d = body()
    tid = num_id(d.get("target"))
    pid = num_id(d.get("project"))
    wait = str(d.get("wait") or "").lower() == "true"
    tok = get_token(d)
    if not tok:
        return jsonify({"ok": False, "error": "KITS_TOKEN is not set in Vercel."}), 500
    hdr = kits_hdr(tok)
    try:
        if wait and tid:
            done, st = poll_job(tid, hdr, t0 + 8.5, pid)
            if st == "auth_error":
                return jsonify({"ok": False, "error": "KITS_TOKEN expired (401)."}), 401
            if st == "success" and done:
                res, code = ready_payload(done)
                return jsonify(res), code
            if st != "running":
                return jsonify({"ok": False, "error": f"Conversion failed ({st})."}), 502
            return jsonify({"ok": True, "done": False, "job_id": tid, "project_id": pid})
        job, err = fetch_job(tid, hdr, pid)
        if not job and tid and not pid:
            job, err = fetch_job("", hdr, tid)
        if not job:
            code = err[0] if err and err[0] in (401, 404) else 502
            return jsonify({"ok": False, "error": f"Job lookup failed ({err[0]}): {err[1]}" if err else "No jobs found."}), code
        st = str(job.get("jobStatus") or job.get("status") or "").lower()
        if st != "success":
            return jsonify({"ok": False, "error": f"Conversion status: {st}"}), 502
        res, code = ready_payload(job)
        return jsonify(res), code
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/kits-proxy", methods=["GET"])
def kits_proxy():
    jid = re.sub(r"\D", "", str(request.args.get("id") or ""))
    pid = re.sub(r"\D", "", str(request.args.get("pid") or ""))
    target = (request.args.get("url") or "").strip()
    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", request.args.get("name") or "kits_voice.mp3")
    try:
        if jid:
            tok = get_token()
            if not tok:
                return jsonify({"ok": False, "error": "KITS_TOKEN is not set in Vercel."}), 500
            hdr = kits_hdr(tok)
            job, err = fetch_job(jid, hdr, pid)
            if not job:
                code = err[0] if err and err[0] in (401, 404) else 502
                return jsonify({"ok": False, "error": f"Job lookup failed ({err[0]}): {err[1]}" if err else "Job not found."}), code
            st = str(job.get("jobStatus") or job.get("status") or "").lower()
            if st in PENDING:
                polled, st = poll_job(jid, hdr, time.time() + 4.5, pid)
                if polled:
                    job = polled
            if st in PENDING:
                html = (
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                    "<meta http-equiv='refresh' content='3'><title>Converting...</title>"
                    "<style>body{margin:0;height:100vh;display:grid;place-items:center;"
                    "background:#0d0d0d;color:#eee;font-family:system-ui,sans-serif;text-align:center}"
                    "p{color:#888;font-size:14px}</style></head>"
                    "<body><div><h3>Converting audio on Kits.ai...</h3>"
                    "<p>Your MP3 will download automatically in a few seconds.</p></div></body></html>"
                )
                return Response(html, status=200, mimetype="text/html", headers={"Cache-Control": "no-store"})
            if st != "success":
                return jsonify({"ok": False, "error": f"Conversion failed ({st})."}), 502
            target = job_audio(job) or ""
            fname = safe_mp3(job)
            if not target:
                dbg = {k: str(v)[:60] for k, v in job.items() if any(w in k.lower() for w in ("file", "url", "out", "lossy"))}
                return jsonify({"ok": False, "error": f"Audio URL missing. Keys: {json.dumps(dbg)[:220]}"}), 502
        parsed = urlparse(target)
        if parsed.scheme != "https" or not parsed.netloc.endswith(HOSTS):
            return jsonify({"ok": False, "error": f"Invalid audio host: {parsed.netloc}"}), 400
        up = requests.get(target, stream=True, timeout=(5, 30))
        if up.status_code >= 400:
            return jsonify({"ok": False, "error": f"Audio unavailable ({up.status_code})."}), up.status_code

        def gen():
            try:
                for ch in up.iter_content(131072):
                    if ch:
                        yield ch
            finally:
                up.close()

        mtype = up.headers.get("Content-Type") or "audio/mpeg"
        if "octet-stream" in mtype:
            mtype = "audio/mpeg"
        rh = {"Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store"}
        if up.headers.get("Content-Length"):
            rh["Content-Length"] = up.headers["Content-Length"]
        return Response(stream_with_context(gen()), mimetype=mtype, headers=rh)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
