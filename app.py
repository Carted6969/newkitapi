import json
import mimetypes
import os
import random
import re
import time
from urllib.parse import quote, unquote, urlparse

import requests
from flask import Flask, Response, jsonify, request, stream_with_context

app = Flask(__name__)

KITS_API_BASE = "https://arpeggi.io/api/v2"
KITS_JOBS_URL = f"{KITS_API_BASE}/ml-inference-jobs"
KITS_PROJECTS_URL = f"{KITS_API_BASE}/projects"
KITS_VOICES_URL = f"{KITS_API_BASE}/ml-voice-models"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

BROWSER_UA = (
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
)

VOICE_PRESETS = {
    "default": ("1477747", "Default Voice"),
    "juniper": ("2071799", "Juniper - Polished Pop"),
}


def parse_body():
    data = request.get_json(silent=True)
    if isinstance(data, dict):
        return data
    try:
        raw = request.get_data(as_text=True) or "{}"
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def get_kits_token(data):
    token = str((data or {}).get("token") or os.environ.get("KITS_TOKEN") or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


def kits_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://app.kits.ai",
        "Referer": "https://app.kits.ai/",
        "User-Agent": BROWSER_UA,
    }


def extract_numeric_id(raw):
    s = str(raw or "").strip()
    if not s or s.lower() == "latest":
        return ""
    m = re.search(r"(?:projectId|jobId)=(\d+)", s)
    if m:
        return m.group(1)
    m = re.search(r"(\d{4,})", s)
    return m.group(1) if m else ""


def find_audio_url(obj):
    if isinstance(obj, str) and obj.startswith("http") and ".json" not in obj.lower().split("?")[0]:
        return obj
    if isinstance(obj, dict):
        for key in ("url", "signedUrl", "downloadUrl", "fileUrl", "src", "presignedUrl", "href"):
            val = obj.get(key)
            if isinstance(val, str) and val.startswith("http") and ".json" not in val.lower().split("?")[0]:
                return val
        for val in obj.values():
            found = find_audio_url(val)
            if found:
                return found
    if isinstance(obj, list):
        for item in obj:
            found = find_audio_url(item)
            if found:
                return found
    return None


def extract_job_audio(job):
    for k in ("lossyOutputFile", "outputFile", "lossyRecombinedAudioFile", "recombinedAudioFile"):
        found = find_audio_url(job.get(k))
        if found:
            return found

    skip = {"inputFile", "backingAudioFile", "voiceModel", "metadata"}
    for k, v in job.items():
        if k in skip:
            continue
        kl = k.lower()
        if any(tag in kl for tag in ("output", "lossy", "recombined")) and "pitch" not in kl:
            found = find_audio_url(v)
            if found:
                return found
    return None

def build_ready_payload(job, voice_name=""):
    audio_url = extract_job_audio(job)
    if not audio_url:
        debug_keys = {
            k: str(v)[:80]
            for k, v in job.items()
            if any(w in k.lower() for w in ("file", "url", "out", "lossy"))
        }
        return {
            "ok": False,
            "error": f"Conversion finished, but no audio URL matched. Keys: {json.dumps(debug_keys)[:250]}",
        }, 502

    orig_name = (job.get("metadata") or {}).get("originalInputFileName") or f"kits_{job.get('id')}"
    base_name = re.sub(r"\.[^.]+$", "", orig_name)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", base_name) + "_kits.mp3"
    proxy_url = f"{request.url_root.rstrip('/')}/api/kits-proxy?name={quote(safe_name)}&url={quote(audio_url, safe='')}"

    vm_title = ((job.get("voiceModel") or {}).get("title")) or voice_name or "Kits.ai Voice"
    return {
        "ok": True,
        "done": True,
        "job_id": job.get("id"),
        "project_id": job.get("projectId"),
        "voice_name": vm_title,
        "filename": safe_name,
        "duration_sec": round((job.get("audioDurationMs") or 0) / 1000, 1),
        "download_url": proxy_url,
    }, 200


def poll_job_until(job_id, headers, deadline):
    last_job = None
    while time.time() < deadline:
        time.sleep(1.2)
        r = requests.get(f"{KITS_JOBS_URL}/{job_id}", headers=headers, timeout=(4, 6))
        if not r.ok:
            continue
        job = r.json()
        if not isinstance(job, dict) or not job.get("id"):
            continue
        last_job = job
        status = str(job.get("jobStatus") or job.get("status") or "").lower()
        if status == "success":
            return job, "success"
        if status not in ("running", "queued", "pending", "processing", "starting"):
            return job, status
    return last_job, "running"


def resolve_voice(raw_voice, headers):
    q = str(raw_voice or "").strip()
    if not q:
        return VOICE_PRESETS["default"]
    if q.lower() in VOICE_PRESETS:
        return VOICE_PRESETS[q.lower()]
    if q.isdigit():
        return (q, f"Voice #{q}")

    r = requests.get(
        KITS_VOICES_URL,
        params={"search": q, "perPage": "10", "page": "1"},
        headers=headers,
        timeout=(4, 8),
    )
    if r.ok:
        models = r.json().get("data") or []
        free = [m for m in models if m.get("isFreeModel") or str(m.get("tier") or "").lower() == "free"]
        pick = (free or models)[0] if (free or models) else None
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
    started = time.time()
    data = parse_body()
    audio_url = str(data.get("audio_url") or "").strip()
    raw_voice = str(data.get("voice") or "").strip()
    token = get_kits_token(data)

    if not token:
        return jsonify({"ok": False, "error": "KITS_TOKEN is not set in Vercel Environment Variables."}), 500

    parsed = urlparse(audio_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return jsonify({"ok": False, "error": "Attach an audio file to convert."}), 400

    headers = kits_headers(token)
    try:
        voice_id, voice_name = resolve_voice(raw_voice, headers)
        if not voice_id:
            return jsonify({"ok": False, "error": f"No free voice matched '{raw_voice}'. Try 'juniper' or leave blank."}), 404

        with requests.get(audio_url, stream=True, headers={"User-Agent": BROWSER_UA}, timeout=(4, 8)) as dl:
            if not dl.ok:
                return jsonify({"ok": False, "error": f"Failed to download attachment ({dl.status_code})."}), 400
            buf = bytearray()
            for chunk in dl.iter_content(chunk_size=131072):
                if chunk:
                    buf.extend(chunk)
                    if len(buf) > MAX_UPLOAD_BYTES:
                        return jsonify({"ok": False, "error": "Audio file is over 15 MB. Upload a shorter clip."}), 413
            audio_bytes = bytes(buf)
            content_type = (dl.headers.get("Content-Type") or "").split(";")[0].strip()

        if not audio_bytes:
            return jsonify({"ok": False, "error": "Attached audio file was empty."}), 400

        raw_name = unquote(os.path.basename(parsed.path)) or "audio.mp3"
        filename = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name)
        if "." not in filename:
            filename += ".mp3"
        if not content_type or content_type == "application/octet-stream":
            content_type = mimetypes.guess_type(filename)[0] or "audio/mpeg"
        proj_name = re.sub(r"\.[^.]+$", "", filename) or "Recording"

        proj_fields = {
            "name": proj_name,
            "metadata[inputType]": "recording",
            "metadata[settings][compressor]": "false",
            "metadata[settings][reverb]": "false",
            "metadata[settings][pitchCorrection]": "false",
            "metadata[settings][pitchCorrectionStrength]": "0.5",
            "metadata[settings][pitchCorrectionSmoothness]": "15",
            "metadata[settings][autoEQ]": "false",
            "metadata[settings][autoEQStrength]": "0.5",
            "metadata[settings][delay]": "false",
            "metadata[settings][widen]": "false",
            "metadata[settings][widenDepth]": "4",
            "metadata[settings][widenRate]": "0.8",
            "metadata[settings][dereverb]": "false",
            "metadata[settings][deharmony]": "false",
            "metadata[settings][accentStrength]": "20",
            "metadata[settings][volumeBlend]": "15",
            "metadata[settings][vibrato]": "false",
            "metadata[settings][vibratoSpeed]": "4.375",
            "metadata[settings][vibratoDepth]": "38",
            "metadata[splitInstrumental]": "false",
            "metadata[isAcapella]": "true",
            "originalInputFileName": filename,
        }
        p_resp = requests.post(
            KITS_PROJECTS_URL,
            headers=headers,
            data=proj_fields,
            files={"soundFile": (filename, audio_bytes, content_type)},
            timeout=(5, 10),
        )
        if p_resp.status_code == 401:
            return jsonify({"ok": False, "error": "KITS_TOKEN expired or invalid (401)."}), 401
        if not p_resp.ok:
            return jsonify({"ok": False, "error": f"Upload failed ({p_resp.status_code}): {p_resp.text[:250]}"}), p_resp.status_code

        project_id = p_resp.json().get("id")
        if not project_id:
            return jsonify({"ok": False, "error": "Kits.ai did not return a project ID."}), 502

        job_fields = [
            ("type", (None, "project")),
            ("voiceModelId", (None, str(voice_id))),
            ("projectId", (None, str(project_id))),
            ("metadata[strength]", (None, "0.2")),
            ("metadata[rms_mix_rate]", (None, "0.15")),
            ("metadata[autoPitch]", (None, "true")),
            ("metadata[dereverb]", (None, "false")),
            ("metadata[splitHarmony]", (None, "false")),
            ("metadata[diffusionSteps]", (None, "30")),
            ("cacheKey", (None, str(random.randint(-2000000000, 2000000000)))),
        ]
        j_resp = requests.post(f"{KITS_JOBS_URL}?type=project", headers=headers, files=job_fields, timeout=(5, 10))
        if not j_resp.ok:
            return jsonify({"ok": False, "error": f"Conversion start failed ({j_resp.status_code}): {j_resp.text[:250]}"}), j_resp.status_code

        job_id = j_resp.json().get("id")
        if not job_id:
            return jsonify({"ok": False, "error": "Kits.ai did not return a job ID."}), 502

        done_job, status = poll_job_until(job_id, headers, started + 8.5)
        if status == "success" and done_job:
            body, code = build_ready_payload(done_job, voice_name)
            return jsonify(body), code
        if status != "running":
            return jsonify({"ok": False, "error": f"Conversion failed ({status})."}), 502

        return jsonify({"ok": True, "done": False, "job_id": job_id, "voice_name": voice_name})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500

@app.route("/api/kits-dl", methods=["POST"])
def kits_dl():
    started = time.time()
    data = parse_body()
    target_id = extract_numeric_id(data.get("target") or data.get("project"))
    wait_mode = str(data.get("wait") or "").lower() == "true"
    token = get_kits_token(data)

    if not token:
        return jsonify({"ok": False, "error": "KITS_TOKEN is not set in Vercel Environment Variables."}), 500

    headers = kits_headers(token)
    try:
        if wait_mode and target_id:
            done_job, status = poll_job_until(target_id, headers, started + 8.5)
            if status == "success" and done_job:
                body, code = build_ready_payload(done_job)
                return jsonify(body), code
            if status != "running":
                return jsonify({"ok": False, "error": f"Conversion failed ({status})."}), 502
            return jsonify({"ok": True, "done": False, "job_id": target_id})

        job = None
        if target_id:
            direct = requests.get(f"{KITS_JOBS_URL}/{target_id}", headers=headers, timeout=(4, 10))
            if direct.status_code == 401:
                return jsonify({"ok": False, "error": "KITS_TOKEN expired or invalid (401)."}), 401
            if direct.ok and isinstance(direct.json(), dict) and direct.json().get("id"):
                job = direct.json()

        if not job:
            params = {"orderBy": "createdAt", "order": "desc", "preloadVoiceModel": "true", "perPage": "10", "page": "1"}
            if target_id:
                params["projectId"] = target_id
            else:
                params["type"] = "project"

            r = requests.get(KITS_JOBS_URL, params=params, headers=headers, timeout=(4, 10))
            if r.status_code == 401:
                return jsonify({"ok": False, "error": "KITS_TOKEN expired or invalid (401)."}), 401
            r.raise_for_status()

            raw_jobs = r.json().get("data") or []
            if not raw_jobs:
                return jsonify({"ok": False, "error": "No conversion jobs found."}), 404
            done_jobs = [j for j in raw_jobs if str(j.get("jobStatus") or j.get("status") or "").lower() == "success"]
            job = done_jobs[0] if done_jobs else raw_jobs[0]

        status = str(job.get("jobStatus") or job.get("status") or "").lower()
        if status != "success":
            return jsonify({"ok": False, "error": f"Conversion status: {status}"}), 502

        body, code = build_ready_payload(job)
        return jsonify(body), code
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/kits-proxy", methods=["GET"])
def kits_proxy():
    target = (request.args.get("url") or "").strip()
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", request.args.get("name") or "kits_voice.mp3")

    parsed = urlparse(target)
    allowed_hosts = (
        ".r2.cloudflarestorage.com",
        ".amazonaws.com",
        ".cloudfront.net",
        ".storage.googleapis.com",
        ".kits.ai",
        ".arpeggi.io",
    )
    if parsed.scheme != "https" or not parsed.netloc.endswith(allowed_hosts):
        return jsonify({"ok": False, "error": f"Invalid audio host: {parsed.netloc}"}), 400

    upstream = requests.get(target, stream=True, timeout=(5, 30))
    if upstream.status_code >= 400:
        return jsonify({"ok": False, "error": f"Audio link expired or unavailable ({upstream.status_code})."}), upstream.status_code

    def generate():
        try:
            for chunk in upstream.iter_content(chunk_size=131072):
                if chunk:
                    yield chunk
        finally:
            upstream.close()

    resp_headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
    }
    if upstream.headers.get("Content-Length"):
        resp_headers["Content-Length"] = upstream.headers["Content-Length"]

    return Response(
        stream_with_context(generate()),
        mimetype=upstream.headers.get("Content-Type", "audio/mpeg"),
        headers=resp_headers,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
