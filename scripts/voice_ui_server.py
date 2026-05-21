"""Local voice-agent UI (runs on your Mac) for recording the demo.

Why this exists: the rented 5090 box has no UDP egress, so live WebRTC mic
streaming can't establish (see README "Recording the demo"). This server runs on
your Mac instead — the browser captures your mic locally (easy on localhost),
uploads the clip over plain HTTP, and this server orchestrates the round-trip to
the box:

    browser mic clip
        --upload-->  this Mac server
        --scp-->     5090 box
        --ssh-->     demo_offline_turn.py  (Deepgram STT -> OpenAI LLM -> Qwen3-TTS)
        <--scp--     reply.wav
        <--http--    browser auto-plays the reply

It feels like a live conversation on camera (record -> speak -> hear reply), but
the transport is file upload/download, not real-time media. The megakernel talker
is benchmarked separately (scripts/benchmark.py, verify_correctness.py).

Run (on your Mac, from the repo root, with the venv active):
    python scripts/voice_ui_server.py
Then open http://localhost:8000 and click Record.

Config via env (sensible defaults for this session):
    BOX_SSH_HOST, BOX_SSH_PORT, BOX_SSH_USER, BOX_SSH_KEY, BOX_REPO, BOX_MODEL
"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
import uuid

from fastapi import FastAPI, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("voice_ui")

BOX_HOST = os.environ.get("BOX_SSH_HOST")  # required: your GPU box host/IP
BOX_PORT = os.environ.get("BOX_SSH_PORT", "22")
BOX_USER = os.environ.get("BOX_SSH_USER", "root")
BOX_KEY = os.path.expanduser(os.environ.get("BOX_SSH_KEY", "~/.ssh/id_rsa"))
BOX_REPO = os.environ.get("BOX_REPO", "/workspace/e3")
BOX_MODEL = os.environ.get("BOX_MODEL", "/workspace/models/qwen3-tts")

SSH = ["ssh", "-i", BOX_KEY, "-p", BOX_PORT, "-o", "StrictHostKeyChecking=accept-new"]
SCP = ["scp", "-i", BOX_KEY, "-P", BOX_PORT, "-o", "StrictHostKeyChecking=accept-new"]
DEST = f"{BOX_USER}@{BOX_HOST}"

app = FastAPI()


async def _run(cmd: list[str], timeout: float = 120) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.post("/api/turn")
async def turn(audio: UploadFile):
    """One conversation turn: receive mic clip, run pipeline on box, return reply."""
    rid = uuid.uuid4().hex[:8]
    tmpdir = tempfile.mkdtemp(prefix="voiceui_")
    webm = os.path.join(tmpdir, f"in_{rid}.webm")
    wav = os.path.join(tmpdir, f"in_{rid}.wav")
    reply_local = os.path.join(tmpdir, f"reply_{rid}.wav")
    remote_in = f"/workspace/ui_in_{rid}.wav"
    remote_out = f"/workspace/ui_reply_{rid}.wav"

    data = await audio.read()
    with open(webm, "wb") as f:
        f.write(data)
    logger.info("[%s] received %d bytes from browser", rid, len(data))

    t0 = time.perf_counter()
    # 1) Convert browser webm/opus -> 16k mono wav (clean input for Deepgram).
    rc, _, err = await _run(
        ["ffmpeg", "-y", "-i", webm, "-ar", "16000", "-ac", "1", wav], timeout=60
    )
    if rc != 0:
        return JSONResponse({"error": f"ffmpeg failed: {err[-400:]}"}, status_code=500)

    # 2) Upload to box.
    rc, _, err = await _run(SCP + [wav, f"{DEST}:{remote_in}"], timeout=60)
    if rc != 0:
        return JSONResponse({"error": f"upload failed: {err[-400:]}"}, status_code=500)

    # 3) Run the STT->LLM->TTS turn on the box. Capture stdout to surface the
    #    transcript + agent reply text in the UI.
    remote_cmd = (
        f"cd {BOX_REPO} && set -a && . ./.env && set +a && "
        f"export PATH=/usr/local/bin:$PATH QWEN3_TTS_PATH={BOX_MODEL} && "
        f"python scripts/demo_offline_turn.py --in-audio {remote_in} --out {remote_out}"
    )
    rc, out, err = await _run(SSH + [DEST, remote_cmd], timeout=300)
    if rc != 0:
        return JSONResponse(
            {"error": f"pipeline failed: {(err or out)[-600:]}"}, status_code=500
        )

    you_said = _extract(out, "YOU said:")
    agent_said = _extract(out, "AGENT says:")

    # 4) Pull the reply audio back.
    rc, _, err = await _run(SCP + [f"{DEST}:{remote_out}", reply_local], timeout=60)
    if rc != 0:
        return JSONResponse({"error": f"download failed: {err[-400:]}"}, status_code=500)

    # 5) Best-effort cleanup of remote temp files.
    await _run(SSH + [DEST, f"rm -f {remote_in} {remote_out}"], timeout=30)

    with open(reply_local, "rb") as f:
        import base64

        b64 = base64.b64encode(f.read()).decode()

    elapsed = time.perf_counter() - t0
    logger.info("[%s] turn complete in %.1fs", rid, elapsed)
    return JSONResponse(
        {
            "you_said": you_said,
            "agent_said": agent_said,
            "audio_b64": b64,
            "elapsed_s": round(elapsed, 1),
        }
    )


def _extract(text: str, marker: str) -> str:
    """Pull the quoted string after a marker line from the script's stdout."""
    for line in text.splitlines():
        if marker in line:
            seg = line.split(marker, 1)[1].strip()
            return seg.strip().strip('"')
    return ""


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Qwen3-TTS Voice Agent — RTX 5090</title>
<style>
  :root { --bg:#0b1020; --card:#151c33; --accent:#5b8cff; --accent2:#36d399; --text:#e8edff; --muted:#8b97c4; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; background:radial-gradient(1200px 600px at 50% -10%, #1b2750, var(--bg));
         color:var(--text); font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
         display:flex; align-items:center; justify-content:center; }
  .card { width:min(560px,92vw); background:var(--card); border:1px solid #25305a; border-radius:20px;
          padding:34px 34px 30px; box-shadow:0 20px 60px rgba(0,0,0,.45); }
  h1 { margin:0 0 4px; font-size:21px; letter-spacing:.2px; }
  .sub { color:var(--muted); font-size:13.5px; margin-bottom:24px; }
  .mic-wrap { display:flex; flex-direction:column; align-items:center; gap:14px; margin:10px 0 8px; }
  button.mic { width:104px; height:104px; border-radius:50%; border:none; cursor:pointer;
        background:linear-gradient(160deg,var(--accent),#3a6dff); color:#fff; font-size:38px;
        box-shadow:0 10px 30px rgba(91,140,255,.45); transition:transform .12s, box-shadow .2s; }
  button.mic:hover { transform:translateY(-2px); }
  button.mic.recording { background:linear-gradient(160deg,#ff5b6e,#e23a52);
        box-shadow:0 0 0 0 rgba(255,91,110,.6); animation:pulse 1.4s infinite; }
  @keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(255,91,110,.55);} 70%{box-shadow:0 0 0 22px rgba(255,91,110,0);} 100%{box-shadow:0 0 0 0 rgba(255,91,110,0);} }
  .hint { color:var(--muted); font-size:13px; min-height:18px; }
  .status { margin-top:18px; min-height:22px; text-align:center; color:var(--accent2); font-size:14px; }
  .spinner { display:inline-block; width:15px; height:15px; border:2px solid #2b3a6b; border-top-color:var(--accent);
        border-radius:50%; animation:spin .8s linear infinite; vertical-align:-2px; margin-right:7px; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .bubbles { margin-top:22px; display:flex; flex-direction:column; gap:12px; }
  .bubble { padding:12px 15px; border-radius:14px; font-size:14.5px; max-width:88%; white-space:pre-wrap; }
  .you { align-self:flex-end; background:#22305c; border-bottom-right-radius:4px; }
  .agent { align-self:flex-start; background:#10331f; border:1px solid #1c5236; border-bottom-left-radius:4px; }
  .lbl { font-size:11px; text-transform:uppercase; letter-spacing:.5px; color:var(--muted); margin-bottom:3px; }
  audio { width:100%; margin-top:4px; }
  .meta { text-align:center; color:var(--muted); font-size:12px; margin-top:14px; }
</style>
</head>
<body>
  <div class="card">
    <h1>🚚 Freight Voice Agent</h1>
    <div class="sub">Speak → Deepgram STT → GPT-4o-mini → Qwen3-TTS on an RTX 5090 → reply</div>
    <div class="mic-wrap">
      <button id="mic" class="mic" title="Click to record">🎤</button>
      <div class="hint" id="hint">Click the mic and start talking</div>
    </div>
    <div class="status" id="status"></div>
    <div class="bubbles" id="bubbles"></div>
    <div class="meta" id="meta"></div>
  </div>
<script>
let mediaRecorder, chunks = [], recording = false;
const mic = document.getElementById('mic');
const hint = document.getElementById('hint');
const status = document.getElementById('status');
const bubbles = document.getElementById('bubbles');
const meta = document.getElementById('meta');

mic.onclick = async () => {
  if (!recording) {
    const stream = await navigator.mediaDevices.getUserMedia({audio:true});
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => chunks.push(e.data);
    mediaRecorder.onstop = () => { stream.getTracks().forEach(t=>t.stop()); sendTurn(); };
    mediaRecorder.start();
    recording = true;
    mic.classList.add('recording'); mic.textContent='⏹';
    hint.textContent = 'Recording… click again to stop'; status.textContent='';
  } else {
    recording = false;
    mic.classList.remove('recording'); mic.textContent='🎤';
    hint.textContent = 'Processing…';
    mediaRecorder.stop();
  }
};

async function sendTurn() {
  const blob = new Blob(chunks, {type:'audio/webm'});
  const fd = new FormData();
  fd.append('audio', blob, 'turn.webm');
  status.innerHTML = '<span class="spinner"></span>Sending to the RTX 5090…';
  mic.disabled = true;
  const t0 = performance.now();
  try {
    const r = await fetch('/api/turn', {method:'POST', body:fd});
    const j = await r.json();
    if (j.error) { status.textContent = '⚠️ ' + j.error; }
    else {
      addBubble('you', 'You', j.you_said || '(no transcript)');
      addBubble('agent', 'Agent', j.agent_said || '');
      playReply(j.audio_b64);
      status.textContent = '✓ Reply ready';
      meta.textContent = 'round-trip ' + j.elapsed_s + 's';
    }
  } catch(e) { status.textContent = '⚠️ ' + e; }
  mic.disabled = false;
  hint.textContent = 'Click the mic to talk again';
}

function addBubble(cls, label, text) {
  const d = document.createElement('div');
  d.className = 'bubble ' + cls;
  d.innerHTML = '<div class="lbl">'+label+'</div>' + escapeHtml(text);
  bubbles.appendChild(d);
}
function playReply(b64) {
  const audio = document.createElement('audio');
  audio.controls = true; audio.autoplay = true;
  audio.src = 'data:audio/wav;base64,' + b64;
  bubbles.appendChild(audio);
}
function escapeHtml(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
</script>
</body>
</html>"""


if __name__ == "__main__":
    import sys

    import uvicorn

    if not BOX_HOST:
        sys.exit(
            "Set BOX_SSH_HOST (and BOX_SSH_PORT/BOX_SSH_USER/BOX_SSH_KEY as needed) "
            "to point at your GPU box. See docs/DEMO_APPROACHES.md."
        )
    logger.info("Voice UI on http://localhost:8000  (box: %s:%s)", BOX_HOST, BOX_PORT)
    uvicorn.run(app, host="127.0.0.1", port=8000)
