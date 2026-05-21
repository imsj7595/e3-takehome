# Demo approaches — what we tried, what works, and how to run it

This document is for whoever is evaluating the repo. The megakernel work (talker
decode adaptation, correctness, benchmarks) is independent of how you *demo* the
voice agent — see `README.md` and `docs/architecture_notes.md` for that. This file
is specifically about the **end-to-end voice demo**: getting `your speech → STT →
LLM → Qwen3-TTS → audio you can hear`, and the honest story of which transport
worked on which hardware.

TL;DR: there are **two supported ways to run the voice agent**, depending on
whether the GPU machine has audio hardware. Pick by your setup:

| Your setup | Use | What it gives you |
|---|---|---|
| GPU box **with a mic + speakers** (e.g. a local 5090 workstation) | `scripts/run_demo.py` | A real, live Pipecat voice conversation on one machine. |
| **Headless** GPU box (e.g. a rented Vast.ai instance reached over SSH) | `scripts/voice_ui_server.py` on your laptop + `scripts/demo_offline_turn.py` on the box | A browser mic UI on your laptop; each turn is round-tripped to the box and the reply plays back. Feels like a conversation; transport is file upload/download, not real-time media. |

Both run the **identical** STT→LLM→TTS pipeline (`DeepgramSTTService` →
`OpenAILLMService` → `Qwen3TTSReferenceService`). They differ only in how audio
gets between you and the model.

---

## The constraint that shaped this

We developed against a **rented Vast.ai RTX 5090** (the kernel needs sm_120 /
Blackwell), reached over SSH from a Mac. That box is **headless** — no microphone,
no speakers — and SSH does not carry audio. So "talk into my Mac, hear the reply,
model on the box" needs an explicit audio bridge across two machines behind two
NATs. That bridge is the whole story below.

---

## Approach 1 — Local mic on the GPU box (`scripts/run_demo.py`) ✅ (when applicable)

Pipecat's `LocalAudioTransport` captures the mic and plays audio **on the machine
that runs the code**. If your GPU machine *has* audio hardware (a local 5090
workstation, not a headless cloud box), this is the simplest, fully-live demo:

```bash
set -a; source .env; set +a          # DEEPGRAM_API_KEY, OPENAI_API_KEY, HF_TOKEN
python scripts/run_demo.py
```

Status: **wiring complete, but not verified this session** — our rented 5090 was
headless (no mic/speakers), which is exactly what pushed us to approaches 2–4. The
STT→LLM→TTS wiring is identical to the verified path 4; only the
`LocalAudioTransport` (mic/speaker) leg is untested end to end here. On a real mic
you'd likely add a `SileroVADAnalyzer` (`pipecat-ai[silero]`) for crisp turn
detection. **Approach 4 is the verified, recorded demo.**

---

## Approach 2 — WebRTC over SSH tunnel ❌ (media can't traverse)

Idea: model + Pipecat `SmallWebRTCTransport` on the box, your Mac **browser** as
the mic/speaker, served via Pipecat's prebuilt WebRTC UI; reach it through
`ssh -L 7860:localhost:7860`.

What happened: the **HTTP signaling** (offer/answer) tunneled fine and the browser
connected — but **WebRTC media is UDP on dynamic ports negotiated via ICE, which
does NOT flow through an `ssh -L` TCP tunnel.** The box (inside Docker NAT) and the
Mac (behind home NAT) had no direct UDP path, so ICE produced only host candidates
that couldn't reach each other:

```
aioice ... CandidatePair(('172.17.0.2', ...) -> ('192.168.1.35', ...)) -> State.FAILED
asyncio: socket.send() raised exception   # box's outbound UDP dropped
ICE failed
```

Result: connection stuck at "connecting…", tracks started then stopped. SSH
tunneling fundamentally can't carry WebRTC media. Removed.

## Approach 3 — WebRTC + public TURN relay ❌ (box has no UDP egress)

Idea: add ICE servers (STUN + a public TURN relay, OpenRelay/Metered) so media is
relayed through a reachable host instead of needing a direct path. This required a
custom server (`SmallWebRTCRequestHandler(ice_servers=...)`), since Pipecat's stock
runner builds the connection without ICE servers.

What happened: probing the box's outbound network showed it is **heavily
filtered** — only `openrelay.metered.ca:80` (TCP) was reachable; `:443` (TCP),
STUN UDP `:19302`, and general outbound UDP were **blocked**. TURN allocation
itself runs over UDP/STUN, so the box's TURN client couldn't even allocate a relay:

```
aioice/turn.py ... send_stun -> Exception   # TURN allocate never completes
# only 172.17.0.2 (Docker-internal) candidates ever formed; no relay candidate
```

Conclusion: **this particular rented box drops the outbound UDP that WebRTC media
(direct or TURN-relayed) requires.** That is a property of the instance's network,
not of the code. A different provider/instance that permits UDP egress, or a
dedicated TURN-over-TLS endpoint the box can actually reach, would make Approach 3
work — but we did not want to burn more rented-GPU budget chasing a network config.
Removed.

## Approach 4 — Laptop browser UI + file round-trip ✅ (what we ship & recorded)

Idea: stop trying to stream media across NATs. Instead, run a tiny web server
**on the laptop** (`scripts/voice_ui_server.py`). The browser captures the mic
locally (trivial on `localhost`), uploads the clip over plain HTTP, and the
laptop server orchestrates the round-trip to the box using the transports we
*know* work over SSH — **`scp` and `ssh`**:

```
browser mic clip
  --HTTP upload-->  laptop server (voice_ui_server.py)
  --ffmpeg-->       webm -> 16k mono wav
  --scp-->          5090 box
  --ssh-->          scripts/demo_offline_turn.py   (Deepgram STT -> OpenAI LLM -> Qwen3-TTS)
  <--scp--          reply.wav
  <--HTTP-->        browser auto-plays the reply
```

Status: **works.** On camera it looks like a voice conversation — click record,
talk, hear the agent's real 5090-synthesized reply, with the transcript and reply
text shown. The honest caveat: the transport is **file upload/download, so it is
not real-time** (each turn is ~10–15 s: STT + LLM + TTS-model-load + synth). It is
not live-streaming media. But it exercises the full STT→LLM→TTS pipeline with your
real voice and produces real audio on the target hardware.

`scripts/demo_offline_turn.py` is also runnable standalone on the box for a single
turn (handy in the `setup_gpu_box.sh` output and for screen-recording the pipeline
logs):

```bash
# on the box
python scripts/demo_offline_turn.py --in-audio you.wav --out reply.wav
# or skip STT and type the user turn:
python scripts/demo_offline_turn.py --say "Find me a load from Dallas to Houston" --out reply.wav
```

---

## How to run Approach 4 (the laptop UI) end to end

On the **box** (headless 5090), after `scripts/setup_gpu_box.sh` has built and
verified everything, leave it idle — the laptop drives it per turn. Make sure
`/workspace/e3/.env` on the box has `DEEPGRAM_API_KEY` and `OPENAI_API_KEY`.

On your **laptop** (repo root, venv active, `ffmpeg` on PATH):

```bash
# point at your box (defaults are placeholders — override for your instance)
export BOX_SSH_HOST=<host> BOX_SSH_PORT=<port> BOX_SSH_USER=root \
       BOX_SSH_KEY=~/.ssh/id_rsa BOX_REPO=/workspace/e3 \
       BOX_MODEL=/workspace/models/qwen3-tts
python scripts/voice_ui_server.py
# open http://localhost:8000  -> click the mic, talk, hear the reply
```

The laptop needs SSH access to the box (the same key used elsewhere) and `ffmpeg`
(`brew install ffmpeg`). No SSH tunnel is needed — the server uses `ssh`/`scp`
directly.

---

## Where the megakernel sits in all this

In every approach above, the **TTS leg uses the `qwen-tts` HF codec** path
(`Qwen3TTSReferenceService`). The megakernel accelerates the **talker decode**
stage and is verified + benchmarked **separately** (`scripts/verify_correctness.py`,
`scripts/benchmark.py`): 60/64 teacher-forced argmax match, ~1,200 tok/s (~33× the
HF reference). It is **not** wired into the live qwen-tts generate loop in one
process — that is blocked by a documented co-residency CUDA fault, and would not
change the audible result anyway since the HF codec dominates ~84 % of wall time.
See `docs/architecture_notes.md` §11 for the full story. So the right way to read
the demo is: **the voice agent works end to end (these scripts), and the
megakernel is proven fast + correct on the bench (the benchmark scripts)** — the
two pieces are shown separately, honestly.
