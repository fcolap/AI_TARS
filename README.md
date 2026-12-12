<div align="center">

<img src="docs/images/hero.jpg" alt="AI_TARS, the finished robot, with its screen showing the AI stack starting up" width="100%">

# AI_TARS

### A self-contained walking robot that runs a large language model entirely on-board — no cloud, no API keys, no data leaving the machine.

**Federico Colapicchioni** · Liceo Cantonale di Mendrisio · February – December 2025
*Lavoro di Maturità (final-year research project), Mathematics & Computer Science*

<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white">
<img alt="Jetson" src="https://img.shields.io/badge/NVIDIA-Jetson%20Orin%20Nano%20Super-76B900?logo=nvidia&logoColor=white">
<img alt="llama.cpp" src="https://img.shields.io/badge/llama.cpp-Gemma%202%202B-orange">
<img alt="CAD" src="https://img.shields.io/badge/CAD-Fusion%20360-F58220">
<img alt="Status" src="https://img.shields.io/badge/status-complete-success">
<img alt="License" src="https://img.shields.io/badge/license-MIT%20%2F%20CC--BY--NC--SA-blue">
</p>

</div>

---

## Table of contents

- [What it is](#what-it-is)
- [The robot at a glance](#the-robot-at-a-glance)
- [How it works](#how-it-works)
- [The AI pipeline](#the-ai-pipeline)
- [The motion system](#the-motion-system)
- [Hardware](#hardware)
- [Mechanical design and manufacturing](#mechanical-design-and-manufacturing)
- [From prototype to final robot](#from-prototype-to-final-robot)
- [Engineering problems and how I solved them](#engineering-problems-and-how-i-solved-them)
- [Repository structure](#repository-structure)
- [Running it](#running-it)
- [What I learned](#what-i-learned)
- [Roadmap](#roadmap)
- [Credits and license](#credits-and-license)

---

## What it is

AI_TARS is a 30 cm autonomous robot inspired by TARS from Christopher Nolan's *Interstellar*. It does two things that are usually done by two very different machines, and it does both from a single board running on battery:

1. **It walks.** Not on wheels and not on legs with joints — it uses the same three-slab tumbling gait as the film character, driven by three servos and a custom rack-and-pinion lift I designed from scratch.
2. **It talks.** You say *"Hey TARS"*, ask a question out loud, and it answers out loud, in a synthesised voice, with the dry personality of the character. **Every stage of that — wake-word detection, speech-to-text, retrieval, language model inference, and speech synthesis — runs locally on the robot.** Nothing is sent to a server. No OpenAI key, no internet connection required, no conversation logged by a third party.

That second point was the actual goal of the project. Talking to an LLM through a text box on a flat screen is a solved, and slightly boring, interaction. Talking to a physical object that answers you is a different experience, and building one forced me to solve the real engineering constraint behind on-device AI: **how do you fit a language model, a speech recogniser and a speech synthesiser into 8 GB of shared memory and still answer fast enough that it feels like a conversation?**

<div align="center">
<img src="docs/images/final-pair.jpg" alt="The finished robot, and a close-up of its screen" width="100%">
<br>
<em>Left: the finished robot. Right: the 9.7" iPad that works as its screen over the local network, here showing the AI stack coming up: <code>llama.cpp</code> server listening, assistant waiting for "Hey TARS".</em>
</div>

---

## The robot at a glance

| | |
|---|---|
| **Dimensions** | 300 × 375 × 100 mm (H × W × D), central section 300 × 180 × 96 mm with 8 mm walls |
| **Compute** | NVIDIA Jetson Orin Nano Super — 1024 CUDA cores, 32 Tensor cores, 67 TOPS, 8 GB unified memory |
| **Language model** | Gemma 2 · 2B Instruct, quantised to Q4_K_S, served by `llama.cpp` with GPU offload |
| **Speech in** | Porcupine wake word → faster-whisper `tiny.en` (INT8, CPU) |
| **Speech out** | Piper `en_US-ryan-high`, tuned to approximate the film voice |
| **Retrieval** | FAISS `IndexFlatL2` + `all-MiniLM-L6-v2` sentence embeddings (384-dim) |
| **Actuation** | 3 × 35 kg·cm servos, 270° travel, driven over I²C by an Adafruit PCA9685 |
| **Control input** | PlayStation 5 DualSense over `evdev`, 200 Hz control loop |
| **Power** | 3S LiPo, 12.6 V nominal, buck-converted to 6 V for the servo rail |
| **Structure** | FDM 3D printing — PLA for prototypes, PETG High Flow for the final build, M2/M3 heat-set threaded inserts throughout |
| **Designed in** | Autodesk Fusion 360 · EasyEDA / KiCad · draw.io · LaTeX (Overleaf) |

---

## How it works

The robot runs three programs at once, launched by a single shell script. They are deliberately independent: the motion loop must stay responsive at 200 Hz regardless of what the language model is doing.

<div align="center">
<img src="docs/images/architecture.svg" alt="System architecture: orchestrator, conversation pipeline and locomotion loop" width="100%">
</div>

<sub>Diagram source: <a href="docs/diagrams/architecture.mmd"><code>docs/diagrams/architecture.mmd</code></a> (Mermaid)</sub>

| Program | Job |
|---|---|
| [`src/unificatore.sh`](src/unificatore.sh) | Boots everything in the right order in separate terminals, supervises the three processes, and tears them all down cleanly on `Ctrl+C` |
| [`src/aiTars.py`](src/aiTars.py) | The whole voice assistant: wake word, recording, transcription, retrieval, LLM inference, speech synthesis |
| [`src/movimentoTars.py`](src/movimentoTars.py) | Reads the game controller and drives the three servos through the PCA9685 |

<div align="center">
<img src="docs/images/tars-gui.png" alt="The Jetson desktop with three terminals: launcher, llama.cpp server, assistant" width="440">
<br><em>The same screen the iPad shows in the photos: launcher on top, the <code>llama.cpp</code> server listening on port 5000 in the middle, the assistant waiting for its wake word at the bottom. The top bar reads <code>MAXN SUPER</code>, the Jetson's maximum-performance power mode. This capture is from an earlier build, when the launcher was still called <code>start_tars.sh</code> and only started the AI side.</em>
</div>

---

## The AI pipeline

<div align="center">
<img src="docs/images/flowchart-ai.png" alt="Conversation flow chart" width="620">
</div>

### The chain, stage by stage

**1 · Wake word — Picovoice Porcupine.**
A raw 16-bit audio stream is read frame by frame and pushed through a custom `"Hey TARS"` keyword model. This runs continuously and costs almost nothing, which is the point: the expensive models stay unloaded from the hot path until they are actually needed.

**2 · Recording with voice-activity cut-off.**
Once triggered, the robot beeps and records up to 7 seconds, computing the RMS of every incoming block and stopping after ~0.5 s of silence. The user never has to press or hold anything, and short questions don't pay for a fixed-length recording.

**3 · Speech to text — faster-whisper `tiny.en`, INT8, on CPU.**
Locked to English, with VAD filtering, `beam_size=1` and a `no_speech_threshold` of 0.6. Every one of those is a deliberate accuracy-for-latency trade: beam search at the default width of 5 measurably improves transcription and measurably ruins the feel of a conversation.

**4 · Retrieval-Augmented Generation — FAISS + MiniLM.**
The transcribed question is embedded with `all-MiniLM-L6-v2` into a 384-dimensional vector and matched by L2 distance against a small corpus of persona documents (communication protocol, humour policy, priority ordering, refusal template, decision heuristic). The three closest documents are injected into the prompt as context.

> This is the single most important design decision in the AI half of the project. My first approach was a long system prompt describing the character in detail. It worked — and it made every single answer slower, because those tokens are re-processed on every request and they eat into a 512-token context window. RAG gives the model *only the two or three lines of personality that are actually relevant to the question asked*. The character survives; the latency doesn't.

**5 · Inference — Gemma 2 2B Instruct (Q4_K_S) via `llama.cpp`.**
Served locally on `127.0.0.1:5000` with 12 layers offloaded to the GPU. The Python process talks to it over HTTP with `"stream": true` and reads the server-sent-event stream token by token.

```python
payload = {
    "prompt": prompt,
    "n_predict": 256,
    "temperature": 0.7,      # creativity vs determinism
    "top_p": 0.9,            # nucleus sampling — trims the improbable tail
    "min_p": 0.05,
    "repeat_penalty": 1.1,
    "presence_penalty": 0.1,
    "frequency_penalty": 0.1,
    "cache_prompt": True,    # reuse the KV cache for the static prefix
    "stop": ["<END>", "<eos>", "<end_of_turn>", "User:"],
    "stream": True,
}
```

**6 · Speech synthesis — Piper, streaming.**
`PiperStream` holds a persistent two-process pipeline: Piper synthesises to raw PCM on stdout, piped straight into `aplay`. Text chunks are written into it *while the language model is still generating*.

### Why the streaming matters

This is where the project stops being a wiring exercise and starts being an engineering one. The naive pipeline is sequential:

```
listen ──▶ transcribe ──▶ generate FULL answer ──▶ synthesise ──▶ speak
                          └──────── dead air ────────┘
```

Three seconds of a robot staring at you in silence is the difference between a demo and a conversation. So instead, the LLM stream is buffered and flushed on sentence boundaries (or at 220 characters), and each flushed chunk goes to Piper immediately:

```
listen ──▶ transcribe ──▶ generate ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                              speak   ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                                      ▲ first word is already audible here
```

TARS starts speaking the first sentence while the last one is still being generated. Perceived latency collapses to the time-to-first-sentence, and generation and playback overlap for the rest of the answer.

### Fighting for memory

The Jetson has **8 GB of *unified* memory** — RAM and VRAM are the same pool. A quantised 2B model plus its KV cache takes a large bite out of that, and if the pool overflows the system swaps to the SD card, at which point the robot is unusable rather than slow. Every allocation decision follows from that one constraint:

| Component | Device | Why |
|---|---|---|
| Gemma 2 2B (LLM) | **GPU** (12 layers offloaded) | The only workload heavy enough to justify the Tensor cores |
| Sentence embeddings | CPU | 22 M parameters — the GPU round-trip costs more than it saves |
| Whisper `tiny.en` | CPU | 39 M parameters, INT8 |
| Piper TTS | CPU | Small, and it runs concurrently with GPU inference rather than competing for the same memory |

Tensor cores are specialised matrix multiply-accumulate units. Neural network inference is overwhelmingly large, simple, parallel matrix operations, which is exactly what they are built for — as opposed to CUDA cores, which are general-purpose and better suited to fewer, more complex calculations. Reserving them exclusively for the language model is what makes a 2-billion-parameter model conversational on a board that draws less power than a light bulb.

---

## The motion system

<div align="center">
<img alt="Walking sequence, frame 1 of 4" src="docs/images/walk-1.jpg" width="24%"><img alt="Walking sequence, frame 2 of 4" src="docs/images/walk-2.jpg" width="24%"><img alt="Walking sequence, frame 3 of 4" src="docs/images/walk-3.jpg" width="24%"><img alt="Walking sequence, frame 4 of 4" src="docs/images/walk-4.jpg" width="24%">
<br><em>One full step, in four frames.</em>
</div>

### The gait

TARS is three slabs: a heavy central body and two light legs, joined by steel rods running to servos inside the body. With that geometry there are exactly two ways to move forward, and **both require the vertical distance between the legs and the central section to change during the step.** If the height stays fixed, the robot either topples or simply undoes its own step on the return stroke — I confirmed this with a LEGO Technic + SPIKE prototype before committing to any CAD.

<div align="center">
<img alt="LEGO Technic and SPIKE gait prototype, front" src="docs/images/lego-prototype-1.jpg" width="42%">
<img alt="LEGO Technic and SPIKE gait prototype, mid-step" src="docs/images/lego-prototype-2.jpg" width="42%">
<br><em>The LEGO Technic / SPIKE mock-up used to validate the gait before modelling anything.</em>
</div>

The step I implemented:

1. **Raise the central section** on the rack-and-pinion lift.
2. **Rotate it counter-clockwise**, throwing the robot's mass forward so it tips.
3. **Land, then raise and swing the legs forward** to catch up with the new position.

I chose this over the mirror-image alternative (leading with the legs) because almost all of the mass is in the central body — battery, Jetson, speaker, all three servos. Leading with the heavy part is what generates the tipping moment; the legs are then light enough to swing with very little torque.

### The lift mechanism

<div align="center">
<img src="docs/images/anim-lift.gif" alt="Fusion 360 motion study of the lift mechanism" width="620">
<br><em>The final robot with its front removed, as a Fusion 360 motion study: the lift servo turns the pinion, the rack drives the Movement box, and the legs rise and fall with it.</em>
</div>

Inside the central body sits the **Movement box**: a sub-assembly carrying the two leg servos, riding on printed dovetail slides, driven vertically by a **rack and pinion I modelled myself** — 16 teeth, both parts designed together as a matched pair rather than taken off the shelf.

- Pinion turns **clockwise** → box travels down → if the legs are on the ground, the *central section rises*.
- Pinion turns **counter-clockwise** → box travels up → the *legs lift off the ground*.

One servo, one mechanism, both halves of the height change the gait requires.

<div align="center">
<img src="docs/images/cad-movement-box.png" alt="The Movement box CAD model" width="46%">
<img src="docs/images/cad-rack-pinion.png" alt="The 16-tooth pinion on the rack" width="46%">
<br><em>The Movement box, and the custom rack-and-pinion that raises it.</em>
</div>

The pinion is deliberately small in radius and thick in the tooth face. A larger pinion would give more rack travel per degree of servo rotation, but would demand proportionally more torque; testing showed the servo's 270° of travel already covers the full stroke needed, so the small-radius/high-torque-margin choice wins outright. The slides run at a **0.17 mm tolerance** — a tight fit that trades a little speed for a lot of precision, because backlash in this joint would show up directly as an unrepeatable gait.

### Legs and collars

Each leg is bolted to a steel rod, and the rod drops into a printed **collar**: a hollow cylinder with a rectangular bore cut exactly to the rod's section. The collar is screwed to the servo horn and carried by a support arch on the Movement box, which lets it rotate but not shift in any other direction. It also passes through a slot cut in the body's side wall, so it can ride up and down with the box.

<div align="center">
<img src="docs/images/anim-leg.gif" alt="A leg pivoting on its collar" width="40%">
<img src="docs/images/anim-collar.gif" alt="The collar turning inside its support arch" width="55%">
<br><em>Left: a leg pivoting on its collar. Right: inside the body, the servo horn turns the collar in its support arch, with the shaft running through the side-wall slot. Both are Fusion 360 motion studies of the final design.</em>
<br><br>
<img src="docs/images/collar-on-servo.jpg" alt="A printed collar test-fitted on a DS3235 servo" width="46%">
<img src="docs/images/cad-collar.png" alt="The collar CAD model mounted on its servo" width="46%">
<br><em>A printed collar test-fitted on a DS3235 servo (35 kg·cm), next to its CAD model.</em>
</div>

Putting all three motors inside the body is my main departure from the replica I used as a reference, which has its motors in the legs: this way the mass stays centred, and no cable ever has to run through a rotating joint.

### The control loop

`movimentoTars.py` runs a fixed 200 Hz loop driving three servo channels from a DualSense controller. It is short, but nearly every line is there to fix a specific real-world artefact:

```python
def set_servo_smoothed(ch, tgt, smoothing):
    tgt = clamp(tgt, MIN_ANGLE, MAX_ANGLE)          # never command an illegal angle
    nxt = lerp(current[ch], tgt, smoothing)         # ease toward the target
    if last_written[ch] is None or abs(nxt - last_written[ch]) >= ANGLE_EPS:
        kit.servo[ch].angle = nxt                   # only write if it actually moved
        last_written[ch] = nxt
    current[ch] = nxt
```

| Technique | Problem it solves |
|---|---|
| **Deadzone** (0.05 normalised) | Analogue sticks never rest at exactly zero; without it the servos twitch permanently |
| **Linear-interpolation smoothing** (0.18 sticks / 0.10 D-pad) | A raw stick-to-angle mapping produces violent steps that shake a 30 cm robot; interpolating toward the target over several loop iterations makes motion continuous |
| **Write threshold** (0.15°) | Re-sending an angle that hasn't meaningfully changed floods the I²C bus for nothing |
| **Non-blocking event drain** | `read_one()` in an inner loop empties the evdev queue each tick, so input never lags behind the control loop |
| **Servo parking in `finally`** | Whatever happens — crash, `Ctrl+C` — the servos return to centre and the input device is released |

### Why an external PWM driver instead of the Jetson's own pins

The Jetson can generate PWM directly. It generates *bad* PWM: the on-board oscillator is imprecise enough that servos jitter constantly, micro-moving even when commanded to hold still. Delegating waveform generation to the PCA9685's dedicated oscillator eliminates the jitter completely — and as a bonus, I²C drives up to 16 servos over just two pins (SDA for data, SCL for clock) with a digital protocol instead of an analogue one.

---

## Hardware

<div align="center">
<img src="docs/images/wiring-diagram.png" alt="Wiring diagram" width="700">
</div>

### Bill of materials

| Component | Spec | Role |
|---|---|---|
| NVIDIA Jetson Orin Nano Super | 8 GB unified, 67 TOPS, 40-pin GPIO | Brain — LLM inference *and* hardware control |
| Adafruit PCA9685 | 16-channel PWM, I²C `0x41` | Servo driver with a clean oscillator |
| 3 × servo | 35 kg·cm, 270°, 500–2500 µs | 1 × lift, 2 × leg rotation |
| LiPo battery | 3S, 12.6 V, 2200 mAh | Single power source for the whole robot |
| Buck converter | 12.6 V → 6 V | Servo rail |
| iPad 9.7" | over local network | External display for the live conversation |
| PS5 DualSense | Bluetooth / USB | Motion control |
| Speaker + microphone | — | Voice I/O |
| Steel rods, M2/M3 screws, heat-set inserts | — | Structural fixings |

### One design decision worth calling out

The servos need 6 V. The battery is 12.6 V. Why not just use a smaller battery?

Because **a servo fed directly from a discharging battery gets weaker as the battery drains.** By running a high-voltage pack into a buck converter that regulates down to a fixed 6 V, the servos see the same voltage — and deliver the same torque — from a full charge all the way down to the 11.3 V safety cut-off. Consistent behaviour across a whole session matters more than the small efficiency loss in the converter. The Jetson meanwhile accepts 9–20 V natively, so it taps the pack directly through a barrel jack, no conversion needed.

---

## Mechanical design and manufacturing

<div align="center">
<img alt="CAD model of the central section" src="docs/images/cad-central-section.png" width="31%">
<img alt="CAD model of the main body" src="docs/images/cad-main-body.png" width="31%">
<img alt="CAD model of the faceplate" src="docs/images/cad-faceplate.png" width="31%">
<br><em>Central section, main body, faceplate — all modelled from scratch in Fusion 360.</em>
</div>

Every structural part was designed in **Autodesk Fusion 360** and printed in FDM on a **Bambu Lab H2S** (340 × 320 × 340 mm build volume, 350 °C hotend, 65 °C heated chamber). PLA for prototypes, **PETG High Flow** for the final build — tougher and far more dimensionally stable over time.

### Slicing for structure, not for looks

Print settings were chosen for stiffness, because a flexing chassis destroys a gait that depends on repeatable geometry:

- **Grid infill at high density** — not the most material-efficient pattern, but the fastest to print and entirely adequate for the loads involved.
- **4 wall loops** — perimeters contribute far more to part stiffness than infill does.
- **Variable layer height** — coarse layers on large structural parts to save hours of print time, fine layers on small parts where fits, holes and mechanisms need real vertical resolution.

### Heat-set threaded inserts

<div align="center">
<img alt="A brass heat-set threaded insert" src="docs/images/heat-set-inserts.jpg" width="38%">
</div>

Nearly every screwed joint in the robot lands in a brass **heat-set insert** rather than tapped plastic. A screw threading directly into printed PLA or PETG survives maybe two or three assembly cycles before the thread strips. An insert, pressed in with a soldering iron set ~20 °C above the material's print temperature into a deliberately undersized hole, melts the surrounding plastic and fuses into the part — giving a metal thread that can be assembled and disassembled indefinitely. The CAD has to be drawn for it: hole diameters follow the manufacturer's insert-specific guidelines.

### Screws, not glue

Almost everything is bolted rather than bonded. This was a maintainability decision made early and never regretted: when a part turns out to be wrong — and on this project many did — I replace *that part*, not the entire sub-assembly it was glued into. Glue is reserved for prototyping and for parts that were designed as one body but split in two purely to avoid support material.

> **The thing nobody tells you about CAD:** the numbers in the model are never the numbers that come out of the printer. Humidity, filament moisture, machine tolerance, bed adhesion and calibration all shift the result. The rack pinion took **seven printed revisions**, adjusting internal dimensions each time — insert seat, screw clearance, tooth engagement — before the physical part behaved like the model on screen. Iteration isn't a sign that the design was wrong; it *is* the design process.

---

## From prototype to final robot

<div align="center">
<img src="docs/images/evolution-two-tars.png" alt="The prototype and the final robot side by side" width="80%">
<br><em>The prototype (left) and the final robot (right).</em>
</div>

The robot on this page is the second TARS. The first one carried the project from February to September 2025 as a working prototype: it proved the gait, the internal layout, the mechanisms and the screen. Then the Jetson and a 3S 2200 mAh battery big enough to run it had to go inside, and there was simply no room. So I scaled the whole robot by 150%, which in practice meant redesigning it: every mechanism stayed, but each one had to be re-engineered, because weight and loads grow much faster than the dimensions do.

### The prototype

<div align="center">
<img src="docs/images/proto-build.jpg" alt="Building the prototype: first printed parts, the Movement box with servos and rack, and the box installed in the body" width="100%">
<br><em>Building the prototype: the first printed parts (servo mounts, pinions, test racks), its Movement box with servos and rack, and the box installed in the body.</em>
</div>

### Same architecture, 150% larger

<table>
<tr><th width="50%">Prototype</th><th width="50%">Final</th></tr>
<tr>
<td align="center"><img src="docs/images/proto-perspective.png" alt="Prototype interior, perspective view"></td>
<td align="center"><img src="docs/images/final-perspective.png" alt="Final robot interior, perspective view"></td>
</tr>
<tr>
<td align="center"><img src="docs/images/proto-top.png" alt="Prototype interior, top view"></td>
<td align="center"><img src="docs/images/final-top.png" alt="Final robot interior, top view"></td>
</tr>
</table>

<sub>The views are not to scale: each one fills its cell. The front views at the top of this section show the real size difference.</sub>

The layout never changed: lift servo and rack in the centre, the two leg servos on the Movement box, a leg on either side. What changed is everything that has to carry load.

### What had to be re-engineered

<table>
<tr><th>Change</th><th width="32%">Prototype</th><th width="32%">Final</th></tr>
<tr>
<td><b>Slides</b><br><br>The trapezoidal profile and its negative were complex and too fragile for a much heavier Movement box. They became two simple triangles, the upper one locking the other's movement on the Z axis. Simpler <i>and</i> stronger.</td>
<td align="center"><img src="docs/images/slides-before.png" alt="Prototype slide profile"></td>
<td align="center"><img src="docs/images/slides-after.png" alt="Final triangular slide profile"></td>
</tr>
<tr>
<td><b>Collars and support arches</b><br><br>At the small scale the collar was short enough to carry itself. At 150% it cantilevered, so the Movement box gained arches that let it rotate but not move. The collar itself went from 1 heat-set insert to 4 on the rod side, and from 1 to 2 on the servo-horn side.</td>
<td align="center"><img src="docs/images/arch-before.png" alt="Prototype collar without support arch"></td>
<td align="center"><img src="docs/images/arch-after.png" alt="Final collar with support arch and extra inserts"></td>
</tr>
<tr>
<td><b>Rack and pinion</b><br><br>Same ratio, much thicker teeth. The original was simply too small to lift a 30 cm robot.</td>
<td align="center"><img src="docs/images/rack-before.png" alt="Prototype Movement box with the original rack and pinion"></td>
<td align="center"><img src="docs/images/rack-after.png" alt="Final, thicker pinion on the new rack"></td>
</tr>
</table>

---

## Engineering problems and how I solved them

<details open>
<summary><b>Choosing the compute board — three attempts before the right answer</b></summary>

<br>

**Attempt 1 — Raspberry Pi 5 alone.** Available, cheap, more than capable of handling the hardware side. I assumed it could also run a small (~1 B parameter) language model. After extensive practical testing: it could not, not at any speed that resembles conversation.

**Attempt 2 — Raspberry Pi 5 + an AI HAT.** The accelerator turned out to target computer-vision workloads, not language model inference. Wrong tool.

**Attempt 3 — Raspberry Pi 5 for hardware + Khadas Edge 2 for AI.** A genuinely interesting board (6 TOPS, far better than the Pi), but a dual-board architecture is wasteful in a battery-powered robot — two boards, two power draws, twice the volume, for one machine. It died on a hardware detail: the Khadas can only be powered over USB-C, with no external power pins, and I was not going to invasively modify the board.

**The answer — Jetson Orin Nano Super.** It was the right choice from day one and I knew it; it simply wasn't purchasable when I started. It handles the GPIO and the I²C bus *and* delivers 67 TOPS in a small, power-efficient package. It became available mid-project and I switched.

**What I did with the Pi anyway:** I wrote and debugged the entire motion program on the Raspberry Pi first, deliberately. It's cheaper to destroy. Only once the servo control was proven did I port it to the Jetson and add the AI layer — which meant that when something broke on the Jetson, I knew it wasn't the motion code.

<div align="center">
<img src="docs/images/raspberry-mount.jpg" alt="The Raspberry Pi 5 on its printed mount" width="45%">
<br><em>The Raspberry Pi 5 on the printed mount I designed for it, during motion development.</em>
</div>

</details>

<details open>
<summary><b>Making the Jetson admit what it is</b></summary>

<br>

The Orin Nano Super was new enough that the CircuitPython/Blinka hardware abstraction layer didn't recognise it, and PyTorch's distributed module isn't fully wired up on the platform. Two small compatibility shims solve both:

```python
os.environ["JETSON_MODEL_NAME"] = "JETSON_ORIN_NANO"   # tell Blinka which board this is
```

```python
# Fill in only the torch.distributed attributes the libraries call but the platform lacks
for name, fn in {"is_available": _false, "is_initialized": _false,
                 "get_rank": _zero,     "get_world_size": _one,
                 "barrier": _noop,      "init_process_group": _noop,
                 "destroy_process_group": _noop}.items():
    if not hasattr(_dist, name):
        setattr(_dist, name, fn)
```

Neither is elegant. Both are the difference between a library importing and a project stalling for a week — and working on brand-new hardware means accepting that a certain amount of your time goes into meeting the platform where it currently is.

</details>

---

## Repository structure

```
AI_TARS/
├── src/
│   ├── aiTars.py            # Voice assistant: wake word → STT → RAG → LLM → TTS
│   ├── movimentoTars.py     # 200 Hz servo control loop from a DualSense controller
│   └── unificatore.sh       # Orchestrator: boots and supervises all three processes
├── hardware/
│   ├── cad/
│   │   ├── tars/            # Final 30 cm robot — printable STLs + assembly .glb
│   │   └── prototype/       # First-generation smaller robot
│   └── electronics/         # KiCad schematic
├── docs/
│   ├── images/              # Photos, CAD renders, motion studies, diagrams
│   ├── diagrams/            # Mermaid source of the architecture diagram
│   └── AI_TARS_thesis_IT.pdf # Full 70-page written thesis (Italian, LaTeX)
├── requirements.txt
└── README.md
```

📄 **[The complete written thesis is included in this repository](docs/AI_TARS_thesis_IT.pdf)** — ~70 pages in Italian, written in LaTeX, covering the theory (neural networks, the Transformer architecture, attention, RAG), the full mechanical design, every code file line-by-line commented, and the complete working diary from February to December 2025.

---

## Running it

> This is documentation of a working system on specific hardware, not a plug-and-play kit. The paths below assume the Jetson layout I used.

<details>
<summary><b>Prerequisites</b></summary>

<br>

- NVIDIA Jetson Orin Nano Super with JetPack
- [`llama.cpp`](https://github.com/ggerganov/llama.cpp) built with CUDA, in `~/llama.cpp`
- `gemma-2-2b-it-Q4_K_S.gguf` in `~/llama.cpp/models/`
- [Piper](https://github.com/rhasspy/piper) built in `~/piper`, with `en_US-ryan-high.onnx` installed
- A Picovoice account for a free Porcupine access key, and a `Hey-tars` `.ppn` keyword file
- PCA9685 wired to the I²C bus, servos on channels 0–2
- A DualSense controller paired over Bluetooth

</details>

**1 · Install the Python dependencies**

```bash
python3 -m venv assistant-env
source assistant-env/bin/activate
pip install -r requirements.txt
```

**2 · Provide your Porcupine access key**

The key is read from the environment — it is deliberately *not* committed to this repository:

```bash
export PORCUPINE_ACCESS_KEY="your-key-from-console.picovoice.ai"
export PORCUPINE_KEYWORD_PATH="$HOME/orin_nano_assistant/Hey-tars_en_raspberry-pi_v3_0_0.ppn"
```

**3 · Launch everything**

```bash
chmod +x src/unificatore.sh
./src/unificatore.sh
```

The script clears the CUDA cache, kills any stale processes, starts the `llama.cpp` server, waits 10 seconds for the model to load, then opens the assistant and the motion controller in their own terminals. `Ctrl+C` in the launcher window shuts all three down cleanly.

**4 · Talk to it**

Say **"Hey TARS"**, wait for the beep, ask your question. Move it with the DualSense: left stick and right stick rotate the legs, D-pad raises and lowers the Movement box.

---

## What I learned

This project ran for ten months and most of what I got out of it wasn't in the syllabus.

**Systems and embedded Linux.** I had never used Linux before this project; I now navigate it comfortably. I had never used an I²C peripheral, never programmed a single-board computer in Python — my microcontroller experience was Arduino and C++. Getting a 200 Hz real-time control loop and a GPU inference workload to coexist on one board taught me more about scheduling, memory and process supervision than any amount of reading would have.

**Applied machine learning.** I studied neural networks from the ground up to write this: how a node computes `y = f(Wx + b)`, what a Transformer layer actually does, how attention builds `Q`, `K` and `V` from an embedding and re-weights every token against every other, why an LLM is fundamentally an enormous set of conditional probabilities `P(wₜ | w₁...wₜ₋₁)`, and how RAG grounds a model without retraining it. I don't just call the libraries — I understand every generation parameter I set and what it does to the output.

**Optimisation as a first-class constraint.** The single most valuable lesson. On an 8 GB unified-memory board, "make it work" and "make it fast" are the same problem. Every choice in `aiTars.py` — INT8 quantisation, `beam_size=1`, CPU/GPU placement, streaming the TTS, RAG instead of a long prompt — exists because the naive version was too slow to be worth building.

**Mechanical design and fabrication.** Fusion 360 from a mediocre level to designing functioning mechanisms — rack and pinion, dovetail slides, tolerance stacks. Heat-set inserts, which raised the quality of everything I 3D print. Soldering AWG 12 power cable, which is nothing like the thin Arduino wiring I was used to.

**Engineering tools and communication.** EasyEDA and KiCad for schematic capture. draw.io for flowcharts — in a robotics project the value of a diagram becomes obvious immediately. LaTeX and Overleaf for the thesis, chosen over Word specifically for how it handles code listings and mathematical notation.

**And the meta-lesson:** three of my architecture decisions were wrong before one was right. The Pi wasn't enough; the AI HAT was the wrong accelerator; the dual-board design was a dead end. None of that was wasted time — each failure narrowed the requirements, and the LEGO prototype I built in week one is what stopped me from committing an entire CAD model to a gait that would have fallen over.

---

## Roadmap

- [ ] **Voice-controlled locomotion** — connect the language model to the motion program so *"Hey TARS, go forward"* or *"turn right"* actually drives the servos, either through generative intent parsing or a fixed command vocabulary.
- [ ] **Offloaded inference** — run a substantially larger model on an external machine over the local network, keeping the Jetson as the real-time hardware controller. Bigger model, longer and more precise answers, without the unified-memory ceiling.
- [ ] **Closed-loop gait** — an IMU to detect tipping and correct mid-step, rather than running the gait open-loop.

---

## Credits and license

**Inspiration and thanks** to Christopher Nolan for the character, to [Travis (gptars)](https://www.youtube.com/@gptars) for showing that an AI-driven TARS replica was possible, and to Charles Diaz for the simplified three-slab miniature form. The mechanism inside this robot — motors in the central body rather than in the legs, so the mass stays centred and no cables have to run through the rotating axes — is my own redesign.

**Supervised by** Prof. Mattia Bergomi and Prof. Nicola Dal Pian, Liceo Cantonale di Mendrisio.

| | |
|---|---|
| **Code** (`src/`) | [MIT License](LICENSE) |
| **Hardware, CAD and documentation** (`hardware/`, `docs/`) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

---

<div align="center">

**Federico Colapicchioni** · [github.com/fcolapicchioni](https://github.com/fcolapicchioni)

*"Everybody good? Plenty of slaves for my robot colony?"*

</div>
