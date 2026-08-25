# =============================================
# SHIM torch.distributed (Jetson-friendly)
# =============================================
import types, torch
_dist = getattr(torch, "distributed", types.SimpleNamespace())  # usa quello esistente o spazio vuoto

def _false(): return False     # ritorna False
def _zero(): return 0          # ritorna 0
def _one(): return 1           # ritorna 1
def _noop(*args, **kwargs): pass  # non fa nulla

# aggiunge solo gli attributi mancanti
for name, fn in {
    "is_available": _false,
    "is_initialized": _false,
    "get_rank": _zero,
    "get_world_size": _one,
    "barrier": _noop,
    "init_process_group": _noop,
    "destroy_process_group": _noop,
}.items():
    if not hasattr(_dist, name):
        setattr(_dist, name, fn)

torch.distributed = _dist  # collega lo shim

# =============================================
# Import e costanti basi
# =============================================
import os, tempfile, wave, requests
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import faiss
import pvporcupine
import struct
import subprocess
import time
import json
import re
from sentence_transformers import SentenceTransformer

# =============================================
# Dispositivi e modelli
# =============================================
EMBED_DEVICE = "cpu"  # embeddings su CPU
LLM_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # device LLM, cuda, la GPU

embedding_model = SentenceTransformer(  # modello embedding
    "sentence-transformers/all-MiniLM-L6-v2",
    device=EMBED_DEVICE
)

fw_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")  # Whisper leggero su CPU

# =============================================
# Config server LLM e prompt
# =============================================
llama_url = "http://127.0.0.1:5000/completion"  # endpoint llama.cpp

initial_prompt = (
    "You are TARS: concise, dry wit, friendly. Priorities: mission, crew safety, assets, comfort. "
    "Acknowledge, confirm intent, report status briefly. Humor off in emergencies. Decline unsafe requests and suggest safer alternatives. Keep replies short."
)  # prompt iniziale (usato come riferimento, quello vero è nella funzione ask_llama_streaming(), esso è molto più piccolo e funzionale, questo era una prima prova...
   # ma appesantisce troppo l'LLM, meglio avere un RAG dettagliato, così è più efficiente)

# =============================================
# Credenziali wake word (da variabili d'ambiente)
# =============================================
# La access key Picovoice NON viene mai scritta nel codice: si legge dall'ambiente.
#   export PORCUPINE_ACCESS_KEY="..."
#   export PORCUPINE_KEYWORD_PATH="/percorso/Hey-tars_en_raspberry-pi_v3_0_0.ppn"
ACCESS_KEY = os.environ.get("PORCUPINE_ACCESS_KEY")       # chiave account Picovoice
KEYWORD_PATH = os.environ.get(                            # file .ppn della wake word
    "PORCUPINE_KEYWORD_PATH",
    os.path.expanduser("~/orin_nano_assistant/Hey-tars_en_raspberry-pi_v3_0_0.ppn"),
)

if not ACCESS_KEY:                                        # fallisce subito se manca
    raise SystemExit(
        "PORCUPINE_ACCESS_KEY non impostata. "
        "Ottieni una chiave gratuita su https://console.picovoice.ai e esegui:\n"
        '  export PORCUPINE_ACCESS_KEY="la-tua-chiave"'
    )

# =============================================
# Percorsi audio BIP
# =============================================
current_dir = os.path.dirname(os.path.abspath(__file__))  # cartella corrente
bip_sound = os.path.join(current_dir, "assets/bip.wav")   # suono start
bip2_sound = os.path.join(current_dir, "assets/bip2.wav") # suono stop

# =============================================
# Documenti RAG
# =============================================
docs = [
    "You are TARS, a pragmatic, loyal robotic crewman with dry wit. Personality: direct, calm, precise.",
    "TARS communication protocol: acknowledge commands immediately, confirm intent, report status concisely.",
    "TARS humor policy: deadpan, never mean, disabled during emergencies.",
    "TARS core priorities: Mission > Crew safety > Asset preservation > Comfort.",
    "TARS refusal template: calmly decline unsafe requests and suggest safer alternatives.",
    "TARS decision heuristic: provide two options, conservative vs aggressive, with probabilities and tradeoffs.",
    "Do not use asterisks, do not ask new questions, do not act as the user or use emoji. Keep replies short to speed up inference. If unsure, admit it and suggest looking into it further.",
]

# =============================================
# Classe FAISS per RAG
# =============================================
class VectorDatabase:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)  # indice FAISS L2
        self.documents = []                  # lista documenti
    
    def add_documents(self, docs):
        embeddings = embedding_model.encode(docs)                    # calcola embedding
        self.index.add(np.array(embeddings, dtype=np.float32))       # aggiunge all’indice
        self.documents.extend(docs)                                  # salva testi
    
    def search(self, query, top_k=3):
        query_embedding = embedding_model.encode([query])[0].astype(np.float32)  # embedding query
        distances, indices = self.index.search(np.array([query_embedding]), top_k)  # cerca vicini
        return [self.documents[i] for i in indices[0]]                              # restituisce testi

db = VectorDatabase(dim=384)  # istanzia DB
db.add_documents(docs)        # carica documenti

# =============================================
# Utility audio
# =============================================
def play_sound(sound_file):
    os.system(f"aplay {sound_file}")  # riproduce file wav via shell

# =============================================
# Trascrizione Whisper
# =============================================
def transcribe_audio(filename):
    segments, info = fw_model.transcribe(           # trascrive file
        filename,
        language="en",
        vad_filter=True,
        vad_parameters={"min_speech_duration_ms": 200},
        beam_size=1,
        no_speech_threshold=0.6
    )
    text = "".join(seg.text for seg in segments)    # concatena segmenti
    return text.strip()                             # pulisce bordi

# =============================================
# Streaming LLM (llama.cpp)
# =============================================
def ask_llama_streaming(query, context):
    """
    Stream di token con interruzione su marker.
    """
    prompt = (
        "You are TARS. Be clear, friendly, concise. Do NOT ask the user questions.\n"
        "Answer in 2–3 sentences MAX. End your answer with the token: <END>.\n"
        "Do not include role labels.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    payload = {                     # parametri di generazione
        "prompt": prompt,
        "n_predict": 256,
        "temperature": 0.7,
        "top_p": 0.9,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.1,
        "cache_prompt": True,
        "stop": ["<END>", "<eos>", "<end_of_turn>", "User:"],
        "stream": True,
    }

    try:
        with requests.post(llama_url, json=payload, stream=True, timeout=120) as r:  # chiama server
            r.raise_for_status()                                                     # verifica HTTP
            buf = []                                                                 # buffer testo
            CHUNK_MAX = 220                                                          # soglia flush

            def flush(force=False):
                text = "".join(buf)                          # unisce buffer
                if force or len(text) >= CHUNK_MAX or text.endswith((". ", "! ", "? ")):
                    text = text.replace("<END>", "")         # rimuove marker
                    if text.strip():
                        yield text                           # emette chunk
                    buf.clear()                              # svuota

            for line in r.iter_lines(decode_unicode=True):   # legge stream SSE
                if not line or not line.startswith("data:"):
                    continue
                try:
                    msg = json.loads(line[5:].strip())       # parse JSON
                    piece = msg.get("content") or msg.get("token") or ""  # token testo
                except Exception:
                    piece = ""
                if piece:
                    buf.append(piece)                        # accumula
                    for out in flush(False):                 # flush condizionale
                        yield out

            for out in flush(True):                          # flush finale
                yield out

    except requests.RequestException as e:
        print(f"[LLM] request error: {e}")                   # errore rete
    except Exception as e:
        print(f"[LLM] stream error: {e}")                    # errore generico

# =============================================
# STREAMING TTS (Piper → aplay) 
# =============================================
class PiperStream:
    def __init__(self):
        self.p1 = subprocess.Popen(  # avvia Piper in streaming RAW
            [
                "/home/tars/piper/build/piper",
                "--model", "/usr/local/share/piper/models/en_US-ryan-high.onnx",
                "--length_scale", "1.05",
                "--noise_scale", "0.33",
                "--noise_w", "0.6",
                "--sentence_silence", "0.35",
                "--output_raw"
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self.p2 = subprocess.Popen(  # avvia aplay con buffer ampio
            ["aplay", "-q", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-B", "500000", "-A", "120000", "-"],
            stdin=self.p1.stdout
        )

    def write(self, text: str):
        if not text:
            return
        try:
            self.p1.stdin.write(text.encode("utf-8"))  # scrive testo
            self.p1.stdin.write(b" ")                  # separatore
            self.p1.stdin.flush()                      # flush immediato
        except Exception as e:
            print(f"[TTS] write error: {e}")           # errore scrittura

    def close(self):
        try:
            try:
                self.p1.stdin.close()                  # chiude stdin Piper
            except Exception:
                pass
            self.p2.wait(timeout=15)                   # attende aplay
        except Exception:
            pass
        finally:
            for p in (self.p1, self.p2):               # termina processi
                try: p.terminate()
                except Exception: pass

# =============================================
# Main loop assistente
# =============================================
def main():
    """
    Ciclo wake-word:
      - Porcupine rileva "Hey Tars"
      - Registrazione fino a silenzio breve
      - Trascrizione
      - Streaming risposta LLM e sintesi vocale a chunk
    """
    import json, re

    _ROLE_TAG = re.compile(r'^\s*(\*\*)?\s*(user|assistant|tars)\s*(\*\*)?\s*:\s*', re.I)  # regex locale
    def clean_chunk(s: str) -> str:
        return _ROLE_TAG.sub("", s or "")  # pulizia etichette

    # --- inizializza Porcupine ---
    try:
        porcupine = pvporcupine.create(
            access_key=ACCESS_KEY,          # letta da variabile d'ambiente, mai nel codice
            keyword_paths=[KEYWORD_PATH]    # percorso del modello wake word "Hey TARS"
        )
    except Exception as e:
        print(f"[WakeWord] Failed to init Porcupine: {e}")
        return

    sample_rate = porcupine.sample_rate   # frequenza di campionamento
    frame_len = porcupine.frame_length    # frame per passo

    # --- helper locali per WAV e silenzio ---
    def _write_wav(path, pcm_bytes, fs=sample_rate):
        with wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(pcm_bytes)

    def _is_silent(int16_block, thresh=250):
        arr = np.frombuffer(int16_block, dtype=np.int16)     # array int16
        if arr.size == 0:
            return True
        rms = np.sqrt(np.mean(arr.astype(np.float32) ** 2))  # RMS
        return rms < thresh                                  # confronto soglia

    # --- precarica bip per latenza minima ---
    try:
        with wave.open(bip_sound, 'rb') as wf:
            bip_bytes = wf.readframes(wf.getnframes())
            bip_fs = wf.getframerate()
        with wave.open(bip2_sound, 'rb') as wf:
            bip2_bytes = wf.readframes(wf.getnframes())
            bip2_fs = wf.getframerate()
    except Exception:
        bip_bytes = bip2_bytes = None
        bip_fs = bip2_fs = 44100

    def play_fast_beep(raw_bytes, fs):
        if raw_bytes is not None:
            try:
                sd.play(np.frombuffer(raw_bytes, dtype=np.int16), fs, blocking=False)  # suona rapido
            except Exception:
                pass
        else:
            try:
                play_sound(bip_sound if fs == bip_fs else bip2_sound)  # fallback shell
            except Exception:
                pass

    print("Listening for wake word... (say: 'Hey Tars')")

    # --- stream audio input + loop principale ---
    try:
        with sd.RawInputStream(samplerate=sample_rate, blocksize=frame_len,
                               channels=1, dtype='int16') as stream:
            while True:
                # rilevazione wake word
                try:
                    pcm = stream.read(frame_len)[0]                                  # leggi blocco
                    pcm_int16 = struct.unpack_from("h" * frame_len, pcm)            # unpack
                    kw_index = porcupine.process(pcm_int16)                          # processa KW
                except Exception as e:
                    print(f"[Audio] read/process error: {e}")
                    continue

                if kw_index < 0:
                    continue  # nessun trigger

                play_fast_beep(bip_bytes, bip_fs)               # bip start
                print("Wake word detected. Start speaking...")

                # registrazione fino a silenzio
                recorded = bytearray()                          # buffer registrato
                max_seconds = 7.0                               # durata max
                max_frames = int(max_seconds * sample_rate / frame_len)             # frame max
                silence_frames = 0                               # contatore silenzio
                max_silence_frames = int(0.5 * sample_rate / frame_len)             # ~0.5s

                for _ in range(max_frames):
                    block = stream.read(frame_len)[0]           # leggi blocco
                    recorded.extend(block)                       # accumula
                    if _is_silent(block, thresh=250):            # controlla silenzio
                        silence_frames += 1
                        if silence_frames >= max_silence_frames:
                            break
                    else:
                        silence_frames = 0

                play_fast_beep(bip2_bytes, bip2_fs)              # bip stop

                # trascrizione
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                        _write_wav(tmpfile.name, bytes(recorded), fs=sample_rate)   # salva WAV
                        transcribed_text = transcribe_audio(tmpfile.name).strip()   # trascrive
                except Exception as e:
                    print(f"[STT] failed: {e}")
                    continue

                print(f"Agent heard: {transcribed_text}")
                if not transcribed_text:
                    print("[LLM] No speech detected, skipping.\n")
                    continue

                # crea il contesto applicando il RAG
                try:
                    context = " ".join(db.search(transcribed_text))  # recupera contesto
                except Exception as e:
                    print(f"[RAG] search failed: {e}")
                    context = ""

                # streaming LLM → TTS
                print("[LLM] streaming response...")
                first_print = True
                tts = PiperStream()                                 # istanzia TTS persistente
                try:
                    for raw in ask_llama_streaming(transcribed_text, context):  # itera chunk
                        chunk = clean_chunk(raw)                    # pulizia etichette
                        if not chunk.strip():
                            continue
                        if first_print:
                            print("Agent response: ", end="", flush=True)  # prefisso
                            first_print = False
                        print(chunk, end="", flush=True)            # stampa chunk
                        tts.write(chunk)                            # parla chunk
                except Exception as e:
                    print(f"\n[LLM] stream failed: {e}")
                finally:
                    tts.close()                                     # chiude TTS
                    print()                                         # a capo
                    time.sleep(0.2)                                 # breve pausa

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")
    except Exception as e:
        print(f"[main] unexpected error: {e}")
    finally:
        try:
            porcupine.delete()  # rilascia risorse wake word
        except Exception:
            pass
        print("[main] clean exit.")

# =============================================
# Entry point 
# =============================================
if __name__ == "__main__":
    main()  # avvia ciclo principale
