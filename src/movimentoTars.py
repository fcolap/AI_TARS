#!/usr/bin/env python3                 # Shebang: esegui con l'interprete Python 3 del sistema.
import os                              # Modulo standard per variabili d'ambiente e operazioni di OS.
# >>> Necessario così che Blinka trova il Jetson Orin Nano, modello mio troppo nuovo e non ancora completamente supportato <<<
os.environ["JETSON_MODEL_NAME"] = "JETSON_ORIN_NANO"  # Suggerisce a Blinka quale Jetson stai usando.

import sys, time                       # sys per exit/log, time per sleep/timing.
import board, busio                    # Blinka: mappatura pin e I2C/SPI/UART.
from adafruit_servokit import ServoKit # Driver Adafruit per PCA9685→servi.
from evdev import InputDevice, ecodes, AbsInfo, list_devices  # Lettura eventi input Linux.

# =========================
# CONFIG
# =========================
PCA9685_ADDRESS = 0x41                 # Indirizzo I2C del tuo PCA9685 (default di solito 0x40).
PWM_FREQUENCY_HZ = 50                  # Frequenza PWM per servi standard (50Hz).

# Channels
CH_DPAD = 0                            # Canale servo controllato dal D-pad (nudge continuo).
CH_LS_Y = 1                            # Canale servo controllato dallo stick sinistro (asse Y).
CH_RS_Y = 2                            # Canale servo controllato dallo stick destro (asse Y/axis 5).

# Servo specs
ACTUATION_RANGE = 270                  # Escursione angolare del servo (270° è l'escursione dei miei servi)
PULSE_MIN_US = 500                     # Larghezza impulso minima (µs).
PULSE_MAX_US = 2500                    # Larghezza impulso massima (µs).

# Control tuning
LOOP_HZ = 200                          # Frequenza del ciclo di controllo (200 Hz).
STICK_DEADZONE = 0.05                  # Zona morta per gli stick (valore normalizzato).
STICK_SMOOTHING = 0.18                 # Fattore di smoothing per stick (0=istantaneo, 1=lento).
DPAD_SMOOTHING  = 0.10                 # Fattore di smoothing per D-pad.
DPAD_SPEED_DEG_PER_SEC = 30000         # Velocità “nudge” in deg/s.
ANGLE_EPS = 0.15                       # Soglia minima di variazione per scrivere sul servo.
PRINT_EVERY_S = 0.25                   # Intervallo per i print di debug.

# DualSense codes
AXIS_LY   = ecodes.ABS_Y               # Codice evdev per asse Y stick sinistro.
AXIS_RY5  = ecodes.ABS_RZ              # Codice evdev per “axis 5”, lo stick destro.
AXIS_HATY = ecodes.ABS_HAT0Y           # Codice evdev per HAT verticale (D-pad Y).
BTN_DPAD_UP = ecodes.BTN_DPAD_UP       # Fallback: bottone D-pad su.
BTN_DPAD_DOWN = ecodes.BTN_DPAD_DOWN   # Fallback: bottone D-pad giù.
RIGHT_STICK_INVERTED = False           # Inversione asse stick destro.
LEFT_STICK_INVERTED = True             # Inversione asse stick sinistro.

# =========================
# I2C / PCA9685
# =========================
print("Initialising I2C on pins 3(SDA)/5(SCL) (Jetson bus 7 via Blinka mapping)")
i2c = busio.I2C(board.SCL, board.SDA)  # Crea bus I2C usando i pin SCL/SDA “board.*” di Blinka.

print(f"Creating ServoKit @ address 0x{PCA9685_ADDRESS:02X}")
kit = ServoKit(channels=16, i2c=i2c, address=PCA9685_ADDRESS)  # Istanzia ServoKit per 16 canali.
try:
    kit._pca.frequency = PWM_FREQUENCY_HZ  # Imposta frequenza (usa attributo interno _pca).
except Exception:
    try: kit.frequency = PWM_FREQUENCY_HZ  # Fallback: alcune versioni espongono .frequency pubblico.
    except Exception: pass                  # Se fallisce comunque, ignora.

MIN_ANGLE = 0                              # Angolo minimo in gradi.
MAX_ANGLE = ACTUATION_RANGE                # Angolo massimo in gradi (da config).
MID_ANGLE = (MIN_ANGLE + MAX_ANGLE) / 2.0  # Mezz’angolo (centro range).

for ch in (CH_DPAD, CH_LS_Y, CH_RS_Y):     # Inizializza i 3 canali usati.
    s = kit.servo[ch]                      # Accedi all’oggetto servo del canale.
    s.actuation_range = ACTUATION_RANGE    # Applica escursione (270 nel mio caso).
    s.set_pulse_width_range(PULSE_MIN_US, PULSE_MAX_US)  # Limiti pulse.
    s.angle = MID_ANGLE                    # Porta all’angolo centrale all’avvio.

# =========================
# Helpers
# =========================
def clamp(v, lo, hi): return max(lo, min(hi, v))  # Limita v nel range [lo, hi].
def lerp(a, b, t): return a + (b - a) * t         # Interpolazione lineare (per smoothing).

def norm_axis(value, info: AbsInfo):
    vmin, vmax = info.min, info.max        # Range grezzo evdev dell’asse.
    if vmax == vmin:
        return 0.0                         # Evita div/0 se range invalido.
    center = (vmin + vmax) / 2.0           # Centro dell’asse.
    half = (vmax - vmin) / 2.0             # Semiampiezza.
    return clamp((value - center) / half, -1.0, 1.0)  # Normalizza in [-1, 1].

def axis_to_angle(axis_val, invert=False):
    if invert:
        axis_val = -axis_val               # Inversione opzionale.
    if abs(axis_val) < STICK_DEADZONE:
        axis_val = 0.0                     # Applica deadzone.
    norm01 = (axis_val + 1.0) / 2.0        # Mappa [-1,1] → [0,1].
    return MIN_ANGLE + norm01 * (MAX_ANGLE - MIN_ANGLE)  # [0,1] → [MIN,MAX] gradi.

last_written = {CH_DPAD: None, CH_LS_Y: None, CH_RS_Y: None}  # Ultimo valore inviato (per EPS).
current = {CH_DPAD: MID_ANGLE, CH_LS_Y: MID_ANGLE, CH_RS_Y: MID_ANGLE}  # Stato attuale smussato.
target  = dict(current)                   # Target desiderato (prima dello smoothing).

def set_servo_smoothed(ch, tgt, smoothing):
    tgt = clamp(tgt, MIN_ANGLE, MAX_ANGLE)           # Limita target a range legale.
    nxt = lerp(current[ch], tgt, smoothing)          # Applica smoothing (LERP).
    if last_written[ch] is None or abs(nxt - last_written[ch]) >= ANGLE_EPS:
        kit.servo[ch].angle = nxt                    # Scrivi solo se cambia abbastanza.
        last_written[ch] = nxt                       # Aggiorna ultimo valore inviato.
    current[ch] = nxt                                # Aggiorna stato corrente.

# =========================
# Controller
# =========================
def find_dualsense():
    for path in list_devices():                      # Scansiona tutti i device input.
        dev = InputDevice(path)                      # Istanzia device evdev.
        name = (dev.name or "").lower()              # Nome lowercase per matching.
        if any(k in name for k in ("dualsense", "wireless controller", "playstation", "sony")):
            return dev                               # Ritorna il primo che matcha.
        dev.close()                                  # Chiudi device non usati.
    return None                                      # Se non trovato, None.

print("Looking for PS5 DualSense… (press PS button if sleeping)")
dev = find_dualsense()                               # Prova a trovare il controller.
if dev is None:
    print("ERROR: No DualSense / Wireless Controller found.")
    sys.exit(1)                                      # Esci se non trovato.

print(f"Using device: {dev.path} | {dev.name}")      # Log del device selezionato.
abs_caps = dev.capabilities().get(ecodes.EV_ABS, []) # Capabilities per eventi assi (EV_ABS).
absinfo = {code: dev.absinfo(code) for code, *_ in abs_caps}  # Mappa code→AbsInfo.

# Stato le variabili
ly_val = 0.0                                         # Valore normalizzato Y stick sinistro.
ry_val = 0.0                                         # Valore normalizzato Y stick destro.
dpad_y = 0                                           # Stato D-pad verticale (-1 su, +1 giù).
btn_up = 0                                           # Fallback: bottone su.
btn_down = 0                                         # Fallback: bottone giù.

# =========================
# Loop principale
# =========================
try:
    try:
        dev.grab()                                   # Prova a “grabbare” il device.
    except Exception:
        pass                                         # Se non riesce, prosegui lo stesso.

    print("Controls:")
    print(f"  Left stick (Y)       → CH{CH_LS_Y}")
    print(f"  Right stick (axis 5) → CH{CH_RS_Y} (inverted)")  
    print(f"  D-pad Up/Down (hold) → CH{CH_DPAD} (continuous)")
    print("Ctrl+C to quit.\n")

    period = 1.0 / LOOP_HZ                           # Durata attesa per ogni ciclo (per mantenere 200Hz).
    t_prev_print = time.time()                       # Timestamp per rate-limit dei print.

    while True:
        t0 = time.time()                             # Inizio ciclo (per timing e dt D-pad).
        while True:
            ev = dev.read_one()                      # Leggi un singolo evento (non-blocking).
            if ev is None:
                break                                # Niente da leggere → esci dal drain.
            if ev.type == ecodes.EV_ABS:             # Evento di tipo asse analogico/HAT.
                ai = absinfo.get(ev.code)            # Ottieni AbsInfo per normalizzare.
                if not ai:
                    continue                         # Se non noto, salta.
                if ev.code == AXIS_LY:
                    ly_val = norm_axis(ev.value, ai) # Normalizza in [-1,1] lo stick sinistro Y.
                elif ev.code == AXIS_RY5:
                    ry_val = norm_axis(ev.value, ai) # Normalizza “axis 5” (RZ), lo stick destro.
                elif ev.code == AXIS_HATY:
                    dpad_y = int(ev.value)           # HAT: -1 su, +1 giù, 0 neutro.
            elif ev.type == ecodes.EV_KEY:           # Evento di tipo tasto (fallback D-pad).
                if ev.code == BTN_DPAD_UP:
                    btn_up = 1 if ev.value else 0
                    if AXIS_HATY not in absinfo:
                        dpad_y = -1 if btn_up else (+1 if btn_down else 0)
                elif ev.code == BTN_DPAD_DOWN:
                    btn_down = 1 if ev.value else 0
                    if AXIS_HATY not in absinfo:
                        dpad_y = +1 if btn_down else (-1 if btn_up else 0)

        # ---- Prendo l'angolo target dagli stick ----
        target[CH_LS_Y] = axis_to_angle(ly_val, invert=LEFT_STICK_INVERTED)   # Mappa LY→gradi (stick sinistro)(con inversione se richiesta).
        target[CH_RS_Y] = axis_to_angle(ry_val, invert=RIGHT_STICK_INVERTED)  # Mappa RY5→gradi (stick destro)(con inversione se richiesta).

        # ---- D-pad, se schiacciato continuo movimento ----
        now = time.time()                              # Timestamp corrente per dt.
        dt = max(now - t0, 0.0)                        # dt del ciclo (>=0).
        if dpad_y == -1:
            target[CH_DPAD] = clamp(target[CH_DPAD] + DPAD_SPEED_DEG_PER_SEC * dt, MIN_ANGLE, MAX_ANGLE)
        elif dpad_y == +1:
            target[CH_DPAD] = clamp(target[CH_DPAD] - DPAD_SPEED_DEG_PER_SEC * dt, MIN_ANGLE, MAX_ANGLE)

        # ---- Applico tutti gli smoothing ----
        set_servo_smoothed(CH_DPAD, target[CH_DPAD], DPAD_SMOOTHING)  # Applica smoothing al D-pad.
        set_servo_smoothed(CH_LS_Y, target[CH_LS_Y], STICK_SMOOTHING) # Applica smoothing stick sinistro.
        set_servo_smoothed(CH_RS_Y, target[CH_RS_Y], STICK_SMOOTHING) # Applica smoothing stick destro.

        # ---- Stampo la telemetria ----
        if now - t_prev_print >= PRINT_EVERY_S:
            print(
                f"LY={ly_val:+.2f}  RY5={ry_val:+.2f}  DPAD_Y={dpad_y:+d} | "
                f"CH{CH_DPAD}={current[CH_DPAD]:6.1f}  "
                f"CH{CH_LS_Y}={current[CH_LS_Y]:6.1f}  "
                f"CH{CH_RS_Y}={current[CH_RS_Y]:6.1f}"
            )
            t_prev_print = now

        # ---- Regolo il ciclo ----
        elapsed = time.time() - t0                     # Tempo impiegato nel ciclo.
        to_sleep = period - elapsed                    # Quanto resta per rispettare LOOP_HZ.
        if to_sleep > 0:
            time.sleep(to_sleep)                       # Dormi se c’è margine; altrimenti loop immediato.

except KeyboardInterrupt:
    print("\nInterrupted by user.")                   # Uscita pulita con Ctrl+C.
finally:
    try:
        dev.ungrab(); dev.close()                      # Rilascia il device input.
    except Exception:
        pass
    for ch in (CH_DPAD, CH_LS_Y, CH_RS_Y):
        try:
            kit.servo[ch].angle = MID_ANGLE           # Parcheggia i servi in posizione centrale.
        except Exception:
            pass
    print("Servos parked. Bye!")                      # Messaggio finale.
