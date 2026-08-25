#!/bin/bash
# File: unificatore.sh

set -u  # segna come errore l'uso di variabili non inizializzate (non usiamo -e qui)

# =========================
# Funzioni di supporto
# =========================

clear_cache() {
  # stampa azione
  echo "Clearing CUDA cache..."
  # rimuove la cache CUDA dell'utente se esiste
  rm -rf ~/.nv/ComputeCache 2>/dev/null || true
  # forza il flush su disco
  sync
  # conferma
  echo "CUDA cache cleared."
}

kill_running() {
  # avvisa che fermerà eventuali istanze attive
  echo "Stopping previous instances..."
  # chiude l'assistente (nuovo nome)
  pkill -f aiTars.py || true
  # chiude il vecchio nome per sicurezza
  pkill -f assistant.py || true
  # chiude il processo movimento
  pkill -f movimentoTars.py || true
  # chiude eventuali server llama
  pkill -f llama-server || pkill -f llama || true
  # piccola attesa
  sleep 1
}

pick_term() {
  # sceglie il terminale disponibile in ordine di preferenza
  if command -v gnome-terminal >/dev/null 2>&1; then
    echo "gnome-terminal"
  elif command -v lxterminal >/dev/null 2>&1; then
    echo "lxterminal"
  elif command -v xterm >/dev/null 2>&1; then
    echo "xterm"
  else
    echo ""
  fi
}

launch_in_term() {
  # $1 = titolo finestra, $2 = comando da eseguire
  local TITLE="$1"
  local CMD="$2"
  # usa il terminale scelto per avviare il comando in una nuova finestra
  if [ "$TERM_APP" = "gnome-terminal" ]; then
    gnome-terminal --title="$TITLE" -- bash -lc "$CMD"
  elif [ "$TERM_APP" = "lxterminal" ]; then
    lxterminal --title="$TITLE" -e bash -lc "$CMD" &
  else
    # su xterm niente -hold così si chiude quando il comando termina
    xterm -T "$TITLE" -e bash -lc "$CMD" &
  fi
}

# cleanup finale quando esci o interrompi
cleanup() {
  # riga vuota per leggibilità
  echo
  # info
  echo "Cleaning up..."
  # kill di tutti i processi avviati
  pkill -f aiTars.py || true
  pkill -f assistant.py || true
  pkill -f movimentoTars.py || true
  pkill -f llama-server || pkill -f llama || true
  # pulizia cache CUDA
  clear_cache
  # messaggio finale
  echo "TARS shutdown complete."
}
# registra cleanup su EXIT e INT (Ctrl+C)
trap cleanup EXIT INT

# =========================
# Inizio script
# =========================

# chiude eventuali processi già in esecuzione
kill_running
# pulisce la cache CUDA
clear_cache

# rileva un terminale disponibile
TERM_APP="$(pick_term)"
# se non trova nulla, esce con errore
if [ -z "$TERM_APP" ]; then
  echo "No terminal emulator (gnome-terminal/lxterminal/xterm) found."
  exit 1
fi

# abilita modalità rigorosa da qui in poi
set -euo pipefail

# =========================
# Avvio server llama
# =========================

echo "Starting LLaMA server..."

# comando da lanciare nel terminale del server LLaMA
LLAMA_CMD='
  cd ~/llama.cpp/build
  echo "Launching llama-server..."
  ./bin/llama-server -m ../models/gemma-2-2b-it-Q4_K_S.gguf \
    --port 5000 -t 6 -c 512 -ngl 12 \
    --cont-batching --batch-size 256 --ubatch-size 128 --parallel 1
'

# avvia il server in una nuova finestra
launch_in_term "TARS • LLaMA Server" "$LLAMA_CMD" &

# attende 10 secondi per inizializzazione del modello
echo "Waiting 10 seconds for LLaMA to initialize..."
sleep 10

# =========================
# Avvio AI (aiTars.py)
# =========================

echo "Starting aiTars assistant..."

# comando per lanciare l'assistente (nuovo nome file)
AITARS_CMD='
  cd ~/orin_nano_assistant
  source assistant-env/bin/activate
  echo "Launching aiTars.py..."
  python3 aiTars.py
'

# avvia aiTars in una nuova finestra
launch_in_term "TARS • Assistant (aiTars)" "$AITARS_CMD" &

# ===================================
# Avvio movimento (movimentoTars.py)
# ===================================

echo "Starting movimentoTars..."

# comando per lanciare lo script di movimento
MOVE_CMD='
  cd ~/servoKit
  # opzionale: attiva un venv se lo usi (decommenta la riga seguente)
  # source venv/bin/activate
  echo "Launching movimentoTars.py..."
  python3 movimentoTars.py
'

# avvia movimento in un nuovo terminale
launch_in_term "TARS • Movimento" "$MOVE_CMD" &

# =========================
# Loop di supervisione
# =========================

# messaggio per l'utente
echo
echo "Processes launched. Press Ctrl+C here to stop everything."

# ciclo che resta vivo finché almeno un processo è attivo
while : ; do
  # verifica presenza dei processi tramite pgrep
  LLM_UP=$(pgrep -f "llama-server" >/dev/null && echo 1 || echo 0)
  AI_UP=$(pgrep -f "aiTars.py" >/dev/null && echo 1 || echo 0)
  MOVE_UP=$(pgrep -f "movimentoTars.py" >/dev/null && echo 1 || echo 0)

  # se tutti e tre sono spenti, esce dal loop
  if [ "$LLM_UP" -eq 0 ] && [ "$AI_UP" -eq 0 ] && [ "$MOVE_UP" -eq 0 ]; then
    echo "All child processes have exited."
    break
  fi
  # piccola pausa prima del prossimo controllo
  sleep 2
done

# il trap chiamerà cleanup automaticamente
