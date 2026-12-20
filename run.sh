#!/usr/bin/env bash
# Start GuidelineCopilot.
#
#   ./run.sh            local: venv + dependencies, Ollama bge-m3, then the API on :8000
#   ./run.sh docker     docker compose (or podman compose), Ollama included
#
# PORT=9000 ./run.sh, HOST=0.0.0.0 ./run.sh to change where it listens.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

die() { echo "✗ $*" >&2; exit 1; }
say() { echo "• $*"; }

# A setting from the environment, else from .env (non-secret settings only).
setting() {
  local v="${!1:-}"
  if [ -z "$v" ] && [ -f .env ]; then
    v="$(grep -E "^$1=" .env | tail -1 | cut -d= -f2- || true)"
  fi
  echo "${v:-$2}"
}

# .env: needed in both modes.
if [ ! -f .env ]; then
  cp .env.example .env
  die "Created .env from .env.example. Set your chat provider key in it (e.g. OPENCODE_API_KEY), then run again."
fi
PROVIDER="$(setting MODEL_PROVIDER opencode)"
case "$PROVIDER" in
  ollama|local) KEY= ;;                       # self-hosted: no key
  opencode|openrouter|gemini) KEY="$(echo "$PROVIDER" | tr a-z A-Z)_API_KEY" ;;
  *) die "Unknown MODEL_PROVIDER '$PROVIDER' in .env (opencode, openrouter, gemini, local or ollama)" ;;
esac
# Checked without ever printing the key.
if [ -n "$KEY" ] && [ -z "${!KEY:-}" ] && ! grep -qE "^$KEY=.+" .env; then
  die "MODEL_PROVIDER=$PROVIDER needs $KEY in .env"
fi

if [ "${1:-}" = docker ]; then
  if command -v docker >/dev/null && docker compose version >/dev/null 2>&1; then
    exec docker compose up --build
  elif command -v podman >/dev/null && podman compose version >/dev/null 2>&1; then
    exec podman compose up --build
  fi
  die "Needs docker compose or podman compose"
fi
[ -z "${1:-}" ] || die "Usage: ./run.sh [docker]"

# Python environment.
if [ ! -x .venv/bin/python ]; then
  PY="$(command -v python3.12 || command -v python3.11 || command -v python3 || true)"
  [ -n "$PY" ] || die "Needs Python 3.11+"
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "Needs Python 3.11+ ($PY is older)"
  say "Creating .venv"
  "$PY" -m venv .venv
fi
if ! .venv/bin/python -c "import fastapi, chromadb, sentence_transformers, pypdf" 2>/dev/null; then
  say "Installing dependencies (CPU-only PyTorch, a few minutes the first time)"
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q -e .
fi

# Embeddings: the shipped index needs Ollama with bge-m3.
if [ "$(setting EMBED_PROVIDER ollama)" = ollama ] || [ "$PROVIDER" = ollama ]; then
  OLLAMA="$(setting OLLAMA_BASE_URL http://localhost:11434/v1)"
  OLLAMA="${OLLAMA%/}"; OLLAMA="${OLLAMA%/v1}"
  MODEL="$(setting OLLAMA_EMBED_MODEL bge-m3)"
  curl -sf "$OLLAMA/api/tags" >/dev/null \
    || die "Ollama is not answering at $OLLAMA: start it (ollama serve) or use ./run.sh docker"
  if ! curl -sf "$OLLAMA/api/tags" | grep -q "\"$MODEL"; then
    say "Pulling $MODEL (~1.2 GB, once)"
    curl -sf "$OLLAMA/api/pull" -d "{\"model\": \"$MODEL\"}" >/dev/null \
      || die "Could not pull $MODEL: run ollama pull $MODEL"
  fi
fi

say "GuidelineCopilot on http://$HOST:$PORT (Ctrl+C to stop)"
exec .venv/bin/uvicorn apps.api.main:app --host "$HOST" --port "$PORT"
