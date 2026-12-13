# Shared helpers, sourced by the hpc/ scripts. Config values are read through the dmmod CLI, so they resolve exactly
# the way they do in Python:
#   source hpc/cfg.sh;  cfg_get configs/generation_full.yaml run.workers;  run_dir_of configs/generation_full.yaml
cfg_get() { uv run python -m dmmod --config "$1" config "$2"; }        # a model pool prints its names
run_dir_of() { uv run python -m dmmod --config "$1" run-dir; }        # absolute data/raw/<run_name>_s<seed>

# Set each named variable from the project's .env file, unless the environment already sets it (the environment always
# wins). The file is read as KEY=value lines, never executed. Run from the project root.
env_or_dotenv() {
  local name line value
  for name in "$@"; do
    if [ -n "${!name:-}" ] || [ ! -f .env ]; then continue; fi
    line=$(grep -E "^[[:space:]]*(export[[:space:]]+)?$name=" .env | tail -n 1) || continue
    value=${line#*=}
    value=$(printf '%s' "${value%$'\r'}" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')
    case $value in
      \"*\" | \'*\') value=${value:1:${#value}-2} ;;
    esac
    if [ -n "$value" ]; then printf -v "$name" '%s' "$value"; export "$name"; fi
  done
}

free_port() {
  uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}

# Start an Ollama server on a free port and set SERVER_URL once it answers. The caller provides TAG (for the log name)
# and the PIDS array (processes to kill on exit). It doesn't run in a subshell, so PIDS keeps the new server.
start_server() {  # name, parallel slots
  local name=$1 parallel=$2 port log
  port=$(free_port)
  log=hpc/logs/ollama-$TAG-$name.log
  OLLAMA_HOST=127.0.0.1:$port \
  OLLAMA_NUM_PARALLEL=$parallel \
  OLLAMA_MAX_LOADED_MODELS=1 \
  OLLAMA_KEEP_ALIVE=-1 \
  OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-4096} \
  OLLAMA_FLASH_ATTENTION=1 \
  OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE:-q8_0} \
    ollama serve > "$log" 2>&1 &
  PIDS+=($!)
  # wait until it answers before the next free_port, so two servers never race for one port
  for _ in $(seq 120); do curl -fs "http://127.0.0.1:$port/api/tags" >/dev/null && break; sleep 1; done
  curl -fs "http://127.0.0.1:$port/api/tags" >/dev/null || { echo "Ollama $name didn't start; see $log"; tail -30 "$log"; exit 1; }
  SERVER_URL=http://127.0.0.1:$port
}
