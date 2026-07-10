#!/usr/bin/env bash
#
# Simulate mesh-llm load balancing/failover on one machine.
#
# Spins up:
#   - Node A: seed/host candidate
#   - Node B: worker candidate (small fake VRAM)
#   - Node C: worker candidate (bigger fake VRAM)
#   - Node D: client traffic generator entrypoint
#
# All nodes run with CPU device + ephemeral keys, so no extra GPUs are needed.
#
# Usage:
#   scripts/simulate-load-balancing.sh <mesh-llm-bin> <bin-dir> <model-path> [requests] [concurrency]
#
# Example:
#   scripts/simulate-load-balancing.sh ./mesh-llm/build/bin/mesh-llm ./mesh-llm/build/bin ~/models/Qwen2.5-3B.gguf 80 12
#
set -euo pipefail

MESH_LLM="${1:-}"
BIN_DIR="${2:-}"
MODEL="${3:-}"
TOTAL_REQUESTS="${4:-60}"
CONCURRENCY="${5:-10}"

if [ -z "$MESH_LLM" ] || [ -z "$BIN_DIR" ] || [ -z "$MODEL" ]; then
  echo "Usage: $0 <mesh-llm-bin> <bin-dir> <model-path> [requests] [concurrency]"
  exit 1
fi

if [ ! -f "$MESH_LLM" ]; then
  echo "❌ mesh-llm binary not found: $MESH_LLM"
  exit 1
fi

if [ ! -d "$BIN_DIR" ]; then
  echo "❌ bin-dir not found: $BIN_DIR"
  exit 1
fi

if [ ! -f "$MODEL" ]; then
  echo "❌ model file not found: $MODEL"
  exit 1
fi

for dep in curl python3; do
  if ! command -v "$dep" >/dev/null 2>&1; then
    echo "❌ required tool not found: $dep"
    echo "   In Docker, install first: apt-get update && apt-get install -y curl python3"
    exit 1
  fi
done

# Local GGUF paths must use --gguf, not --model (catalog name).
MODEL_ARGS=(--gguf "$MODEL")

# Ports
A_API=9367; A_CONSOLE=3161
B_API=9368; B_CONSOLE=3162
C_API=9369; C_CONSOLE=3163
D_API=9370; D_CONSOLE=3164

# Logs
LOG_A=/tmp/mesh-sim-a.log
LOG_B=/tmp/mesh-sim-b.log
LOG_C=/tmp/mesh-sim-c.log
LOG_D=/tmp/mesh-sim-d.log
LOAD_LOG=/tmp/mesh-sim-load.log

rm -f "$LOG_A" "$LOG_B" "$LOG_C" "$LOG_D" "$LOAD_LOG"

A_PID=""
B_PID=""
C_PID=""
D_PID=""
HOST_CONSOLE=""
HOST_API=""

cleanup() {
  echo ""
  echo "Cleaning up simulation processes..."
  for pid in "$D_PID" "$C_PID" "$B_PID" "$A_PID"; do
    [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
    [ -n "$pid" ] && pkill -P "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "$D_PID" "$C_PID" "$B_PID" "$A_PID"; do
    [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
  done
  pkill -9 -f "rpc-server" 2>/dev/null || true
  pkill -9 -f "llama-server" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT

start_node() {
  local name="$1"
  local api_port="$2"
  local console_port="$3"
  local vram="$4"
  local join_token="$5"
  local log_file="$6"

  local join_args=()
  if [ -n "$join_token" ]; then
    join_args=(--join "$join_token")
  fi

  MESH_LLM_EPHEMERAL_KEY=1 "$MESH_LLM" \
    serve \
    "${MODEL_ARGS[@]}" \
    --split \
    --no-draft \
    --device CPU \
    --max-vram "$vram" \
    --bin-dir "$BIN_DIR" \
    --port "$api_port" \
    --console "$console_port" \
    "${join_args[@]}" \
    >"$log_file" 2>&1 &

  local pid=$!
  echo "Started node ${name} (pid=${pid}, api=:${api_port}, console=:${console_port}, fake_vram=${vram}GB)" >&2
  echo "$pid"
}

wait_for_token() {
  local console_port="$1"
  local pid="$2"
  local log_file="$3"
  local max_wait="${4:-180}"
  for i in $(seq 1 "$max_wait"); do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "❌ node process exited before console became ready (pid=${pid})" >&2
      if [ -f "$log_file" ]; then
        echo "--- last 40 lines of ${log_file} ---" >&2
        tail -40 "$log_file" >&2 || true
      fi
      return 1
    fi
    local token
    token="$(curl -sf "http://localhost:${console_port}/api/status" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('token',''))" 2>/dev/null || true)"
    if [ -n "$token" ]; then
      echo "$token"
      return 0
    fi
    if [ $((i % 15)) -eq 0 ]; then
      echo "  still waiting for invite token on :${console_port} (${i}s)..." >&2
    fi
    sleep 1
  done
  if [ -f "$log_file" ]; then
    echo "--- last 40 lines of ${log_file} ---" >&2
    tail -40 "$log_file" >&2 || true
  fi
  return 1
}

wait_for_split_host() {
  local max_wait="${1:-180}"
  for i in $(seq 1 "$max_wait"); do
    for cport in "$A_CONSOLE" "$B_CONSOLE" "$C_CONSOLE"; do
      local status
      status="$(curl -sf "http://localhost:${cport}/api/status" 2>/dev/null || true)"
      [ -z "$status" ] && continue
      local ready peers is_host api
      ready="$(printf "%s" "$status" | python3 -c "import sys,json; print(json.load(sys.stdin).get('llama_ready',False))" 2>/dev/null || echo "False")"
      peers="$(printf "%s" "$status" | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('peers',[])))" 2>/dev/null || echo "0")"
      is_host="$(printf "%s" "$status" | python3 -c "import sys,json; print(json.load(sys.stdin).get('is_host',False))" 2>/dev/null || echo "False")"
      api="$(printf "%s" "$status" | python3 -c "import sys,json; print(json.load(sys.stdin).get('api_port',0))" 2>/dev/null || echo "0")"
      if [ "$ready" = "True" ] && [ "$is_host" = "True" ] && [ "$peers" -ge 1 ] && [ "$api" != "0" ]; then
        HOST_CONSOLE="$cport"
        HOST_API="$api"
        echo "Split host elected on console :${HOST_CONSOLE}, api :${HOST_API} (${i}s)"
        return 0
      fi
    done
    sleep 1
  done
  return 1
}

wait_for_client_mesh_visibility() {
  local max_wait="${1:-120}"
  for i in $(seq 1 "$max_wait"); do
    local peer_count
    peer_count="$(curl -sf "http://localhost:${D_CONSOLE}/api/status" 2>/dev/null | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('peers',[])))" 2>/dev/null || echo "0")"
    if [ "$peer_count" -ge 3 ]; then
      echo "Client sees $peer_count peers (${i}s)"
      return 0
    fi
    sleep 1
  done
  return 1
}

direct_host_probe() {
  local model_name="$1"
  local max_wait="${2:-90}"
  for i in $(seq 1 "$max_wait"); do
    local response code body content
    response="$(curl -s --max-time 20 -w "\n%{http_code}" "http://localhost:${HOST_API}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"${model_name}\",\"messages\":[{\"role\":\"user\",\"content\":\"health ping\"}],\"max_tokens\":12,\"temperature\":0}" 2>&1 || true)"
    code="$(printf "%s" "$response" | awk 'END{print}')"
    body="$(printf "%s" "$response" | awk 'NR>1{print prev} {prev=$0}' | awk 'NF || NR==1')"
    if [ "$code" = "200" ]; then
      content="$(printf "%s" "$body" | python3 -c "import sys,json; print((json.load(sys.stdin).get('choices',[{}])[0].get('message',{}).get('content','')).strip())" 2>/dev/null || true)"
      if [ -n "$content" ]; then
        echo "Host direct inference is ready (${i}s)"
        return 0
      fi
    fi
    sleep 1
  done
  return 1
}

run_load() {
  local model_name="$1"
  local total="$2"
  local conc="$3"
  local started_at
  started_at="$(date +%s)"
  : >"$LOAD_LOG"

  seq 1 "$total" | xargs -P "$conc" -I{} bash -c '
    i="$1"; model="$2"; api="$3"; logfile="$4"
    payload=$(cat <<EOF
{"model":"'"${model_name}"'","messages":[{"role":"user","content":"request #$i: explain load balancing in one sentence"}],"max_tokens":48,"temperature":0}
EOF
)
    out="$(curl -s --max-time 45 -w "\n%{http_code}" "http://localhost:${api}/v1/chat/completions" -H "Content-Type: application/json" -d "$payload" 2>&1 || true)"
    code="$(printf "%s" "$out" | awk "END{print}")"
    echo "$code" >> "$logfile"
  ' _ {} "$model_name" "$D_API" "$LOAD_LOG"

  local ended_at elapsed
  ended_at="$(date +%s)"
  elapsed=$((ended_at - started_at))
  echo "Load run finished in ${elapsed}s"
}

summarize_results() {
  local model_name="$1"
  local host_log=""
  case "$HOST_CONSOLE" in
    "$A_CONSOLE") host_log="$LOG_A" ;;
    "$B_CONSOLE") host_log="$LOG_B" ;;
    "$C_CONSOLE") host_log="$LOG_C" ;;
  esac

  local ok fail t429 t503
  ok="$(grep -c '^200$' "$LOAD_LOG" 2>/dev/null || echo 0)"
  fail="$(grep -vc '^200$' "$LOAD_LOG" 2>/dev/null || echo 0)"
  t429="$(grep -c '^429$' "$LOAD_LOG" 2>/dev/null || echo 0)"
  t503="$(grep -c '^503$' "$LOAD_LOG" 2>/dev/null || echo 0)"

  echo ""
  echo "=== Simulation Summary ==="
  echo "Model:            $model_name"
  echo "Total requests:   $TOTAL_REQUESTS"
  echo "Concurrency:      $CONCURRENCY"
  echo "HTTP 200:         $ok"
  echo "HTTP non-200:     $fail"
  echo "HTTP 429:         $t429"
  echo "HTTP 503:         $t503"

  if [ -n "$host_log" ] && [ -f "$host_log" ]; then
    local delivered retry_to retry_unavail retry_ctx
    delivered="$(grep -c 'openai route_model_request delivered' "$host_log" 2>/dev/null || echo 0)"
    retry_to="$(grep -Ec 'RetryableTimeout|timed out, trying next' "$host_log" 2>/dev/null || echo 0)"
    retry_unavail="$(grep -Ec 'RetryableUnavailable|unavailable, trying next' "$host_log" 2>/dev/null || echo 0)"
    retry_ctx="$(grep -Ec 'RetryableContextOverflow|context overflow-style' "$host_log" 2>/dev/null || echo 0)"

    echo ""
    echo "Host routing signals (from $host_log):"
    echo "Delivered routes: $delivered"
    echo "Timeout retries:  $retry_to"
    echo "Unavailable retr: $retry_unavail"
    echo "Context retries:  $retry_ctx"
  fi

  echo ""
  echo "Logs:"
  echo "  $LOG_A"
  echo "  $LOG_B"
  echo "  $LOG_C"
  echo "  $LOG_D"
  echo "  $LOAD_LOG"
}

MODEL_NAME="$(basename "$MODEL" .gguf)"

echo "=== mesh-llm Load-Balancing Simulation ==="
echo "mesh-llm:     $MESH_LLM"
echo "bin-dir:      $BIN_DIR"
echo "model path:   $MODEL"
echo "model name:   $MODEL_NAME"
echo "requests:     $TOTAL_REQUESTS"
echo "concurrency:  $CONCURRENCY"
echo ""

A_PID="$(start_node A "$A_API" "$A_CONSOLE" "8" "" "$LOG_A")"
TOKEN="$(wait_for_token "$A_CONSOLE" "$A_PID" "$LOG_A" 180 || true)"
if [ -z "$TOKEN" ]; then
  echo "❌ Failed to read invite token from node A"
  echo "   Check: curl -s http://localhost:${A_CONSOLE}/api/status"
  echo "   Log:   ${LOG_A}"
  exit 1
fi
echo "Got invite token from node A"

B_PID="$(start_node B "$B_API" "$B_CONSOLE" "2" "$TOKEN" "$LOG_B")"
C_PID="$(start_node C "$C_API" "$C_CONSOLE" "14" "$TOKEN" "$LOG_C")"

if ! wait_for_split_host 220; then
  echo "❌ Split host election did not stabilize"
  exit 1
fi

MESH_LLM_EPHEMERAL_KEY=1 "$MESH_LLM" \
  client \
  --bin-dir "$BIN_DIR" \
  --port "$D_API" \
  --console "$D_CONSOLE" \
  --join "$TOKEN" \
  >"$LOG_D" 2>&1 &
D_PID=$!
echo "Started client node D (pid=${D_PID}, api=:${D_API}, console=:${D_CONSOLE})"

if ! wait_for_client_mesh_visibility 120; then
  echo "❌ Client node did not observe the mesh"
  exit 1
fi

if ! direct_host_probe "$MODEL_NAME" 120; then
  echo "❌ Host did not become directly inferable in time"
  exit 1
fi

echo ""
echo "Starting load against client API (:${D_API})..."
run_load "$MODEL_NAME" "$TOTAL_REQUESTS" "$CONCURRENCY"

if [ -n "$B_PID" ] && kill -0 "$B_PID" 2>/dev/null; then
  echo ""
  echo "Injecting failure: killing node B (pid=${B_PID})"
  kill -9 "$B_PID" 2>/dev/null || true
  sleep 4
  echo "Running post-failure load burst..."
  run_load "$MODEL_NAME" "$((TOTAL_REQUESTS / 2))" "$CONCURRENCY"
fi

summarize_results "$MODEL_NAME"
echo ""
echo "✅ Simulation complete"
