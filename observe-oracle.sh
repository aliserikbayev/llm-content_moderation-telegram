#!/usr/bin/env bash
# Start the existing Qwen weights on the A1 through a loopback-only SSH tunnel.
set -eu
if [[ $# -lt 1 || $# -gt 2 || $1 == -* ]]; then
    echo "Usage: $0 ubuntu@host [private-key-file]" >&2
    exit 2
fi
host=$1
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
opts=(-o ExitOnForwardFailure=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -o ServerAliveCountMax=3)
if [[ $# -eq 2 ]]; then opts+=(-o IdentitiesOnly=yes -i "$2"); fi
# Confirm credentials / host key interactively before putting SSH in the background.
ssh "${opts[@]}" "$host" true
remote=$(cat <<'REMOTE'
set -eu
base="$HOME/.cache/qwen-oracle-pilot"
model=Qwen3.8-27B-UD-Q4_K_M.gguf
projector=mmproj-F16.gguf
test -r "$base/$model" && test -r "$base/$projector" || { echo "Model files missing: $base" >&2; exit 1; }
need=$(( $(stat -c %s "$base/$model") + $(stat -c %s "$base/$projector") + 2147483648 ))
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if [ "$(( available * 1024 ))" -lt "$need" ]; then
    echo "Insufficient available memory for model, projector and working buffers." >&2
    exit 1
fi
cid=$(sudo -n docker create --network host --pull=never --memory 21g     -v "$base/$model:/models/$model:ro" -v "$base/$projector:/models/$projector:ro"     ghcr.io/ggml-org/llama.cpp:server -m "/models/$model" --mmproj "/models/$projector"     --alias qwen3.8-27b --host 127.0.0.1 --port 18274 -c 4096 -np 1 -t 4 -tb 4     -b 512 -ub 128 -ngl 0 --no-warmup)
cleanup() { sudo -n docker rm -f "$cid" >/dev/null; }
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
sudo -n docker start "$cid" >/dev/null
while [ "$(sudo -n docker inspect -f '{{.State.Running}}' "$cid")" = true ]; do sleep 2; done
sudo -n docker logs --tail 8 "$cid"
exit 1
REMOTE
)
remote_bash="bash -c $(printf '%q' "$remote")"
ssh -tt -n "${opts[@]}" -L 127.0.0.1:18274:127.0.0.1:18274 "$host" "$remote_bash" &
tunnel=$!
cleanup() { kill "$tunnel" 2>/dev/null || true; wait "$tunnel" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
ready=false
for ((i=0; i<240; i++)); do
    kill -0 "$tunnel" 2>/dev/null || { wait "$tunnel" || true; exit 1; }
    if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:18274/v1/models 2>/dev/null |        python3 -c 'import json,sys; sys.exit(not any(m["id"]=="qwen3.8-27b" for m in json.load(sys.stdin)["data"]))' 2>/dev/null; then
        ready=true
        break
    fi
    sleep 2
done
if [[ $ready != true ]]; then echo 'Qwen did not become ready' >&2; exit 1; fi
export QWEN_OBSERVE_URL=http://127.0.0.1:18274/v1 QWEN_OBSERVE_MODEL=qwen3.8-27b
cd -- "$script_dir"
case "${QWEN_OBSERVE_COMMAND:-observe}" in
  observe|observe-drain) python3 main.py "${QWEN_OBSERVE_COMMAND:-observe}" ;;
  replay)
    umask 077
    directory=${QWEN_REPLAY_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/telegram-moderation/replay}
    mkdir -p -- "$directory"
    exec 9>"$directory/.lock"
    flock -n 9 || { echo 'Replay already running' >&2; exit 1; }
    dataset=datasets/moderation_review_2026-12-03
    python3 replay.py "$directory/jobs-$$.json" --export "$dataset"
    mv -- "$directory/jobs-$$.json" "$directory/jobs.json"
    python3 replay.py "$directory/jobs.json" --out "$directory/results"
    python3 compare_replay.py "$dataset/baseline_27b.csv" --out "$directory/results"
    ;;
  *) echo "Expected observe, observe-drain or replay" >&2; exit 2 ;;
esac
