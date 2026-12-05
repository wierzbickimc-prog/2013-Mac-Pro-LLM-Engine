#!/usr/bin/env bash
# Qwen4 context-size test for Paul AI: FA off 16K/32K vs FA on 64K, desktop bank profile, desktop mode.
# Stops mfg-local-model for the duration and always restarts it.
set -uo pipefail
cd "$HOME/2013-Mac-Pro-LLM-Engine"
series="results/$(date +%Y%m%d_%H%M%S)-q4-ctx-test"
private="data/private/ctx-test/$(basename "$series")"
mkdir -p "$series" "$private"
{ echo "llm mode: $(systemctl is-active llm-mode-console.service)"; uptime; } > "$series/conditions.txt"

systemctl --user stop mfg-local-model.service
trap 'pkill -f "llama-server.*--port 8019" 2>/dev/null; sleep 3; systemctl --user start mfg-local-model.service; echo "production model: $(systemctl --user is-active mfg-local-model.service)"' EXIT

export GGML_VK_VISIBLE_DEVICES=1,0 GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=600
export LD_LIBRARY_PATH="$HOME/.local/opt/llama-qwen4-prod/bin"
bin="$HOME/.local/opt/llama-qwen4-prod/bin/llama-server"
banks='2|5|7|10|12|14|16|18|22|27|34'

python3 - "$private" <<'EOF'
import json, sqlite3, sys, os
out = sys.argv[1]
db = sqlite3.connect(os.path.expanduser("~/LeanSixSigmaAI/data/paul_ai.db"))
rows = [r[0] for r in db.execute("SELECT content FROM knowledge_chunks ORDER BY rowid")]
def build(chars):
    parts, n = [], 0
    for i, r in enumerate(rows):
        parts.append(f"[{i}] {r}")
        n += len(r)
        if n >= chars:
            break
    return "\n\n".join(parts)
q = "Using only the evidence above, list the three most frequent equipment or process problems and cite the evidence numbers."
synth = "\n".join(f"Ticket LPD-{i}: concatemer yield drop on run {i}, RCA pending, buffer lot {i % 7}, temp {20 + i % 5} C." for i in range(150))
prompts = {
    "short": synth + "\n\nSummarize the pattern in three bullets.",
    "12k": build(44000) + "\n\n" + q,
    "30k": build(110000) + "\n\n" + q,
}
for name, text in prompts.items():
    with open(f"{out}/{name}.json", "w") as f:
        json.dump(text, f)
EOF

sample_gpu() {  # every 0.5 s: VRAM and GTT used per card (card1 = 02:00.0, card2 = 06:00.0 display)
  while true; do
    echo "$(date +%s.%N) $(cat /sys/class/drm/card1/device/mem_info_vram_used) $(cat /sys/class/drm/card2/device/mem_info_vram_used) $(cat /sys/class/drm/card1/device/mem_info_gtt_used) $(cat /sys/class/drm/card2/device/mem_info_gtt_used)"
    sleep 0.5
  done
}

ask() {  # arm prompt
  python3 - "$private/$2.json" <<'EOF'
import json, sys, time, urllib.request
text = json.load(open(sys.argv[1]))
body = {"model": "x", "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": text}]}
req = urllib.request.Request("http://127.0.0.1:8019/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t0 = time.time()
try:
    t = json.load(urllib.request.urlopen(req, timeout=1500))["timings"]
    print(json.dumps({"prompt_n": t["prompt_n"], "prefill_tps": round(t["prompt_per_second"], 1),
                      "decode_n": t["predicted_n"], "decode_tps": round(t["predicted_per_second"], 2),
                      "wall_s": round(time.time() - t0, 1)}))
except Exception as e:
    print(json.dumps({"error": str(e)[:200], "wall_s": round(time.time() - t0, 1)}))
EOF
}

run_arm() {  # name ctx fa ubatch prompts...
  local name=$1 ctx=$2 fa=$3 ub=$4; shift 4
  echo "== $name (ctx $ctx, FA $fa, ub $ub) $(date +%H:%M:%S)"
  "$bin" -m models/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf --alias x --host 127.0.0.1 --port 8019 \
    --parallel 1 --ctx-size "$ctx" --no-webui --jinja --fit off --threads 8 --threads-batch 8 \
    --cpu-mask 0x5555 --cpu-strict 1 --flash-attn "$fa" --load-mode none --lazy-mode off --cache-ram 0 \
    --ctx-checkpoints 0 --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 \
    --override-tensor "blk\.(?!($banks)\.)[0-9]+\.ffn_(gate|up|gate_up|down)_exps=CPU" \
    --batch-size "$ub" --ubatch-size "$ub" --spec-type none > "$series/$name.log" 2>&1 &
  local srv=$!
  for _ in $(seq 1 200); do curl -sf -m2 http://127.0.0.1:8019/health >/dev/null && break; kill -0 $srv 2>/dev/null || break; sleep 3; done
  if ! curl -sf -m2 http://127.0.0.1:8019/health >/dev/null; then
    echo "   failed to start"; tail -5 "$series/$name.log"; kill $srv 2>/dev/null; wait $srv 2>/dev/null; return
  fi
  echo "   loaded: $(cat /sys/class/drm/card1/device/mem_info_vram_used | awk '{printf "%d", $1/1048576}') / $(cat /sys/class/drm/card2/device/mem_info_vram_used | awk '{printf "%d", $1/1048576}') MiB VRAM (02 / 06-display)"
  for p in "$@"; do
    sample_gpu > "$series/$name-$p.gpu" &
    local s=$!
    local r; r=$(ask "$name" "$p")
    kill $s
    local peaks; peaks=$(awk '{for(i=2;i<=5;i++) if($i>m[i]) m[i]=$i} NR==1{for(i=4;i<=5;i++) g[i]=$i} END{printf "VRAM peak %d/%d MiB, GTT growth %+d/%+d MiB", m[2]/1048576, m[3]/1048576, (m[4]-g[4])/1048576, (m[5]-g[5])/1048576}' "$series/$name-$p.gpu")
    echo "   $p: $r | $peaks"
    echo "{\"arm\": \"$name\", \"prompt\": \"$p\", \"result\": $r, \"gpu\": \"$peaks\"}" >> "$series/results.jsonl"
  done
  kill $srv; wait $srv 2>/dev/null; sleep 5
}

run_arm fa-off-16k  16384 off 1024 short 12k
run_arm fa-off-32k  32768 off 512  short 12k 30k
run_arm fa-on-64k   65536 on  1024 short 12k 30k
echo "$series"
