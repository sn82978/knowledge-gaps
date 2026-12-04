#!/bin/bash
# Usage:  ./run_ciphers.sh pilot     (20 plaintexts per group: build + decode + score, no analysis)
#         ./run_ciphers.sh full      (everything; resumes decode; analyses every condition)
#
# Conditions (thinking on / off) are decoded one after the other, each into its own file
# work/decode_think_<x>.jsonl and scored into work/results_think_<x>/.
#   CONDITIONS="default off"   thinking as the model defaults to, and thinking switched off
#
# Run in the background so it survives logout:
#   nohup ./run_ciphers.sh pilot > ciphers.out 2>&1 &
#   tail -f ciphers.out
#
# Demo test:  INPUT=$BASE/plaintexts_demo.xlsx REF_GROUP=reference_quotes ./run_ciphers.sh pilot
# If you change the spreadsheet after a run, move work/decode_*.jsonl away first (cipher ids change).

MODE=${1:-pilot}
BASE=/shareddata/shreya/ciphers
WORK=$BASE/work
INPUT=${INPUT:-$BASE/plaintexts.xlsx}
REF_GROUP=${REF_GROUP:-codebusters}
N_KEYS=3
CONDITIONS=${CONDITIONS:-"default off"}
WORKERS=${WORKERS:-1}                 # parallel requests; keep equal to OLLAMA_NUM_PARALLEL

export HF_HOME=/shareddata/shreya/hf_cache
export TOKENIZERS_PARALLELISM=false
export OLLAMA_MODELS=/shareddata/shreya/ollama_models
export PATH=/shareddata/shreya/ollama/bin:$PATH
export OLLAMA_VULKAN=0                # Vulkan crashed with ErrorDeviceLost on the L4s
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_NUM_PARALLEL=$WORKERS
MODEL=gemma4:31b

source /shareddata/shreya/embeddings/venv/bin/activate
mkdir -p $WORK
cd $BASE

echo "=== build ciphers"
python build_ciphers.py --input $INPUT --work $WORK --n-keys $N_KEYS --ref-group $REF_GROUP || exit 1

echo "=== start Ollama"
export CUDA_VISIBLE_DEVICES=0,1,2,3
ollama serve > $WORK/ollama_server.log 2>&1 &
OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null" EXIT
for i in $(seq 1 60); do
  curl -s http://$OLLAMA_HOST/api/tags > /dev/null && break
  sleep 2
done
nvidia-smi || echo "No GPU visible"

LIMIT=""
[ "$MODE" = "pilot" ] && LIMIT="--per-group-limit 20"

for t in $CONDITIONS; do
  echo "=== decode: thinking=$t ($MODE)"
  if [ "$t" = "off" ]; then
    BUDGET="--num-predict 1024 --num-ctx 4096"      # no reasoning: answers are short
  else
    BUDGET="--num-predict 8192 --num-ctx 16384"     # reasoning needs room (same as your earlier runs)
  fi
  python decode.py --work $WORK --model $MODEL --host http://$OLLAMA_HOST --workers $WORKERS \
      --think $t --condition think_$t $BUDGET $LIMIT
done

echo "=== stop Ollama (free the GPUs)"
kill $OLLAMA_PID
wait $OLLAMA_PID 2>/dev/null
sleep 10

echo "=== score"
python score.py --work $WORK

if [ "$MODE" = "full" ]; then
  # The server is shared: use the GPU with the most free memory
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  export CUDA_VISIBLE_DEVICES=$GPU
  for t in $CONDITIONS; do
    echo "=== analyze: think_$t on GPU $GPU"
    python analyze.py --work $WORK/results_think_$t --ref-group $REF_GROUP
  done
  echo "All done. Results in $WORK/results_think_*/ (side-by-side table: $WORK/compare_conditions.csv)"
else
  echo "Pilot done. Check $WORK/compare_conditions.csv and the raw outputs, then run './run_ciphers.sh full'"
fi