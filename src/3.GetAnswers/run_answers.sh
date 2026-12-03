#!/bin/bash
# ./run_answers.sh pilot (first 40 questions only: answers + embeddings + plots)
# ./run_answers.sh full (all questions; resumes answers from earlier runs)
#
# nohup ./run_answers.sh pilot > answers.out 2>&1 &
# tail -f answers.out

MODE=${1:-pilot}
BASE=/shareddata/shreya/embeddings
CSV=${CSV:-$BASE/questions_dataset_gemma4-31b.csv}
OUT=${OUT:-$BASE/results/gemma_answers}
LABEL_COLS=${LABEL_COLS:-broad_field,type}     # CSV columns to colour by

export HF_HOME=/shareddata/shreya/hf_cache
export TOKENIZERS_PARALLELISM=false
export OLLAMA_MODELS=/shareddata/shreya/ollama_models
export PATH=/shareddata/shreya/ollama/bin:$PATH
export OLLAMA_VULKAN=0                # Vulkan crashed with ErrorDeviceLost on the L4s
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_NUM_PARALLEL=4          # must match --workers below
export OLLAMA_MODEL=gemma4:31b

source $BASE/venv/bin/activate
mkdir -p $OUT
cd $BASE

LIMIT=""
[ "$MODE" = "pilot" ] && LIMIT="--limit 40"

echo "=== start Ollama"
export CUDA_VISIBLE_DEVICES=0,1,2,3
ollama serve > $OUT/ollama_server.log 2>&1 &
OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null" EXIT
for i in $(seq 1 60); do
  curl -s http://$OLLAMA_HOST/api/tags > /dev/null && break
  sleep 2
done
nvidia-smi || echo "No GPU visible"

echo "=== answer questions ($MODE)"
python answer_questions_ollama.py --csv $CSV --out $OUT/answers.jsonl --workers 4 $LIMIT

echo "=== stop Ollama (free the GPUs)"
kill $OLLAMA_PID
wait $OLLAMA_PID 2>/dev/null
sleep 10

# The server is shared: use the GPU with the most free memory
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
      | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$GPU
echo "=== embed + PaCMAP on GPU $GPU"
python embed_answers.py --csv $CSV --answers $OUT/answers.jsonl --out-dir $OUT \
    --label-cols $LABEL_COLS --also-questions

echo "All done. Results in $OUT/answers/ and $OUT/questions/"