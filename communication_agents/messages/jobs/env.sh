# Sourced by every job script. Run the jobs from communication_agents/messages (or set COMM_MSG_HOME).
COMM_MSG_HOME=${COMM_MSG_HOME:-$(pwd)}
SRC=$COMM_MSG_HOME/code
OUTD=${COMM_MSG_DATA:-$COMM_MSG_HOME/workdir}          # intermediate and shipped data
PYQ=${PYQ:-python}   # environment with vLLM 0.17 + transformers 4.57 (Qwen3-32B labeller/planter, ModernBERT)
PYG=${PYG:-python}   # environment with vLLM 0.17 + transformers >= 5.1 (Gemma 4 second labeller)
export COMM_MSG_DATA=$OUTD
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL=WARNING
echo "host=$(hostname) job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
