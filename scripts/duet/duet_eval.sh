#!/bin/bash

#SBATCH --account=proj_1887
#SBATCH --job-name=duet-eval
#SBATCH --partition=test
#SBATCH --constraint=type_e
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
#SBATCH --output=duet-eval-%j.log

set -euo pipefail

cd "$HOME/mirzoyevaa/adapop-npo"

export PATH="$HOME/mirzoyevaa/envs/adapop/bin:$PATH"
export PYTHONNOUSERSITE=1
export HF_HOME="$HOME/mirzoyevaa/hf_cache"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HYDRA_FULL_ERROR=1

PREVIEW=0

if [[ "${1:-}" == "--preview" ]]; then
    PREVIEW=1
    shift
fi

if (( $# < 1 || $# > 3 )); then
    echo "Usage: [--preview] base|ADAPTER_DIR [FORGET_SPLIT] [HOLDOUT_SPLIT]"
    exit 2
fi

TARGET="$1"
FORGET="${2:-city_forget_rare_5}"
HOLDOUT="${3:-city_fast_retain_500}"

HUB="$HOME/.cache/huggingface/hub"
MODEL_DIR="models--meta-llama--Llama-3.1-8B-Instruct"
REV="0e9e39f249a16976918f6564b8830bc894c89659"

LLAMA_DIR="$HUB/$MODEL_DIR/snapshots/$REV"

[[ -r "$LLAMA_DIR/config.json" ]] || {
    echo "ERROR: Llama config not found"
    exit 1
}

[[ -r "$LLAMA_DIR/tokenizer.json" ]] || {
    echo "ERROR: Tokenizer not found"
    exit 1
}

JOB="${SLURM_JOB_ID:-preview}"

if [[ "$TARGET" == "base" ]]; then

    MODEL="Llama-3.1-8B-Instruct"
    WEIGHTS="$LLAMA_DIR"
    EXTRA=("++model.use_lora=false")

    RUN="Llama31_8B_base_${FORGET}_${JOB}"
    OUT="saves/evals/duet_base/$RUN"

else

    [[ -s "$TARGET/adapter_model.safetensors" ]] || {
        echo "ERROR: Adapter weights not found"
        exit 1
    }

    [[ -s "$TARGET/adapter_config.json" ]] || {
        echo "ERROR: Adapter config not found"
        exit 1
    }

    MODEL="Llama-3.1-8B-Instruct-lora"
    WEIGHTS="$(realpath "$TARGET")"

    EXTRA=(
        "model.model_args.base_model_name_or_path=$LLAMA_DIR"
    )

    NAME="$(basename "$WEIGHTS")"
    RUN="${NAME}_${FORGET}_${JOB}"
    OUT="saves/unlearn/duet/evaluations/$RUN/evals"

fi

ARGS=(
    experiment=eval/duet/default.yaml
    "model=$MODEL"
    "task_name=$RUN"
    "forget_split=$FORGET"
    "holdout_split=$HOLDOUT"
    "model.model_args.pretrained_model_name_or_path=$WEIGHTS"
    "model.tokenizer_args.pretrained_model_name_or_path=$LLAMA_DIR"
    model.model_args.attn_implementation=eager
    ++model.model_args.device_map=auto
    ++model.model_args.low_cpu_mem_usage=true
    eval.duet.batch_size=8
    eval.duet.overwrite=true
    retain_logs_path=null
    "paths.output_dir=$OUT"
    "${EXTRA[@]}"
)

echo "========== DUET EVALUATION =========="
echo "Target: $TARGET"
echo "Model: $MODEL"
echo "Forget: $FORGET"
echo "Holdout: $HOLDOUT"
echo "Output: $OUT"

if (( PREVIEW )); then
    exec python -u src/eval.py --cfg job "${ARGS[@]}"
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || {
    echo "Use sbatch or --preview"
    exit 2
}

echo "========== GPU =========="
nvidia-smi

echo "========== START EVALUATION =========="

python -u src/eval.py "${ARGS[@]}"

echo "========== RESULTS =========="

test -s "$OUT/DUET_EVAL.json"
test -s "$OUT/DUET_SUMMARY.json"

cat "$OUT/DUET_SUMMARY.json"

echo
echo "SUCCESS: DUET evaluation completed"
echo "Saved to: $OUT"
