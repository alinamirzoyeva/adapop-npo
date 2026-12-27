#!/bin/bash
#SBATCH --account=proj_1887
#SBATCH --job-name=duet-test
#SBATCH --partition=test
#SBATCH --constraint=type_e
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=duet-%j.log
set -euo pipefail
fail() { echo "$1" >&2; exit 2; }
PREVIEW=0
if [[ ${1:-} == --preview ]]; then PREVIEW=1; shift; fi
(( $# >= 3 )) || fail "Usage: [--preview] MODEL_DIR METHOD steps=N|epochs=N [options]"
DIR=$1
METHOD=$2
LENGTH=$3
shift 3
case "$METHOD" in
    NPO|GradAscent|GradDiff) EXP=grad_ascent_lora ;;
    AdaPop|WGA) EXP=wga_lora ;;
    *) fail "Choose NPO, AdaPop, WGA, GradAscent or GradDiff" ;;
esac
[[ $LENGTH =~ ^(steps|epochs)=([1-9][0-9]*)$ ]] || fail "Use steps=1 or epochs=2"
N=${LENGTH#*=}
LIMIT="++trainer.args.max_steps=$N"
if [[ $LENGTH == epochs=* ]]; then LIMIT="trainer.args.num_train_epochs=$N"; fi
BATCH=1
ACCUM=1
EXTRA=()
for opt in "$@"; do
    case "$opt" in
        batch=*|accum=*)
            [[ ${opt#*=} =~ ^[1-9][0-9]*$ ]] || fail "Check $opt"
            if [[ $opt == batch=* ]]; then BATCH=${opt#*=}; else ACCUM=${opt#*=}; fi ;;
        forget_split=?*|retain_split=?*) EXTRA+=("$opt") ;;
        trainer.method_args.*=?*|model.lora_config.*=?*) EXTRA+=("$opt") ;;
        trainer.args.learning_rate=?*|trainer.args.seed=?*) EXTRA+=("$opt") ;;
        *) fail "Unsupported override: $opt" ;;
    esac
done
cd "$HOME/mirzoyevaa/adapop-npo"
export PATH="$HOME/mirzoyevaa/envs/adapop/bin:$PATH"
export HF_HOME="$HOME/mirzoyevaa/hf_cache" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HYDRA_FULL_ERROR=1
[[ -r "$DIR/config.json" && -r "$DIR/tokenizer.json" ]] || fail "Check MODEL_DIR"
# Folder labels follow the DUET experiment and trainer defaults.
SPLIT=city_forget_rare_5
LR=1e-5
BETA=
case "$METHOD" in
    NPO) BETA=0.1 ;;
    WGA) BETA=1.0 ;;
esac
for opt in "$@"; do
    case "$opt" in
        forget_split=*) SPLIT=${opt#*=} ;;
        trainer.args.learning_rate=*) LR=${opt#*=} ;;
        trainer.method_args.beta=*)
            if [[ $METHOD == NPO || $METHOD == WGA ]]; then BETA=${opt#*=}; fi ;;
        trainer.method_args.beta_const=*)
            if [[ $METHOD == AdaPop ]]; then BETA=${opt#*=}; fi ;;
    esac
done
case "$SPLIT" in
    city_forget_rare_5) SPLIT=rare ;;
    city_forget_popular_5) SPLIT=popular ;;
esac
case "$LENGTH" in
    epochs=*) DURATION="${N}ep" ;;
    steps=1) DURATION=1step ;;
    steps=*) DURATION="${N}steps" ;;
esac
SUFFIX=preview
if (( ! PREVIEW )); then
    [[ -n ${SLURM_JOB_ID:-} ]] || fail "Run with sbatch or use --preview"
    SUFFIX=$SLURM_JOB_ID
fi
RUN="${METHOD}_${SPLIT}"
if [[ -n $BETA && $BETA != null ]]; then RUN+="_beta$BETA"; fi
RUN+="_lr${LR}_${DURATION}_${SUFFIX}"
RUN=${RUN//[^a-zA-Z0-9_.-]/_}
ARGS=(--config-name=unlearn.yaml "experiment=unlearn/duet/$EXP.yaml"
    "trainer=$METHOD" model=Llama-3.1-8B-Instruct-lora
    "model.model_args.pretrained_model_name_or_path=$DIR"
    "model.tokenizer_args.pretrained_model_name_or_path=$DIR"
    "task_name=$RUN" "$LIMIT" "trainer.args.per_device_train_batch_size=$BATCH"
    "trainer.args.gradient_accumulation_steps=$ACCUM" trainer.args.warmup_ratio=0.0
    trainer.args.logging_steps=1 trainer.args.do_eval=false)
if (( ${#EXTRA[@]} )); then ARGS+=("${EXTRA[@]}"); fi
if (( PREVIEW )); then
    exec python -u src/train.py --cfg job "${ARGS[@]}"
fi
echo "Training $METHOD / $LENGTH / $RUN"
python -c 'import torch; print(torch.cuda.get_device_name(0))'
python -u src/train.py "${ARGS[@]}"
python - "saves/unlearn/$RUN" "$LENGTH" <<'PY'
import json, sys, torch
from pathlib import Path
from safetensors.torch import load_file
out, length = Path(sys.argv[1]), sys.argv[2]
state = json.loads((out / "trainer_state.json").read_text())
key, n = length.split("=")
done = state["global_step"] if key == "steps" else state["epoch"]
bad = done + 1e-6 < int(n) or (key == "steps" and done != int(n))
if bad: raise RuntimeError(f"Expected {length}, got {done}")
weights = load_file(out / "adapter_model.safetensors")
b = [v for k, v in weights.items() if "lora_B" in k]
valid = b and all(torch.isfinite(v).all() for v in b)
if not valid or not any(v.any() for v in b): raise RuntimeError("Check LoRA B")
print("SUCCESS", length, "global_step", state["global_step"], out)
PY
