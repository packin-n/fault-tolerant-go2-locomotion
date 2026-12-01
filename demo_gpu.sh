#!/usr/bin/env bash
# GPU demo (Isaac Lab, NVIDIA GPU; run setup_training.sh once first, then: conda activate me5418train; ./demo_gpu.sh).
# About 13 minutes after Isaac Sim's first start. Each step is one Isaac Sim process; output goes to work/demo_gpu/.
#   1. training check: 3 PPO iterations of the final task, and 3 distillation iterations of the student from the
#      supplied teacher T1, each with 64 robots
#   2. the final policy Rough-L10-C1, the distilled student Student-D1 and the conventional baseline on a small flat
#      goal test set (dead motor, loads 0, 5, 8 kg, 6 goal bearings, each motor once), arrival and walking falls side by side
#   3. one video of each: front-left calf motor dies at 4 s, 5 kg load, goal 10 m straight ahead
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="$HERE/source"
OUT="$HERE/work/demo_gpu"
mkdir -p "$OUT" && cd "$HERE/work"
TASK=ME5418-Go2-Corridor-Rough-L10-C1
STUDENT_TASK=ME5418-Go2-Corridor-Rough-Distill      # same task; the observations also hold the teacher's input
SMALL=(--protocol goal --goal-alphas 0 --goal-per-cell 1 --goal-healthy-per-cell 1)

echo "== 1/3 training check (3 iterations)"
python "$HERE/scripts/train.py" --task $TASK --num_envs 64 --max_iterations 3 --headless --logger tensorboard --seed 0 \
  --run_name demo_check > "$OUT/train_check.log" 2>&1
grep -a "Learning iteration 2/3" "$OUT/train_check.log" > /dev/null && echo "   PPO training runs"
python "$HERE/scripts/train.py" --task $STUDENT_TASK --checkpoint "$HERE/models/Teacher-T1/model_9999.pt" --num_envs 64 \
  --max_iterations 3 --headless --logger tensorboard --seed 0 --run_name demo_distill > "$OUT/distill_check.log" 2>&1
grep -a "Learning iteration 2/3" "$OUT/distill_check.log" > /dev/null && echo "   distillation runs"

echo "== 2/3 Rough-L10-C1, Student-D1 and the conventional baseline on a small goal test set"
python "$HERE/scripts/evaluate.py" --task $TASK --checkpoint "$HERE/models/Rough-L10-C1/model_9999.pt" "${SMALL[@]}" \
  --policy-name Rough-L10-C1 --out "$OUT/eval_policy" --headless > "$OUT/eval_policy.log" 2>&1
python "$HERE/scripts/evaluate.py" --task $STUDENT_TASK --checkpoint "$HERE/models/Student-D1/model_2999.pt" "${SMALL[@]}" \
  --policy-name Student-D1 --out "$OUT/eval_student" --headless > "$OUT/eval_student.log" 2>&1
python "$HERE/scripts/evaluate.py" --task $TASK --controller trot "${SMALL[@]}" \
  --policy-name Conventional --out "$OUT/eval_conventional" --headless > "$OUT/eval_conventional.log" 2>&1
python "$HERE/scripts/walking_compare.py" Rough-L10-C1="$OUT/eval_policy" Student-D1="$OUT/eval_student" Conventional="$OUT/eval_conventional"

echo "== 3/3 videos"
CLIP=(--task $TASK --fault FL_calf_joint --alpha 0 --onset 4 --payload 5 0 0 --goal-bearing 0 --out "$OUT/videos" --headless)
python "$HERE/scripts/record_onset.py" "${CLIP[@]}" --checkpoint "$HERE/models/Rough-L10-C1/model_9999.pt" > "$OUT/video_policy.log" 2>&1
python "$HERE/scripts/record_onset.py" "${CLIP[@]/$TASK/$STUDENT_TASK}" --checkpoint "$HERE/models/Student-D1/model_2999.pt" \
  > "$OUT/video_student.log" 2>&1
python "$HERE/scripts/record_onset.py" "${CLIP[@]}" --controller trot > "$OUT/video_conventional.log" 2>&1
grep -ah "arrive" "$OUT"/video_*.log || true
ls "$OUT/videos"/*.mp4
