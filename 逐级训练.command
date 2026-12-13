#!/bin/zsh
# Local curriculum. Each process reads GOPILOT_SIZE via the CLI before importing rules.
set -eu
cd "${0:A:h}"
py=./.venv/bin/python
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x "$py" ]]; then
  uv venv --python 3.12 .venv
  uv pip install --python "$py" -r requirements.txt
fi
root="runs/course-$(date +%Y%m%d-%H%M%S)"
mkdir "$root"
echo "自我对弈和换色评估只用本地模拟棋盘，不移动鼠标。结果存放在 $root"
ckpt="${1:-weights/policy.pt}"
for n in 13 19; do
    if [[ $n == 13 ]]; then
        args=(--parallel 16 --rounds 3 --sims 8 --steps 40 --lr .00025)
    else
        args=(--parallel 12 --rounds 2 --sims 6 --steps 32 --lr .00018)
    fi
    "$py" -u -m gopilot train --size "$n" --resume "$ckpt" --out "$root/selfplay-$n" --port 0 "${args[@]}"
    new="$root/selfplay-$n/latest.pt"
    [[ -e "$new" ]] || exit 1
    common=(--size "$n" --sims 6 --seed 4213 --parallel 40 --pairs 20)
    "$py" -u -m gopilot eval "${common[@]}" --checkpoint "$ckpt" --out "$root/baseline-$n"
    "$py" -u -m gopilot eval "${common[@]}" --checkpoint "$new" --out "$root/eval-$n"
    "$py" -u -m gopilot eval --size "$n" --sims 6 --seed 19827 --parallel 32 --pairs 16 --checkpoint "$new" --opponent "$ckpt" --out "$root/duel-$n"
    ckpt="$new"
done
"$py" -m gopilot.report --out "$root/阶段复盘.html" "$root"/{selfplay,baseline,eval,duel}-{13,19}
echo "已保留全部候选权重。最后一个检查点位于 $ckpt"
