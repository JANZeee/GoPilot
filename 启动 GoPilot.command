#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "GoPilot   围棋实验室"
echo "1   在 Offline Games 下棋"
echo "2   自我对弈，继续训练"
echo "3   配对换色评估"
echo "4   打开已保存的复盘报告"
echo "5   实战并在每局结束后更新权重"
read -r "mode?选择模式 [1]  "
mode=${mode:-1}
if [[ "$mode" == 4 ]]; then
  if [[ -f reports/desktop.html ]]; then open reports/desktop.html; else open "../GoPilot-报告.html"; fi
  exit
fi
if [[ ! -x .venv/bin/python ]]; then
  if ! command -v uv >/dev/null; then
    echo "需要 uv 或已有的 Python 3.12 虚拟环境。请查看 README.md。"
    exit 1
  fi
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi
py="./.venv/bin/python"
read -r "size?棋盘路数 9 / 13 / 19 [19]  "
size=${size:-19}
case "$size" in
  9) sims=48; count=32; learn_rate=.00065; rollouts=12; steps=84 ;;
  13) sims=32; count=16; learn_rate=.00025; rollouts=8; steps=40 ;;
  19) sims=32; count=12; learn_rate=.00018; rollouts=6; steps=32 ;;
  *) echo '仅支持 9、13、19 路'; exit 1 ;;
esac
opts=(--size "$size" --open)
case "$mode" in
  1|5)
    if [[ ! -f "$("$py" -m gopilot.clip)" ]]; then
      "$py" -m gopilot.clip --fetch
    fi
    echo "将启动游戏并使用鼠标。请让游戏保持前台。按住 Esc 或在监控页停止。"
    read -r "level?难度 Hard / Medium [Hard]  "
    read -r "number?对局数，0 为持续对局 [1]  "
    if [[ "$mode" == 5 ]]; then opts+=(--learn); fi
    if [[ "$size" == 19 ]]; then opts+=(--seed 72 --max-plies 722); fi
    "$py" -u -m gopilot play "${opts[@]}" --sims "$sims" --level "${level:-Hard}" --games "${number:-1}"
    ;;
  2)
    read -r "number?训练轮数，0 为持续训练 [2]  "
    read -r "ckpt?续训权重路径，留空从内置模型开始  "
    if [[ -n "$ckpt" ]]; then opts+=(--resume "$ckpt"); fi
    "$py" -u -m gopilot train "${opts[@]}" --rounds "${number:-2}" --sims "$rollouts" --parallel "$count" --steps "$steps" --lr "$learn_rate"
    ;;
  3)
    read -r "number?开局对数，每对交换黑白下两局 [20]  "
    read -r "ckpt?待评估权重路径，留空使用内置模型  "
    if [[ -n "$ckpt" ]]; then opts+=(--checkpoint "$ckpt"); fi
    "$py" -u -m gopilot eval "${opts[@]}" --sims 6 --pairs "${number:-20}" --parallel 40
    ;;
  *) echo '无此选项'; exit 1 ;;
esac
