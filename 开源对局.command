#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export GOPILOT_SIZE=19 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
echo "GoPilot    19 路开源对比"
echo "1    查看已完成的对局报告"
echo "2    从空盘开始，每个模型换色对弈两局"
echo "3    五组开局，重测全部 40 局，再用 B18 估目"
read -r "mode?选择 [1]  "
mode=${mode:-1}
case "$mode" in
  1) if [[ -f reports/engine-comparison.html ]]; then open reports/engine-comparison.html; else open '../GoPilot-开源对比.html'; fi; exit ;;
  2) pairs=1 ;;
  3) pairs=5 ;;
  *) echo '请选择 1、2 或 3';exit 1 ;;
esac
py="./.venv/bin/python"
if [[ ! -x "$py" ]];then
  uv venv --python 3.12 .venv
  uv pip install --python "$py" -r requirements.txt
fi
[[ -x external/local/kata/build/katago ]] || bash external/build-kata.sh external/local/kata
[[ -x external/local/leela/leelaz ]] || bash external/build-leela.sh external/local/leela
folder="runs/match-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$folder"
for key in lz57 lz75 b6 b10;do
  "$py" -u -m gopilot.gtpmatch "$key" --pairs "$pairs" --out "$folder/open-$key" --port 0
done
if [[ $pairs == 5 ]]; then
  "$py" -u -m gopilot.gtpreview --logdir "$folder/probe" "$folder"/open-*
fi
"$py" tests/verify_open.py --require $((2*pairs)) "$folder"/open-*
"$py" -m gopilot.benchreport --out "$folder/对局报告.html" "$folder"/open-*
open "$folder/对局报告.html"
