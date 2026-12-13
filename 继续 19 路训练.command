#!/bin/zsh
# A separate working run preserves the archived training and the deployed model.
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
py="./.venv/bin/python"
if [[ ! -x "$py" ]]; then
    uv venv --python 3.12 .venv
    uv pip install --python "$py" -r requirements.txt
fi
bash external/fetch-19.sh
out=runs/course19-next
if [[ ! -e "$out" ]]; then
    tmp=$(mktemp -d runs/new-training-XXXXXX)
    cp -R runs/course19-train/. "$tmp/"
    mv "$tmp" "$out"
fi
target=$("$py" -c 'from pathlib import Path; import torch,sys; print(torch.load(Path(sys.argv[1])/"latest.pt",weights_only=True,map_location="cpu")["rounds"]+1)' "$out")
echo "将接着训练第 $target 轮，新增 24 局。保持已验收的模型不变。"
"$py" -u -m gopilot.course19 --resume --out "$out" --rounds "$target"
echo "本轮权重位于 $out/rl.pt"
if [[ -x external/local/kata/build/katago && -f external/local/kata/b6.txt.gz ]]; then
    echo "开始 6 局独立开发开局对战，成绩仅供调试。"
    "$py" -u -m gopilot.exam19 --role rl --sims 1 --dev --workers 2 --opponent b6 \
      --checkpoint "$out/rl.pt" --out "$out/dev-$target"
fi
echo "训练结束。已保留原版与所有续训检查点，未接管鼠标。"
