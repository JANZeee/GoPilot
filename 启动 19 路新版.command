#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
echo "GoPilot · 19 路新版   执黑一局"
echo "将打开本地监控页并控制 Offline Games。已落子的对局会保留。"
echo "电脑操作期间请保持游戏在前台。按住 Esc 或点击监控页的停止按钮可中止。"
if [[ ! -f weights/student-19.pt || ! -f weights/policy-19.pt ]]; then
    echo "缺少新版或原版策略权重，请确认正在使用完整的 GoPilot 目录。"
    exit 1
fi
py="./.venv/bin/python"
if [[ ! -x "$py" ]]; then
    if ! command -v uv >/dev/null; then
        echo "找不到 Python 环境，请先安装 uv。"
        exit 1
    fi
    uv venv --python 3.12 .venv
    uv pip install --python "$py" -r requirements.txt
fi
if [[ ! -f "$("$py" -m gopilot.clip)" ]]; then
    "$py" -m gopilot.clip --fetch
fi
bash external/fetch-19.sh
exec "$py" -u -m gopilot play --student --size 19 --games 1 --sims 1 --max-plies 722 --open
