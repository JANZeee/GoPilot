# 生成第 3 局演示

在 macOS 上使用仓库的 Python 环境、系统字体和 FFmpeg。请从仓库根目录执行，输出保存在当前工具目录。脚本读取 `runs/challenge-rl` 的第 3 局和部署权重哈希，生成落子音效与 1080p、60 fps 回放。核验程序解码全部 990 帧，将棋盘逐帧与对局记录比较。生成的 `match.mp4` 不会覆盖仓库中的视频。

```bash
source .venv/bin/activate
cd tools/replay
python sound.py
python movie.py encode
python verify.py
```
