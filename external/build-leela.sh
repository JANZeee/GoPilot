#!/bin/bash
# 在空目录中运行 bash /path/to/build-engine.sh，或传入一个新的构建目录。
# 本地 CPU 构建，依赖 macOS arm64、Xcode Command Line Tools 及 zstd。
# 不使用 sudo、Homebrew、Conda 或自动对弈客户端，不安装到系统。
# Leela Zero v0.17，3f297889563bcbec671982c655996ccff63fa253
# https://github.com/leela-zero/leela-zero/releases/tag/v0.17
# 上游代码 GPLv3-or-later，第三方组件例外见解压后的 README.md 和 COPYING。
# Boost 1.78.0 arm64，BSL-1.0，https://anaconda.org/conda-forge/boost-cpp
# 权重来自 https://zero.sjeng.org/index.html 的 #75、#57，仅本地下载使用。
set -euo pipefail
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo '需要 Apple Silicon 原生终端。' >&2
  exit 1
fi
if (( $# > 1 )); then
  echo '用法  bash build-engine.sh [空的目标目录]' >&2
  exit 1
fi
if (( $# == 1 )); then
  mkdir -p "$1"
  cd "$1"
fi
for item in leelaz leela-zero-0.17 dep obj home Makefile boost.conda leela-v0.17.tar.gz 66650b15.gz c83e1b6e.gz; do
  if [[ -e "$item" || -L "$item" ]]; then
    echo "已有 $item ，请指定新的目录。" >&2
    exit 1
  fi
done
for cmd in curl make clang++ shasum tar gzip unzip; do
  command -v "$cmd" >/dev/null || { echo "未找到 $cmd" >&2; exit 1; }
done
if ! command -v zstd >/dev/null && ! python3 -B -c 'from compression import zstd' 2>/dev/null; then
  echo '需要 zstd 命令或 Python 3.14 及其 compression.zstd 模块。' >&2
  exit 1
fi
mkdir dep obj home
export HOME="$PWD/home" TMPDIR="$PWD/obj" CLANG_MODULE_CACHE_PATH="$PWD/obj/modules"
unset MAKEFLAGS
fetch() {
  local name="$1" url="$2"
  echo "下载 $name"
  curl -q --fail --location --silent --show-error --proto '=https' --proto-redir '=https' \
    --retry 3 --connect-timeout 25 --max-time 420 "$url" -o "obj/$name.part"
  mv "obj/$name.part" "$name"
}
weights() {
  local name="$1" sha="$2"
  fetch "$name" "https://zero.sjeng.org/networks/$sha.gz"
  # 官方文件名采用解压后网络文件的完整 SHA-256。
  actual="$(gzip -dc "$name" | shasum -a 256 | awk '{print $1}')"
  if [[ "$actual" != "$sha" ]]; then
    echo "网络校验失败 $name" >&2
    exit 1
  fi
  echo "$name  $actual"
}
unpack_zstd() {
  if command -v zstd >/dev/null; then
    zstd -dq
  else
    python3 -B -c 'import sys, shutil; from compression import zstd; shutil.copyfileobj(zstd.open(sys.stdin.buffer,"rb"),sys.stdout.buffer)'
  fi
}
fetch leela-v0.17.tar.gz https://codeload.github.com/leela-zero/leela-zero/tar.gz/refs/tags/v0.17
fetch boost.conda https://conda.anaconda.org/conda-forge/osx-arm64/boost-cpp-1.78.0-h00df5ed_4.conda
# 固定官方 GitHub 标签源码归档和 conda-forge 包的校验值。
shasum -a 256 -c - <<'CHECKS'
fc2cc2ae9739aeab058dfceee8e4e67fdcfc0f7bfe2777e565a2ba17a5579267  leela-v0.17.tar.gz
b0cc17649597df5139461338a90a7480de92118a9d2c04a9d3aa56df3199968d  boost.conda
CHECKS
tar -xzf leela-v0.17.tar.gz
unzip -p boost.conda 'pkg-*.tar.zst' | unpack_zstd | tar -xf - -C dep \
  include/boost lib/libboost_program_options.dylib lib/libboost_filesystem.dylib \
  lib/libboost_atomic.dylib lib/libboost_system.dylib
cat > Makefile <<'MAKE'
CXX := /usr/bin/clang++
SRC := leela-zero-0.17/src
SOURCES := $(wildcard $(SRC)/*.cpp)
OBJS := $(patsubst $(SRC)/%.cpp,obj/%.o,$(SOURCES))
FLAGS := -std=c++14 -DUSE_CPU_ONLY -DUSE_BLAS -DNDEBUG -O3 -mcpu=native -ffast-math -I$(SRC) -isystem dep/include -Wno-deprecated-declarations
leelaz: $(OBJS)
	$(CXX) -o $@ $(OBJS) -framework Accelerate -lz -Ldep/lib -lboost_program_options -lboost_filesystem -Wl,-rpath,@executable_path/dep/lib -Wl,-rpath,/usr/lib
obj/%.o: $(SRC)/%.cpp
	$(CXX) $(FLAGS) -c $< -o $@
MAKE
/usr/bin/make -s -j4 -f Makefile leelaz
weights 66650b15.gz 66650b159e9da469130453ea5730bd265dc81db00a19e6110ee20fc16597830e
weights c83e1b6e.gz c83e1b6e0ffbf8e684f2d8f6261853f14c553b29ee0e70ff6c34e87d28009c43
for net in 66650b15.gz c83e1b6e.gz; do
  # 仅向一手测试局面请求一个着点，检查 GTP 通信。
  printf 'name\nversion\nboardsize 19\nclear_board\nkomi 7.5\nplay B D4\ngenmove W\nquit\n' |
    ./leelaz --gtp --noponder --timemanage off --seed 17000 -t 1 -v 4 -r 0 -q -w "$net" > "obj/$net.gtp"
  grep -qx '= Leela Zero' "obj/$net.gtp"
  grep -qx '= 0\.17' "obj/$net.gtp"
  grep -Eq '^= [A-HJ-T]([1-9]|1[0-9])$' "obj/$net.gtp"
  [[ "$(grep -c '^=' "obj/$net.gtp")" == 8 ]]
  echo "$net  GTP 通过"
done
echo "完成。请保留 $PWD 下的 dep/lib 及两个网络文件。"
echo '启动命令  HOME="$PWD/home" ./leelaz --gtp --noponder --timemanage off --seed 17000 -t 1 -v 4 -r 0 -q -w 66650b15.gz'
