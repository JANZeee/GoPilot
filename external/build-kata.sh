#!/bin/bash
# Apple Silicon CPU, private build. Requires macOS Command Line Tools and CMake.
set -euo pipefail
target="${1:?请指定空的构建目录}"
mkdir -p "$target"
cd "$target"
if [[ -n "$(ls -A)" ]]; then
  echo "请选择空目录。"
  exit 1
fi
mkdir home
export HOME="$PWD/home"
fetch() {
  local url="$1" file="$2" sha="$3"
  curl -fLsS --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 25 --max-time 480 "$url" -o "$file.part"
  echo "$sha  $file.part" | shasum -a 256 -c -
  mv "$file.part" "$file"
}
fetch 'https://codeload.github.com/lightvector/KataGo/tar.gz/refs/tags/v1.18.2' src.tar.gz fefd554bfaf0daa00d97ac3a767c7aef8d303545b135b0fbf8bd6837772f8bf9
fetch 'https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz' eigen.tar.gz 8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
base=https://media.katagotraining.org/uploaded/networks/models/kata1
fetch "$base/kata1-b6c96-s175395328-d26788732.txt.gz" b6.txt.gz 48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb
fetch "$base/kata1-b10c128-s1141046784-d204142634.txt.gz" b10.txt.gz 3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4
fetch "$base/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz" b18.bin.gz 9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d
tar xzf src.tar.gz
tar xzf eigen.tar.gz
cmake -S KataGo-1.18.2/cpp -B build -DNO_GIT_REVISION=1 -DUSE_BACKEND=EIGEN -DEIGEN3_INCLUDE_DIRS="$PWD/eigen-3.4.0" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG -mcpu=native'
cmake --build build --parallel 6
build/katago version
