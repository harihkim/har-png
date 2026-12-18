#!/bin/bash
# Toolchain setup on a Colab L4 VM for NVIDIA CUDA Rust (cuda-oxide + cutile-rs),
# restoring the slow parts from a Google Drive cache when it is mounted.
#
#   cuda-13.3.tar.zst  /usr/local/cuda-13.3 (apt cuda-toolkit-13-3, minus Nsight GUIs)  ~7 min to build
#   rust.tar.zst       ~/.rustup + ~/.cargo (stable + 1.99.1 w/ rustc-dev, crate registry)
#   cuda-rust.tar.zst  /content/cuda-rust checkout WITH target/ dirs (backend, cutile, clay_gpu)
#
# Archives keep absolute paths and mtimes, so cargo sees the restored build as fresh.
# Run cache_save.sh afterwards to (re)write the cache.
set -x
export DEBIAN_FRONTEND=noninteractive
CACHE=${CACHE:-/content/drive/MyDrive/colab-cache/cuda-rust-l4}
step() { echo "=== STEP: $* === $(date +%T)"; }
cached() { [ -f "$CACHE/$1" ]; }
restore() { step "restore $1 ($(du -h "$CACHE/$1" | cut -f1))"; zstd -dc -T0 "$CACHE/$1" | tar -x -C /; }

step apt-base
apt-get update -qq
apt-get install -y -qq lsb-release wget software-properties-common gnupg git build-essential libffi-dev pkg-config zstd fonts-dejavu-core fonts-dejavu-extra
if [ -d "$CACHE" ]; then echo "drive cache: $CACHE"; ls -la "$CACHE"; else echo "no drive cache at $CACHE"; fi

step llvm-21
wget -q https://apt.llvm.org/llvm.sh -O /tmp/llvm.sh && chmod +x /tmp/llvm.sh && /tmp/llvm.sh 21 all
apt-get install -y -qq libclang-21-dev libclang-common-21-dev || true

step cuda-13.3
if cached cuda-13.3.tar.zst; then
  restore cuda-13.3.tar.zst
  echo /usr/local/cuda-13.3/targets/x86_64-linux/lib > /etc/ld.so.conf.d/988_cuda-13.3.conf && ldconfig
else
  if ! apt-cache show cuda-toolkit-13-3 >/dev/null 2>&1; then
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/k.deb && dpkg -i /tmp/k.deb && apt-get update -qq
  fi
  apt-get install -y -qq cuda-toolkit-13-3
fi
ls /usr/local/cuda-13.3/bin | grep -i tile

step rust
if cached rust.tar.zst; then
  restore rust.tar.zst
else
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  source $HOME/.cargo/env
  rustup toolchain install 1.99.1 --profile minimal
  rustup component add rust-src rustc-dev llvm-tools --toolchain 1.99.1
fi
source $HOME/.cargo/env
rustup toolchain list

step clone
if cached cuda-rust.tar.zst; then
  rm -rf /content/cuda-rust && restore cuda-rust.tar.zst
  git -C /content/cuda-rust log -1 --format='cuda-rust @ %h %cs %s'
else
  cd /content && rm -rf cuda-rust && git clone -q --depth 1 https://github.com/NVIDIA/cuda-rust.git
fi

step cutile-hello
cd /content/cuda-rust/cutile-rs && CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3 timeout 1800 cargo run -q --release -p cutile-examples --example hello_world 2>&1 | tail -15
step oxide-vecadd
cd /content/cuda-rust/cuda-oxide && export PATH=/usr/local/cuda/bin:$PATH && timeout 2400 cargo oxide run vecadd 2>&1 | tail -6
step done
