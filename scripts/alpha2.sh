source /root/.cargo/env
export PATH=/usr/local/cuda/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3
cd /content/cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples && tar xzf /content/math_gpu.tgz
cd /content/cuda-rust/cuda-oxide
echo "=== build + quick corpus"
MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_build timeout 3000 cargo oxide run math_gpu 2>&1 | grep -E "^error|^warning: unused|pngtest\]|panicked" -A8 | head -60
cd crates/rustc-codegen-cuda/examples/math_gpu
P="MATH_MODE=poster POSTER_SCALE=1.0 POSTER_N=8388608 POSTER_ITERS=128 POSTER_BURN=300"
for run in keep default keep default; do
  echo "=== pool $run"; rm -rf /content/pdl
  if [ $run = default ]; then export POSTER_POOL_KEEP=0; else unset POSTER_POOL_KEEP; fi
  env $P POSTER_DIR=/content/pdl timeout 1800 target/release/math_gpu 2>&1 | grep -E "gpu:|rror|panic" | sed 's/.*sizes+gather+download/s+g+d/'
done; unset POSTER_POOL_KEEP
echo "=== RGB Thomas, all encoders in one run (pinned gpu download vs png crate)"
rm -rf /content/pb2; env $P POSTER_IDS=2 POSTER_PNG=all POSTER_DIR=/content/pb2 timeout 1800 target/release/math_gpu 2>&1 | grep -E "poster\]   |rror|panic"
python3 /content/verify.py /content/pb2
echo "=== RGBA Lorenz + Thomas, cpu zlib vs gpu-lz vs gpu in one run"
rm -rf /content/pb3; env $P POSTER_IDS=0,2 POSTER_ALPHA=1 POSTER_PNG=all POSTER_DIR=/content/pb3 timeout 1800 target/release/math_gpu 2>&1 | grep -E "poster\]   |rror|panic"
python3 /content/verify.py /content/pb3
echo "=== DONE"
