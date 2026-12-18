source /root/.cargo/env
export PATH=/usr/local/cuda/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3
cd /content/cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples && tar xzf /content/math_gpu.tgz
cd /content/cuda-rust/cuda-oxide
MATH_MODE=pngtest PNGTEST_QUICK=1 PNGTEST_COOP=1 POSTER_DIR=/content/pt_build timeout 3000 cargo oxide run math_gpu 2>&1 | grep -E "^error|pngtest\]|panicked" -A6 | head -30
cd crates/rustc-codegen-cuda/examples/math_gpu
P="MATH_MODE=poster POSTER_SCALE=1.0 POSTER_N=8388608 POSTER_ITERS=128 POSTER_BURN=300 POSTER_DIR=/content/pab"
for run in pad nopad pad nopad; do
  echo "=== $run"; rm -rf /content/pab
  if [ $run = nopad ]; then export PAD16_OFF=1; else unset PAD16_OFF; fi
  env $P timeout 1800 target/release/math_gpu 2>&1 | grep -E "gpu:" | sed 's/.*sizes+gather+download/s+g+d/'
done; unset PAD16_OFF
echo "=== memcheck, default encoder only (RGB + RGBA)"
rm -rf /content/pt_san; PNGTEST_KEEP=1 PNGTEST_COOP=1 MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_san timeout 3000 /usr/local/cuda-13.3/bin/compute-sanitizer --tool memcheck --error-exitcode 9 target/release/math_gpu > /content/san_mc_coop.log 2>&1
echo "exit $?: $(grep -E 'ERROR SUMMARY|pngtest\]' /content/san_mc_coop.log | tr '\n' ' ')"
grep -E "^--- " /content/rgba.log
echo "=== DONE"
