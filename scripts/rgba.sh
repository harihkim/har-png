source /root/.cargo/env
export PATH=/usr/local/cuda/bin:$PATH CUDA_TOOLKIT_PATH=/usr/local/cuda-13.3
cd /content/cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples && tar xzf /content/math_gpu.tgz
cd /content/cuda-rust/cuda-oxide
echo "=== build"
MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_build timeout 3000 cargo oxide run math_gpu 2>&1 | grep -E "^error|^warning: unused|pngtest\]|panicked" -A6 | head -60
cd crates/rustc-codegen-cuda/examples/math_gpu
echo "=== corpus on the GPU (RGB + RGBA)"
rm -rf /content/pngtest; MATH_MODE=pngtest POSTER_DIR=/content/pngtest timeout 1800 target/release/math_gpu 2>&1 | tail -8
python3 /content/verify_corpus.py /content/pngtest/manifest.tsv | tail -8
echo "=== compute-sanitizer (small corpus, PNGTEST_KEEP=1)"
CS=/usr/local/cuda-13.3/bin/compute-sanitizer
export PNGTEST_KEEP=1
for tool in memcheck racecheck synccheck initcheck; do
  rm -rf /content/pt_san
  MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_san timeout 3000 $CS --tool $tool --error-exitcode 9 target/release/math_gpu > /content/san_${tool}.log 2>&1
  echo "--- $tool exit $?: $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY|pngtest\]' /content/san_${tool}.log | tr '\n' ' ')"
done
unset PNGTEST_KEEP
echo "=== full-res posters, default gpu encoder (stall check)"
T0=$(date +%s)
MATH_MODE=poster POSTER_SCALE=1.0 POSTER_N=8388608 POSTER_ITERS=128 POSTER_BURN=300 POSTER_DIR=/content/posters \
  timeout 1800 target/release/math_gpu 2>&1 | grep -E "poster\]   |gpu:|rror|panic"
echo "=== wall $(( $(date +%s) - T0 ))s"; ls -la /content/posters
echo "=== DONE"
