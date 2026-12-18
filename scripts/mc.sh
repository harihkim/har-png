cd /content/cuda-rust/cuda-oxide/crates/rustc-codegen-cuda/examples/math_gpu
CS=/usr/local/cuda-13.3/bin/compute-sanitizer
echo "=== memcheck, stream-ordered tracking off, all encoders, RGB + RGBA"
rm -rf /content/pt_san; PNGTEST_KEEP=1 MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_san timeout 3000 $CS --tool memcheck --track-stream-ordered-races no --error-exitcode 9 target/release/math_gpu > /content/mc_no.log 2>&1
echo "exit $?: $(grep -E 'ERROR SUMMARY|pngtest\]' /content/mc_no.log | tr '\n' ' ')"
echo "=== memcheck, stream-ordered tracking on, continue past errors: reports per kernel"
rm -rf /content/pt_san; PNGTEST_KEEP=1 MATH_MODE=pngtest PNGTEST_QUICK=1 POSTER_DIR=/content/pt_san timeout 3000 $CS --tool memcheck --destroy-on-device-error kernel --print-limit 100000 target/release/math_gpu > /content/mc_all.log 2>&1
grep -E "pngtest\]|ERROR SUMMARY" /content/mc_all.log
grep -E "^=========     at " /content/mc_all.log | sed "s/+0x[0-9a-f]*//" | sort | uniq -c
grep -E "^=========     Access" /content/mc_all.log | sed "s/0x[0-9a-f]*/X/g" | sort | uniq -c
echo "=== DONE"
