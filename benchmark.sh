#!/bin/bash

BIN="./kernel_img_processing"
IMAGE=$1
ITERATIONS=5
BASENAME=$(basename "$IMAGE")
EXT="${BASENAME##*.}"
NAME="${BASENAME%.*}"
OUTPUT_CSV="../results/results_${NAME}.csv"

echo "image,filter,device,time_ms" > "$OUTPUT_CSV"

run_test() {
  local filter=$1
  local device=$2
  local output=$($BIN "$IMAGE" "$filter"  $ITERATIONS "$device" 2>&1)
  local time=$(echo "$output" | grep -oP 'Elapsed cpu time:\s*\K[0-9.]+')
  echo "$BASENAME, $filter, $device, $time" >> "$OUTPUT_CSV"
}

if [ "$EXT" == "pgm" ]; then
 for filter in "box" "gaussian" "sharpen"; do
  run_test "$filter" "cpu"
  run_test "$filter" "gpu_naive"
  run_test "$filter" "gpu_tiled"
  if [ "$filter" == "box" ]; then
    run_test "$filter" "gpu_tiled_optimized"
  fi
done
elif [ "$EXT" == "ppm" ]; then
  for filter in "box" "gaussian" "sharpen"; do
    run_test "$filter" "cpu"
    run_test "$filter" "gpu_naive"
    run_test "$filter" "gpu_tiled"
 done
else
 echo "Extension not supported: $EXT"
 exit
fi

cat "$OUTPUT_CSV"
