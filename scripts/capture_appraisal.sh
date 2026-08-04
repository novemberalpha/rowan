#!/usr/bin/env bash
set -euo pipefail

# Ensure ADB device is connected
DEVICE_ID=$(adb devices | grep -v "List" | grep "device$" | cut -f1 | head -n1)

if [ -z "$DEVICE_ID" ]; then
  echo "Error: No ADB device connected in 'device' mode."
  exit 1
fi

echo "Connected device: $DEVICE_ID"

# Screen resolution & dynamic horizontal swipe coordinate calculation
SIZE_OUTPUT=$(adb -s "$DEVICE_ID" shell wm size)
WIDTH=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f1)
HEIGHT=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f2)

X_START=$(( WIDTH * 85 / 100 ))
X_END=$(( WIDTH * 15 / 100 ))
Y_LEVEL=$(( HEIGHT * 50 / 100 ))
SWIPE_DURATION=300 # ms
PAUSE_SEC=2.0

echo "Using appraisal swipe left config: X1=$X_START -> X2=$X_END, Y=$Y_LEVEL, duration=${SWIPE_DURATION}ms, pause=${PAUSE_SEC}s"

OUTPUT_DIR="${1:-./captures_appraisal}"
mkdir -p "$OUTPUT_DIR"

# Auto-detect starting segment number
MAX_SEG=$(find "$OUTPUT_DIR" -name "appr_*.mp4" -exec basename {} \; 2>/dev/null | grep -oE '[0-9]+' | sort -rn | head -n1 | sed 's/^0//' || true)
if [ -n "$MAX_SEG" ]; then
  SEGMENT_NUM=$(( MAX_SEG + 1 ))
  echo "Auto-detected existing segments. Resuming at segment number $SEGMENT_NUM..."
else
  SEGMENT_NUM=1
fi

REMOTE_FILE=""
LOCAL_FILE=""

# Prevent screen sleep
adb -s "$DEVICE_ID" shell settings put system screen_off_timeout 600000

cleanup() {
  echo ""
  echo "---------------------------------------------------"
  echo "Stopping appraisal recording and saving segment..."
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord || true
  sleep 4
  if [ -n "${REMOTE_FILE:-}" ] && [ -n "${LOCAL_FILE:-}" ]; then
    echo "Pulling final segment $REMOTE_FILE to $LOCAL_FILE..."
    adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE" 2>/dev/null || true
    adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE" 2>/dev/null || true
  fi
  echo "Appraisal capture session finished! Video segments saved in $OUTPUT_DIR"
  echo "---------------------------------------------------"
  exit 0
}
trap cleanup SIGINT SIGTERM

echo "Starting continuous Appraisal View capture session."
echo "Open the APPRAISE screen on the FIRST Pokémon before starting."
echo "Press Ctrl+C as soon as you reach the end of your collection."
echo "---------------------------------------------------"

while true; do
  SEG_NAME=$(printf "appr_%02d.mp4" "$SEGMENT_NUM")
  REMOTE_FILE="/sdcard/${SEG_NAME}"
  LOCAL_FILE="${OUTPUT_DIR}/${SEG_NAME}"

  echo "Starting segment $SEGMENT_NUM -> $SEG_NAME..."
  
  adb -s "$DEVICE_ID" shell screenrecord "$REMOTE_FILE" &
  RECORD_PID=$!
  
  sleep 1 # Let screenrecord initialize

  START_TIME=$(date +%s)
  SWIPE_COUNT=0

  while true; do
    NOW=$(date +%s)
    ELAPSED=$(( NOW - START_TIME ))
    
    if [ "$ELAPSED" -ge 150 ]; then
      echo "  Segment 2.5-min duration reached. Finalizing segment $SEGMENT_NUM..."
      break
    fi

    SWIPE_COUNT=$(( SWIPE_COUNT + 1 ))
    # Swipe left to move to next appraisal screen
    adb -s "$DEVICE_ID" shell input swipe "$X_START" "$Y_LEVEL" "$X_END" "$Y_LEVEL" "$SWIPE_DURATION"
    sleep "$PAUSE_SEC"
  done

  # Gracefully stop recording on device
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord 2>/dev/null || kill -2 "$RECORD_PID" || true
  wait "$RECORD_PID" 2>/dev/null || true
  sleep 1

  echo "  Pulling $REMOTE_FILE to $LOCAL_FILE..."
  adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE"
  
  # Validate file size to detect crashes
  FILE_SIZE=$(stat -c%s "$LOCAL_FILE" 2>/dev/null || stat -f%z "$LOCAL_FILE" 2>/dev/null || echo "0")
  if [ "$FILE_SIZE" -lt 1000 ]; then
      echo "CRITICAL ERROR: Pulled video file $LOCAL_FILE is empty or corrupted ($FILE_SIZE bytes)!"
      echo "The device screenrecord process likely crashed. Aborting."
      rm -f "$LOCAL_FILE"
      exit 1
  fi
  
  adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE"
  echo "  Completed appraisal segment $SEGMENT_NUM ($SWIPE_COUNT appraisals swiped)."
  echo "---------------------------------------------------"

  SEGMENT_NUM=$(( SEGMENT_NUM + 1 ))
  
  echo "Pausing between segments. Starting next segment in 5 seconds (Press Ctrl+C to stop here)..."
  sleep 5
done
