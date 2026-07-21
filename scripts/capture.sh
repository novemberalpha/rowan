#!/usr/bin/env bash
set -euo pipefail

# Ensure ADB device is connected
DEVICE_ID=$(adb devices | grep -v "List" | grep "device$" | cut -f1 | head -n1)

if [ -z "$DEVICE_ID" ]; then
  echo "Error: No ADB device connected in 'device' mode."
  exit 1
fi

echo "Connected device: $DEVICE_ID"

# Screen resolution & dynamic swipe coordinate calculation
SIZE_OUTPUT=$(adb -s "$DEVICE_ID" shell wm size)
WIDTH=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f1)
HEIGHT=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f2)

X_CENTER=$(( WIDTH / 2 ))
Y_START=$(( HEIGHT * 75 / 100 ))
Y_END=$(( HEIGHT * 35 / 100 ))
SWIPE_DURATION=400 # ms
PAUSE_SEC=1.2

# Custom overrides if provided as environment variables
Y_START=${Y_START_OVERRIDE:-$Y_START}
Y_END=${Y_END_OVERRIDE:-$Y_END}

echo "Using swipe config: X=$X_CENTER, Y1=$Y_START, Y2=$Y_END, duration=${SWIPE_DURATION}ms, pause=${PAUSE_SEC}s"

OUTPUT_DIR="${1:-./captures}"
mkdir -p "$OUTPUT_DIR"

SEGMENT_NUM=1
REMOTE_FILE=""
LOCAL_FILE=""

# Prevent screen sleep
adb -s "$DEVICE_ID" shell settings put system screen_off_timeout 600000

cleanup() {
  echo ""
  echo "---------------------------------------------------"
  echo "Stopping screen recording and saving segment..."
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord || true
  sleep 1
  if [ -n "${REMOTE_FILE:-}" ] && [ -n "${LOCAL_FILE:-}" ]; then
    echo "Pulling final segment $REMOTE_FILE to $LOCAL_FILE..."
    adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE" 2>/dev/null || true
    adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE" 2>/dev/null || true
  fi
  echo "Capture session finished! All video segments saved in $OUTPUT_DIR"
  echo "---------------------------------------------------"
  exit 0
}
trap cleanup SIGINT SIGTERM

echo "Starting continuous box capture session."
echo "Press Ctrl+C as soon as you reach the bottom of your Pokémon box."
echo "---------------------------------------------------"

while true; do
  SEG_NAME=$(printf "pogo_%02d.mp4" "$SEGMENT_NUM")
  REMOTE_FILE="/sdcard/${SEG_NAME}"
  LOCAL_FILE="${OUTPUT_DIR}/${SEG_NAME}"

  echo "Starting segment $SEGMENT_NUM -> $SEG_NAME..."
  
  # Screenrecord caps at ~3 mins. We cap segments around ~150 seconds (2.5 mins)
  adb -s "$DEVICE_ID" shell screenrecord "$REMOTE_FILE" &
  RECORD_PID=$!
  
  sleep 1 # Let screenrecord initialize

  # Run swipe loop for ~150 seconds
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
    adb -s "$DEVICE_ID" shell input swipe "$X_CENTER" "$Y_START" "$X_CENTER" "$Y_END" "$SWIPE_DURATION"
    sleep "$PAUSE_SEC"
  done

  # Gracefully stop recording on device
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord || kill -2 "$RECORD_PID" || true
  wait "$RECORD_PID" 2>/dev/null || true
  sleep 1

  echo "  Pulling $REMOTE_FILE to $LOCAL_FILE..."
  adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE"
  adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE"
  echo "  Completed segment $SEGMENT_NUM ($SWIPE_COUNT swipes saved)."
  echo "---------------------------------------------------"

  SEGMENT_NUM=$(( SEGMENT_NUM + 1 ))
  
  echo "Pausing between segments. Starting next segment in 5 seconds (Press Ctrl+C to stop here)..."
  sleep 5
done
