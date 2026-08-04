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
# We perform a safe, overlapping 50% scroll (roughly 3 rows). 
# This guarantees massive overlap between frames so the smart computer vision tracker can flawlessly stitch and deduplicate the grid.
SWIPE_DIST=$(( HEIGHT * 50 / 100 ))
Y_START=$(( HEIGHT * 80 / 100 ))
Y_END=$(( Y_START - SWIPE_DIST ))
SWIPE_DURATION=1000 # ms (faster drag prevents the OS from buffering and flicking)
PAUSE_SEC=2.0

# Custom overrides if provided as environment variables
Y_START=${Y_START_OVERRIDE:-$Y_START}
Y_END=${Y_END_OVERRIDE:-$Y_END}

echo "Using swipe config: X=$X_CENTER, Y1=$Y_START, Y2=$Y_END, duration=${SWIPE_DURATION}ms, pause=${PAUSE_SEC}s"

OUTPUT_DIR="${1:-./captures_grid}"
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
  sleep 4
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

    # We use a Monkey script to simulate a perfect drag-and-hold gesture.
    # By holding the 'finger' still for 500ms at the end of the swipe before lifting,
    # we completely kill all kinetic scroll momentum in Android.
    MONKEY_FILE="/tmp/pogo_swipe.txt"
    echo "type= raw events" > "$MONKEY_FILE"
    echo "count= 1" >> "$MONKEY_FILE"
    echo "speed= 1.0" >> "$MONKEY_FILE"
    echo "start data >>" >> "$MONKEY_FILE"
    
    # Generate monotonically increasing timestamps to feed Android's VelocityTracker.
    # Passing 0 for eventTime causes Android to calculate infinite velocity on lift-off!
    TIME=10000000
    # Touch DOWN
    echo "DispatchPointer($TIME, $TIME, 0, $X_CENTER, $Y_START, 1, 1, -1, 1, 1, 0, 0)" >> "$MONKEY_FILE"
    
    # Drag MOVE (interpolate in 20 steps for smoothness)
    STEPS=20
    for (( i=1; i<=STEPS; i++ )); do
      Y_CUR=$(( Y_START - (Y_START - Y_END) * i / STEPS ))
      TIME=$(( TIME + 25 ))
      echo "DispatchPointer(10000000, $TIME, 2, $X_CENTER, $Y_CUR, 1, 1, -1, 1, 1, 0, 0)" >> "$MONKEY_FILE"
      echo "UserWait(25)" >> "$MONKEY_FILE"
    done
    
    # The crucial HOLD (wait 500ms without lifting to stop the fling)
    TIME=$(( TIME + 500 ))
    echo "UserWait(500)" >> "$MONKEY_FILE"
    
    # Touch UP
    echo "DispatchPointer(10000000, $TIME, 1, $X_CENTER, $Y_END, 1, 1, -1, 1, 1, 0, 0)" >> "$MONKEY_FILE"

    # Execute the custom drag gesture
    adb -s "$DEVICE_ID" push "$MONKEY_FILE" /sdcard/pogo_swipe.txt > /dev/null 2>&1
    adb -s "$DEVICE_ID" shell monkey -f /sdcard/pogo_swipe.txt 1 > /dev/null 2>&1
    
    SWIPE_COUNT=$(( SWIPE_COUNT + 1 ))
    sleep "$PAUSE_SEC"
  done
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
