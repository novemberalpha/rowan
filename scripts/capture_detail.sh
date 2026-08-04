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

# 1. Vertical swipe UP (scrolls down current page to reveal moves, location, date)
X_CENTER=$(( WIDTH / 2 ))
Y_SCROLL_START=$(( HEIGHT * 75 / 100 ))
Y_SCROLL_END=$(( HEIGHT * 30 / 100 ))

# 2. Horizontal swipe LEFT (swipes to next Pokémon & auto-resets scroll to top)
X_NEXT_START=$(( WIDTH * 85 / 100 ))
X_NEXT_END=$(( WIDTH * 15 / 100 ))
Y_NEXT_LEVEL=$(( HEIGHT * 50 / 100 ))

SWIPE_DURATION_V=1000 # ms (slower drag for vertical scroll)
SWIPE_DURATION_H=300  # ms (fast flick for horizontal next Pokémon)
PAUSE_SEC=2.5

echo "Using 2-step detail capture sequence per Pokémon:"
echo "  Step A (Scroll Down): Y1=$Y_SCROLL_START -> Y2=$Y_SCROLL_END (X=$X_CENTER)"
echo "  Step B (Swipe Next) : X1=$X_NEXT_START -> X2=$X_NEXT_END (Y=$Y_NEXT_LEVEL)"
echo "  Settling Pause      : ${PAUSE_SEC}s"

OUTPUT_DIR="${1:-./captures_detail}"
mkdir -p "$OUTPUT_DIR"

# Auto-detect starting segment number
MAX_SEG=$(find "$OUTPUT_DIR" -name "detail_*.mp4" -exec basename {} \; 2>/dev/null | grep -oE '[0-9]+' | sort -rn | head -n1 | sed 's/^0//' || true)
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
  echo "Stopping detail recording and saving segment..."
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord || true
  sleep 4
  if [ -n "${REMOTE_FILE:-}" ] && [ -n "${LOCAL_FILE:-}" ]; then
    echo "Pulling final segment $REMOTE_FILE to $LOCAL_FILE..."
    adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE" 2>/dev/null || true
    adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE" 2>/dev/null || true
  fi
  echo "Detail capture session finished! Video segments saved in $OUTPUT_DIR"
  echo "---------------------------------------------------"
  exit 0
}
trap cleanup SIGINT SIGTERM

echo "Starting continuous Detail View capture session."
echo "Make sure you are on the TOP of the FIRST Pokémon's Detail View before starting."
echo "Press Ctrl+C as soon as you reach the end of your collection."
echo "---------------------------------------------------"

while true; do
  SEG_NAME=$(printf "detail_%02d.mp4" "$SEGMENT_NUM")
  REMOTE_FILE="/sdcard/${SEG_NAME}"
  LOCAL_FILE="${OUTPUT_DIR}/${SEG_NAME}"

  echo "Starting segment $SEGMENT_NUM -> $SEG_NAME..."
  
  adb -s "$DEVICE_ID" shell screenrecord "$REMOTE_FILE" &
  RECORD_PID=$!
  
  sleep 1 # Let screenrecord initialize

  START_TIME=$(date +%s)
  POKEMON_COUNT=0

  while true; do
    NOW=$(date +%s)
    ELAPSED=$(( NOW - START_TIME ))
    
    if [ "$ELAPSED" -ge 150 ]; then
      echo "  Segment 2.5-min duration reached. Finalizing segment $SEGMENT_NUM..."
      break
    fi

    POKEMON_COUNT=$(( POKEMON_COUNT + 1 ))

    # --- Step 1: Capture Top ---
    sleep "$PAUSE_SEC"
    
    # --- Step 2: Swipe to Bottom ---
    adb -s "$DEVICE_ID" shell input swipe "$X_CENTER" "$Y_SCROLL_START" "$X_CENTER" "$Y_SCROLL_END" "$SWIPE_DURATION_V"
    sleep "$PAUSE_SEC" # Pause to allow image to stabilize and capture Bottom
    
    # --- Step 3: Swipe to Next Pokémon ---
    adb -s "$DEVICE_ID" shell input swipe "$X_NEXT_START" "$Y_NEXT_LEVEL" "$X_NEXT_END" "$Y_NEXT_LEVEL" "$SWIPE_DURATION_H"
  done

  # Gracefully stop recording on device
  adb -s "$DEVICE_ID" shell pkill -2 screenrecord 2>/dev/null || kill -2 "$RECORD_PID" || true
  wait "$RECORD_PID" 2>/dev/null || true
  sleep 1

  echo "  Pulling $REMOTE_FILE to $LOCAL_FILE..."
  adb -s "$DEVICE_ID" pull "$REMOTE_FILE" "$LOCAL_FILE"
  adb -s "$DEVICE_ID" shell rm "$REMOTE_FILE"
  echo "  Completed detail segment $SEGMENT_NUM ($POKEMON_COUNT Pokémon captured top+bottom)."
  echo "---------------------------------------------------"

  SEGMENT_NUM=$(( SEGMENT_NUM + 1 ))
  
  echo "Pausing between segments. Starting next segment in 5 seconds (Press Ctrl+C to stop here)..."
  sleep 5
done
