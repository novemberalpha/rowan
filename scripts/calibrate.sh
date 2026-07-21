#!/usr/bin/env bash
set -euo pipefail

# Ensure ADB device is connected
DEVICE_ID=$(adb devices | grep -v "List" | grep "device$" | cut -f1 | head -n1)

if [ -z "$DEVICE_ID" ]; then
  echo "Error: No ADB device connected in 'device' mode."
  echo "Please connect your Pixel 10a, enable USB debugging, and accept the authorization prompt."
  exit 1
fi

echo "Connected device: $DEVICE_ID"

# 1. Query real screen resolution
SIZE_OUTPUT=$(adb -s "$DEVICE_ID" shell wm size)
echo "Raw wm size output: $SIZE_OUTPUT"

# Extract width and height (handling formats like "Physical size: 1080x2400")
WIDTH=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f1)
HEIGHT=$(echo "$SIZE_OUTPUT" | grep -oE '[0-9]+x[0-9]+' | cut -d'x' -f2)

if [ -z "$WIDTH" ] || [ -z "$HEIGHT" ]; then
  echo "Error: Could not parse screen dimensions."
  exit 1
fi

echo "Detected Screen Size: ${WIDTH}x${HEIGHT}"

# Calculate relative swipe bounds (center X, ~75% Y start to ~35% Y end)
# Adjust default multipliers if box grid offset requires specific top/bottom padding
X_CENTER=$(( WIDTH / 2 ))
Y_START=$(( HEIGHT * 75 / 100 ))
Y_END=$(( HEIGHT * 35 / 100 ))
SWIPE_DURATION=400 # ms

echo "Calculated Swipe Coordinates:"
echo "  X: $X_CENTER"
echo "  Y1 (Start): $Y_START"
echo "  Y2 (End): $Y_END"
echo "  Swipe Duration: ${SWIPE_DURATION}ms"

# 2. Prepare screen recording in background
REMOTE_CALIB="/sdcard/pogo_calib.mp4"
LOCAL_CALIB="./pogo_calib.mp4"

echo "Starting screen recording on device to $REMOTE_CALIB..."
adb -s "$DEVICE_ID" shell screenrecord "$REMOTE_CALIB" &
RECORD_PID=$!

sleep 1 # Let screenrecord initialize

echo "Executing 8 calibrated test swipes..."
for i in $(seq 1 8); do
  echo "  Swipe $i/8..."
  adb -s "$DEVICE_ID" shell input swipe "$X_CENTER" "$Y_START" "$X_CENTER" "$Y_END" "$SWIPE_DURATION"
  sleep 1.2 # Settling time
done

echo "Stopping screen recording..."
# Stop screenrecord gracefully via SIGINT or kill
adb -s "$DEVICE_ID" shell pkill -2 screenrecord || kill -2 "$RECORD_PID" || true
wait "$RECORD_PID" 2>/dev/null || true
sleep 1

echo "Pulling $REMOTE_CALIB to $LOCAL_CALIB..."
adb -s "$DEVICE_ID" pull "$REMOTE_CALIB" "$LOCAL_CALIB"
adb -s "$DEVICE_ID" shell rm "$REMOTE_CALIB"

echo "Calibration clip successfully created at $LOCAL_CALIB!"
echo "Please review the clip or send it back for overlap & icon clarity verification."
