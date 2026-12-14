#!/usr/bin/env bash
# uncork_7900xtx.sh — Pin AMD Radeon RX 7900 XTX (gfx1100, 0x744c) to COMPUTE profile,
# 400W board power cap, and top FCLK (2301 MHz) / MCLK (1249 MHz = 960 GB/s GDDR6) for max tok/s.
# Usage: sudo ./uncork_7900xtx.sh [reset]
set -euo pipefail

CARD_DEV=""
for d in /sys/class/drm/card*/device; do
    if [[ -f "$d/device" ]] && [[ "$(cat "$d/device")" == "0x744c" ]]; then
        CARD_DEV="$d"
        break
    fi
done

if [[ -z "$CARD_DEV" ]]; then
    echo "ERROR: RX 7900 XTX (0x744c) not found under /sys/class/drm/card*/device" >&2
    exit 1
fi

HWMON_DIR="$(ls -d "$CARD_DEV"/hwmon/hwmon* | head -n1)"

if [[ "${1:-}" == "reset" ]]; then
    echo "auto" > "$CARD_DEV/power_dpm_force_performance_level"
    if [[ -f "$HWMON_DIR/power1_cap_default" ]]; then
        cat "$HWMON_DIR/power1_cap_default" > "$HWMON_DIR/power1_cap"
    fi
    echo "[uncork_7900xtx] Restored automatic DPM & default power cap on $CARD_DEV"
    exit 0
fi

echo "manual" > "$CARD_DEV/power_dpm_force_performance_level"
echo "5"      > "$CARD_DEV/pp_power_profile_mode"   # 5 = COMPUTE
echo "7"      > "$CARD_DEV/pp_dpm_fclk"             # 2301 MHz Infinity Fabric
echo "3"      > "$CARD_DEV/pp_dpm_mclk"             # 1249 MHz GDDR6 (960 GB/s)
if [[ -f "$HWMON_DIR/power1_cap_max" ]]; then
    cat "$HWMON_DIR/power1_cap_max" > "$HWMON_DIR/power1_cap"
fi

echo "[uncork_7900xtx] Pinned $CARD_DEV -> COMPUTE, FCLK=2301 MHz, MCLK=1249 MHz, Power=$(awk '{printf "%.0fW", $1/1e6}' "$HWMON_DIR/power1_cap")"
