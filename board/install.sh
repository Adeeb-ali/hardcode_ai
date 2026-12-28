#!/usr/bin/env bash
# Installs and loads the overlay on Kria Ubuntu: sudo ./install.sh
set -euo pipefail

app=fwllm
here="$(cd "$(dirname "$0")" && pwd)"
dest="/lib/firmware/xilinx/$app"

install -d "$dest"
install -m 644 "$here/overlay/fwllm.bit.bin" "$dest/"
dtc -@ -q -I dts -O dtb -o "$dest/$app.dtbo" "$here/overlay/fwllm.dts"
echo '{ "shell_type": "XRT_FLAT", "num_slots": "1" }' > "$dest/shell.json"

xmutil unloadapp >/dev/null 2>&1 || true
xmutil loadapp "$app"
cat /sys/class/fpga_manager/fpga0/state
