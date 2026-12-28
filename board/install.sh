#!/usr/bin/env bash
# Installs and loads the overlay on Kria Ubuntu: sudo ./install.sh
set -euo pipefail

app=fwllm
here="$(cd "$(dirname "$0")" && pwd)"
dest="/lib/firmware/xilinx/$app"
user="${SUDO_USER:-ubuntu}"

install -d "$dest"
install -m 644 "$here/overlay/fwllm.bit.bin" "$dest/"
dtc -@ -q -I dts -O dtb -o "$dest/$app.dtbo" "$here/overlay/fwllm.dts"
echo '{ "shell_type": "XRT_FLAT", "num_slots": "1" }' > "$dest/shell.json"

getent group "$app" >/dev/null || groupadd --system "$app"
usermod -aG "$app" "$user"
echo "SUBSYSTEM==\"uio\", ATTR{name}==\"$app\", GROUP=\"$app\", MODE=\"0660\"" > "/etc/udev/rules.d/60-$app.rules"
udevadm control --reload

xmutil unloadapp >/dev/null 2>&1 || true
xmutil loadapp "$app"
udevadm settle
cat /sys/class/fpga_manager/fpga0/state
