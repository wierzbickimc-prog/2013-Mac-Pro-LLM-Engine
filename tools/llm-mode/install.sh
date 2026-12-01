#!/usr/bin/env bash
# Install LLM mode. Run with sudo from the repository: sudo tools/llm-mode/install.sh
# Installs root-owned copies, so editing the repository files later does not change what runs as root.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
user=${SUDO_USER:?run with sudo from your own account}
home=$(getent passwd "$user" | cut -d: -f6)

install -o root -g root -m 0755 "$here/llm-mode" /usr/local/sbin/llm-mode
install -o root -g root -m 0755 -d /usr/local/libexec
install -o root -g root -m 0755 "$here/llm-mode-console" /usr/local/libexec/llm-mode-console
install -o root -g root -m 0644 "$here/llm-mode-console.service" /etc/systemd/system/llm-mode-console.service
systemctl daemon-reload

# passwordless only for this one root-owned command
tmp=$(mktemp)
echo "$user ALL=(root) NOPASSWD: /usr/local/sbin/llm-mode" > "$tmp"
visudo -cf "$tmp"
install -o root -g root -m 0440 "$tmp" /etc/sudoers.d/llm-mode
rm -f "$tmp"

# desktop launcher for the user (app grid, search "LLM mode")
apps="$home/.local/share/applications"
install -o "$user" -g "$user" -m 0755 -d "$apps"
install -o "$user" -g "$user" -m 0644 /dev/stdin "$apps/llm-mode.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=LLM mode
Comment=Stop the desktop to free GPU memory for inference
Exec=$here/llm-mode-launch
Icon=utilities-terminal
Terminal=false
Categories=System;
EOF
echo "installed. enter:  LLM mode in the app grid, or: sudo llm-mode on"
echo "           leave:  any key on the console, or over SSH: sudo llm-mode off"
