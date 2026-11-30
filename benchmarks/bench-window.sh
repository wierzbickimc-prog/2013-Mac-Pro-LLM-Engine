#!/usr/bin/env bash
# Run a command with the 9B production service stopped; always restart it.
set -euo pipefail
service=mfg-local-model.service
systemctl --user stop "$service"
trap 'systemctl --user start "$service"; systemctl --user is-active "$service"' EXIT
sleep 2
"$@"
