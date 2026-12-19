#!/usr/bin/env bash
# Install and start APEX as a persistent systemd --user service (no root needed).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
API_HOST="${APEX_API_HOST:-0.0.0.0}"
API_PORT="${APEX_API_PORT:-8700}"
mkdir -p "$UNIT_DIR" "$ROOT/data/run"

cat > "$UNIT_DIR/apex-scheduler.service" <<EOF
[Unit]
Description=APEX Autonomous Market Intelligence Scheduler
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT
EnvironmentFile=$ROOT/.env
ExecStart=$ROOT/.venv/bin/python -m apex run
Restart=always
RestartSec=15
Nice=10
MemoryMax=6G

[Install]
WantedBy=default.target
EOF

cat > "$UNIT_DIR/apex-api.service" <<EOF
[Unit]
Description=APEX API & Dashboard (with embedded scheduler fallback)
After=network-online.target apex-scheduler.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT
EnvironmentFile=$ROOT/.env
Environment=APEX_EMBED_SCHEDULER=false
ExecStart=$ROOT/.venv/bin/python -m apex api --host $API_HOST --port $API_PORT
Restart=always
RestartSec=10
MemoryMax=2G

[Install]
WantedBy=default.target
EOF

loginctl enable-linger "$USER" >/dev/null 2>&1 || true
systemctl --user daemon-reload
systemctl --user enable apex-scheduler.service apex-api.service
systemctl --user restart apex-scheduler.service apex-api.service
echo "Installed and restarted apex-scheduler.service and apex-api.service (bind=$API_HOST:$API_PORT)"
systemctl --user --no-pager status apex-scheduler.service apex-api.service || true
