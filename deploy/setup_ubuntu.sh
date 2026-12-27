#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_NAME="$(whoami)"

echo "==> Installing system dependencies..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip

echo "==> Creating Python virtual environment in $APP_DIR/.venv..."
cd "$APP_DIR"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

if [ ! -f "$APP_DIR/.env" ]; then
  echo "WARNING: $APP_DIR/.env not found! Copy .env.example to .env and add your keys before starting."
fi

SERVICE_FILE="/etc/systemd/system/linkedin-job-hunter.service"
echo "==> Installing systemd service ($SERVICE_FILE)..."
sudo tee "$SERVICE_FILE" > /dev/null <<EOF
[Unit]
Description=LinkedIn Data Analyst Job Hunter AI Agent
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${USER_NAME}
WorkingDirectory=${APP_DIR}
ExecStart=${APP_DIR}/.venv/bin/python main.py watch
Restart=always
RestartSec=15
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable linkedin-job-hunter
sudo systemctl restart linkedin-job-hunter

echo "==> Done! Checking service status:"
sudo systemctl status linkedin-job-hunter --no-pager
echo ""
echo "View live logs anytime with: sudo journalctl -u linkedin-job-hunter -f"
