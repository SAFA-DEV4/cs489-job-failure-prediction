#!/bin/bash
# EC2 user data for the API instances (Launch Template used by the Auto Scaling group).
set -euxo pipefail
exec > >(tee /var/log/cs489-api-setup.log) 2>&1

BUCKET=cs489-job-failure-2026
REGION=eu-north-1

dnf install -y python3-pip
mkdir -p /opt/cs489 && cd /opt/cs489
aws s3 cp --recursive "s3://$BUCKET/code/" /opt/cs489/ --region "$REGION"
pip3 install -r requirements.txt

cat > /etc/systemd/system/cs489-api.service <<UNIT
[Unit]
Description=CS489 prediction API
After=network-online.target
[Service]
WorkingDirectory=/opt/cs489/api
Environment=BUCKET=$BUCKET
Environment=AWS_REGION=$REGION
ExecStart=/usr/local/bin/gunicorn -w 2 -b 0.0.0.0:8080 --access-logfile /var/log/cs489-api.log app:app
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now cs489-api
