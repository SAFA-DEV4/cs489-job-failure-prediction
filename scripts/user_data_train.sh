#!/bin/bash
# EC2 user data for the TRAINING instance (Amazon Linux 2023).
# Installs dependencies, copies the code from S3 and runs the experiment.
# Credentials come from the instance profile (cs489-ec2-role) - no keys anywhere.
set -euxo pipefail
exec > >(tee /var/log/cs489-setup.log) 2>&1

BUCKET=cs489-job-failure-2026
REGION=eu-north-1

dnf install -y python3-pip
mkdir -p /opt/cs489 && cd /opt/cs489
aws s3 cp --recursive "s3://$BUCKET/code/" /opt/cs489/ --region "$REGION"
pip3 install -r requirements.txt

export AWS_REGION=$REGION
python3 src/train.py --bucket "$BUCKET" --region "$REGION" --log-group /cs489/training \
  2>&1 | tee /var/log/cs489-train.log
echo "TRAINING FINISHED at $(date -u)" >> /var/log/cs489-train.log
