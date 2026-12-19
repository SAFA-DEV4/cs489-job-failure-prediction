# Early Prediction of Job Failures in Large-Scale Cloud Clusters (CS489 – Phase 2)

Jobs that eventually fail keep consuming CPU and memory while they run. This project predicts, **while a job is still
running**, whether it will end in `FAIL`, using its submission attributes and one early 5‑minute resource‑usage window
from the **Google Cluster Trace 2019**. It then estimates the **net compute hours saved** if predicted failures were
stopped early. Everything runs on **AWS** (region `eu-north-1`).

![Architecture](docs/cs489_architecture.png)

## Results (test set, time-ordered split, run on EC2)

| Approach | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | Net CPU-h saved* | Healthy tasks stopped |
|---|---|---|---|---|---|---|---|---|
| Baseline: Logistic Regression, submission features | 0.50 | 0.750 | 0.740 | 0.745 | 0.848 | 0.793 | 121.2 (35.7 %) | 403 |
| Baseline + cost-aware threshold | 0.70 | 0.863 | 0.614 | 0.717 | 0.848 | 0.793 | 191.4 (56.4 %) | 159 |
| **Proposed: Random Forest, submission + early usage** | 0.50 | 0.769 | **0.885** | **0.823** | **0.922** | **0.879** | 168.8 (49.8 %) | 433 |
| **Proposed + cost-aware threshold** | 0.85 | **0.991** | 0.450 | 0.619 | 0.922 | 0.879 | 171.6 (50.6 %) | **7** |

\* normalized CPU-hours (Google CPU units); the percentage is of all compute that failing jobs would still use after
the decision point (339.2 NCU-h). Predictions and stop decisions are made per task (a job consists of one or more tasks). A random row split (the protocol used by most prior work) gives F1 = 0.979 and
ROC-AUC = 0.999 for the same model – an optimistic result caused by jobs appearing in both train and test sets.

Full outputs: [`results/`](results) (`comparison_table.csv`, `summary.json`, figures).

## Repository layout

```
src/features.py           cleaning, feature engineering, temporal job-grouped split
src/train.py              baseline vs proposed, threshold policies, savings, figures; reads/writes S3
api/app.py                Flask prediction API served by the Auto Scaling group behind the ALB
scripts/user_data_train.sh  EC2 user data for the training instance
scripts/user_data_api.sh    EC2 user data used by the launch template (API instances)
scripts/load_test.py      load generator used from AWS CloudShell to show scaling
infra/iam_policy_ec2.json least-privilege policy attached to the EC2 role
docs/                     architecture diagram (PNG + editable draw.io)
results/                  outputs produced by the EC2 run (copied from S3)
```

## Dataset

Google 2019 Cluster sample (Kaggle, `derrickmwiti/google-2019-cluster-sample`, CC BY-NC-SA 4.0), file
`borg_traces_data.csv` (405,894 rows × 34 columns, 313 MB). Each row is one instance event joined with one 5‑minute
usage window. We keep `FAIL`/`FINISH` events whose usage window ends before the event (the job is still running at the
decision point): 75,860 events from 1,201 jobs, 32.4 % failures. Split by the day each job is first seen:
train < day 20 (59,625), validation days 20–24 (10,001), test ≥ day 25 (6,234). No job appears in two splits.

## AWS configuration (region eu-north-1)

All resources were created in the AWS console. No access keys are used anywhere: EC2 instances get credentials from the
instance profile.

1. **S3** – bucket `cs489-job-failure-2026`, Block Public Access on, versioning on, folders
   `raw/` (dataset), `processed/` (train/val/test CSVs), `results/` (model, tables, figures), `code/` (this repo).
   Upload `borg_traces_data.csv` to `raw/` and the folders `src/ api/ scripts/` plus `requirements.txt` to `code/`.
2. **IAM** – role `cs489-ec2-role` (trusted entity EC2) with the customer-managed policy
   `cs489-ec2-s3-least-privilege` ([infra/iam_policy_ec2.json](infra/iam_policy_ec2.json)) and
   `AmazonSSMManagedInstanceCore`. One IAM user per team member.
3. **VPC** – "VPC and more" wizard: `cs489-vpc` 10.0.0.0/16, 2 AZs, 2 public subnets (10.0.0.0/20, 10.0.16.0/20),
   2 private subnets (10.0.128.0/20, 10.0.144.0/20), internet gateway, 1 zonal NAT gateway in AZ a, S3 gateway endpoint.
   Public route tables send 0.0.0.0/0 to the internet gateway; private route tables send 0.0.0.0/0 to the NAT gateway
   and S3 prefixes to the gateway endpoint.
4. **Security groups** – `cs489-alb-sg`: HTTP 80 from 0.0.0.0/0. `cs489-app-sg`: TCP 8080 from `cs489-alb-sg` only.
   `cs489-train-sg`: no inbound rules. No SSH is open; administration uses Systems Manager Session Manager.
5. **Training EC2** – `cs489-trainer`, Amazon Linux 2023, `m7i-flex.large` (2 vCPU, 8 GiB; peak memory of the job is
   ≈0.7 GB, 8 GiB leaves room for larger samples), 20 GiB gp3, key pair `cs489-key` (not used for access), private
   subnet 1, `cs489-train-sg`, instance profile `cs489-ec2-role`, user data
   [scripts/user_data_train.sh](scripts/user_data_train.sh). Stop the instance when idle.
6. **API tier** – launch template `cs489-api-template` (AL2023, `t3.micro`, `cs489-app-sg`, `cs489-ec2-role`,
   user data [scripts/user_data_api.sh](scripts/user_data_api.sh)); target group `cs489-api-tg` (HTTP 8080,
   health check `/health`); internet-facing ALB `cs489-alb` in both public subnets (listener HTTP 80);
   Auto Scaling group `cs489-api-asg` in both private subnets, min 2 / desired 2 / max 4, ELB health checks,
   grace period 900 s, target tracking on average CPU (target 30 % during the test).
7. **CloudWatch** – log group `/cs489/training` (written by `train.py` via watchtower), custom namespace
   `CS489/JobFailure`, dashboard `cs489-dashboard`, alarm `cs489-unhealthy-api-instance`
   (UnHealthyHostCount ≥ 1 → SNS email) plus the target-tracking alarms.

## Re-running every result

**Training experiment on EC2** (writes `processed/` and `results/` to S3, logs to CloudWatch):

```bash
# from Session Manager on cs489-trainer (after a stop/start the user data does not run again)
cd /opt/cs489
sudo AWS_REGION=eu-north-1 python3 src/train.py --bucket cs489-job-failure-2026 \
     --region eu-north-1 --log-group /cs489/training
```

Takes ≈20 s after start-up. Seed 42, Python 3.9.25, pandas 2.2.3, numpy 2.0.2, scikit-learn 1.6.1 (pinned in
`requirements.txt`).

**API** – open `http://<ALB DNS name>/` (instance id and AZ), `/health`, or `/predict_sample?n=500`.
`POST /predict` accepts a JSON list of jobs with the feature names listed in `src/features.py`.

**Scaling test** – in AWS CloudShell:

```bash
python3 load_test.py http://<ALB DNS name> 25
```

Watch `cs489-api-asg` → Activity (scale-out 2 → 4) and the CloudWatch dashboard.

**Local run** (no AWS needed, same code path):

```bash
pip install -r requirements.txt
python3 src/train.py --local-csv borg_traces_data.csv --out-dir out
```

## Cost and clean-up

Ran on new-account Free Tier credits. The NAT gateway, ALB and API instances are billed per hour: after the
demonstration delete the Auto Scaling group, ALB, target group, NAT gateway and terminate `cs489-trainer`.
