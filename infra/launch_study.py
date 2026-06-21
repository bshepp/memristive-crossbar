#!/usr/bin/env python3
"""Launch one AWS spot instance to run the coupled-column non-ideality ablation (both rules, full
8-axis sweep + leave-one-out). Ported + adapted from 05-chemical-reaction-network/infra/launch_study.py
(house AWS pattern); reuses the siblings' shared resources (bucket/IAM/SG/key) by user authorization.

Usage:
    python infra/launch_study.py --upload      # sync runtime modules to S3
    python infra/launch_study.py --dry-run     # show planned launch, do nothing
    python infra/launch_study.py               # spot launch (default)
    python infra/launch_study.py --on-demand
"""
import argparse
import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "userdata.sh")

AMI = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
KEY_NAME = "3body-compute2"
SECURITY_GROUP = "sg-01db2d9932427a00a"
IAM_PROFILE = "3body-profile"
INSTANCE_TYPE = "c6i.8xlarge"             # 32 vCPU compute-optimized; CPU-bound numpy/scipy
JOB_NAME = "memristive-crossbar-coupled-column-ablation"
BUCKET = "3body-compute-290318"
PREFIX = "memristive-crossbar"

# Runtime modules the study imports (uploaded flat to s3://BUCKET/PREFIX/code/). This is the full
# import closure of coupled_ablation.py -- verified by tests/test_infra.py::test_modules_cover_import_closure.
MODULES = ["coupled_ablation.py", "coupled.py", "ablation.py", "manhattan.py", "ceilings.py",
           "crossbar.py", "solver.py", "jacobian.py", "memristor.py", "task.py", "periphery.py"]


def upload_code():
    for m in MODULES:
        src = os.path.join(ROOT, m)
        dst = f"s3://{BUCKET}/{PREFIX}/code/{m}"
        print(f"upload {m} -> {dst}")
        subprocess.run(["aws", "s3", "cp", src, dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="sync runtime modules to S3, then exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-demand", action="store_true", help="on-demand instead of spot")
    args = ap.parse_args()

    if args.upload:
        upload_code()
        return

    with open(TEMPLATE, "r", encoding="utf-8") as f:
        userdata = f.read()
    ud_b64 = base64.b64encode(userdata.encode("utf-8")).decode("ascii")

    cmd = [
        "aws", "ec2", "run-instances",
        "--image-id", AMI,
        "--instance-type", INSTANCE_TYPE,
        "--key-name", KEY_NAME,
        "--security-group-ids", SECURITY_GROUP,
        "--iam-instance-profile", f"Name={IAM_PROFILE}",
        "--user-data", ud_b64,
        "--tag-specifications",
        f"ResourceType=instance,Tags=[{{Key=Name,Value={JOB_NAME}}}]",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if not args.on_demand:
        cmd.extend(["--instance-market-options", json.dumps({
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate"},
        })])

    if args.dry_run:
        market = "on-demand" if args.on_demand else "SPOT"
        print(f"[DRY RUN] would launch {INSTANCE_TYPE} ({market}) for {JOB_NAME}")
        print(f"  userdata = {len(userdata)} bytes; results -> s3://{BUCKET}/{PREFIX}/out/")
        return

    market = "on-demand" if args.on_demand else "SPOT"
    print(f"Launching {INSTANCE_TYPE} ({market}) for {JOB_NAME}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: {res.stderr.strip()}")
        raise SystemExit(1)
    iid = res.stdout.strip()
    print(f"Instance: {iid}")
    print(f"Watch:  aws ec2 describe-instances --instance-ids {iid} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text")
    print(f"Result: aws s3 ls s3://{BUCKET}/{PREFIX}/out/")


if __name__ == "__main__":
    main()
