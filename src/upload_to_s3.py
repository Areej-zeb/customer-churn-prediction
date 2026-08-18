"""Upload the Phase 3 processed datasets to S3.

Run from the project root once AWS credentials are valid:

    python -m src.upload_to_s3 --bucket my-churn-bucket --region us-east-1

Add --create-bucket if the bucket does not exist yet.
"""

from __future__ import annotations

import argparse
import sys

from . import config as C
from . import s3_utils


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True, help="Target S3 bucket name")
    parser.add_argument("--region", default="us-east-1", help="AWS region")
    parser.add_argument("--prefix", default="churn", help="Key prefix inside the bucket")
    parser.add_argument("--profile", default=None, help="AWS profile name (e.g. sandbox)")
    parser.add_argument(
        "--create-bucket",
        action="store_true",
        help="Create the bucket if it does not already exist",
    )
    args = parser.parse_args()

    ok, detail = s3_utils.credentials_ok(args.region, args.profile)
    if not ok:
        print(f"ERROR: AWS credentials unavailable ({detail}).", file=sys.stderr)
        if args.profile:
            print(f"Try: aws sso login --profile {args.profile}", file=sys.stderr)
        else:
            print("Refresh your credentials and try again.", file=sys.stderr)
        return 1
    print(f"Authenticated: {detail}")

    missing = [
        name
        for name in s3_utils.UPLOAD_MANIFEST
        if not (C.DATA_PROCESSED / name).exists()
    ]
    if missing:
        print(f"ERROR: missing local files: {missing}", file=sys.stderr)
        print("Run notebooks/02_feature_engineering.ipynb first.", file=sys.stderr)
        return 1

    if args.create_bucket:
        for step in s3_utils.ensure_bucket(args.bucket, args.region, args.profile):
            print(f"  {step}")

    uris = s3_utils.upload_processed(
        args.bucket, args.prefix, args.region, args.profile
    )
    for uri in uris:
        print(f"  uploaded -> {uri}")

    print(f"\nDone. {len(uris)} objects written to s3://{args.bucket}/{args.prefix}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
