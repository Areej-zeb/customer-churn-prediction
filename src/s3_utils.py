"""S3 helpers for pushing the processed datasets up for SageMaker.

Kept separate from the preprocessing logic so the local pipeline runs to
completion whether or not AWS credentials are currently valid.
"""

from __future__ import annotations

from pathlib import Path

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

from . import config as C

# Files produced by Phase 3 and the S3 sub-prefix each belongs under.
UPLOAD_MANIFEST = {
    "train.csv": "train",
    "validation.csv": "validation",
    "test.csv": "test",
    "batch_input.csv": "batch",
    "test_labels.csv": "batch",
    "feature_names.json": "metadata",
}


def _session(region: str | None = None, profile: str | None = None) -> boto3.Session:
    """Build a session, honouring an explicit profile when one is given."""
    if profile:
        return boto3.Session(profile_name=profile, region_name=region)
    return boto3.Session(region_name=region)


def credentials_ok(
    region: str | None = None, profile: str | None = None
) -> tuple[bool, str]:
    """Return (ok, message). Never raises - callers use this to decide whether
    to attempt an upload or skip cleanly."""
    try:
        sts = _session(region, profile).client("sts")
        ident = sts.get_caller_identity()
        return True, f"account {ident['Account']} as {ident['Arn'].split('/')[-1]}"
    except NoCredentialsError:
        return False, "no credentials configured"
    except ClientError as exc:
        return False, exc.response["Error"].get("Code", str(exc))
    except Exception as exc:  # noqa: BLE001 - surface anything else as a skip
        return False, str(exc)


def ensure_bucket(bucket: str, region: str, profile: str | None = None) -> list[str]:
    """Create the bucket if absent and lock down public access.

    Returns a list of status lines. Block Public Access is applied explicitly
    rather than relying on the account default - this bucket holds customer
    records and must never be world-readable.
    """
    s3 = _session(region, profile).client("s3")
    steps = []

    try:
        s3.head_bucket(Bucket=bucket)
        steps.append(f"bucket s3://{bucket} already exists")
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code not in ("404", "NoSuchBucket", "403"):
            raise
        kwargs = {"Bucket": bucket}
        # us-east-1 is the default location and rejects an explicit constraint.
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
        steps.append(f"created bucket s3://{bucket} in {region}")

    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    steps.append("public access blocked (all four settings)")

    s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [
                {
                    "ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"},
                    "BucketKeyEnabled": True,
                }
            ]
        },
    )
    steps.append("default encryption enabled (SSE-S3/AES256)")

    return steps


def upload_processed(
    bucket: str, prefix: str, region: str, profile: str | None = None
) -> list[str]:
    """Upload the Phase 3 outputs. Returns the list of S3 URIs written."""
    s3 = _session(region, profile).client("s3")
    uris = []

    for filename, subfolder in UPLOAD_MANIFEST.items():
        local = Path(C.DATA_PROCESSED) / filename
        if not local.exists():
            continue
        key = f"{prefix.rstrip('/')}/{subfolder}/{filename}"
        s3.upload_file(str(local), bucket, key)
        uris.append(f"s3://{bucket}/{key}")

    return uris
