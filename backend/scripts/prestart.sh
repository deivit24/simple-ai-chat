#!/usr/bin/env sh
# Runs once before the API starts (see the `prestart` service in compose files).
set -e

echo "Applying database migrations..."
alembic upgrade head

# Self-hosted S3 (MinIO): make sure the bucket exists. On AWS, create it with your IaC.
if [ -n "$S3_ENDPOINT_URL" ]; then
    python -m app.cli ensure-bucket
fi

if [ "$ENVIRONMENT" = "local" ]; then
    echo "Seeding demo data..."
    python -m app.cli seed
fi
