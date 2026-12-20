#!/usr/bin/env sh
# Production web server. Migrations run in the separate `prestart` service.
set -e
exec uvicorn app.main:app \
    --host 0.0.0.0 --port 8000 \
    --workers "${WEB_CONCURRENCY:-4}" \
    --proxy-headers --forwarded-allow-ips="*"
