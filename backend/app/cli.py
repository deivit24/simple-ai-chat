"""Management commands.

python -m app.cli create-superuser --username admin --password secret [--email a@b.c]
python -m app.cli seed
python -m app.cli ensure-bucket
python -m app.cli reembed [--prepare] --model text-embedding-3-large --dimensions 1536
python -m app.cli reindex --workspace <id>
"""

import argparse
import asyncio
import sys
import time
import uuid

from botocore.exceptions import BotoCoreError, ClientError

from app.core.config import settings
from app.core.db import standalone_session
from app.core.storage import ensure_bucket
from app.wiring import create_superuser, seed_database


async def _create_superuser(username: str, email: str, password: str) -> None:
    async with standalone_session() as session:
        user, created = await create_superuser(session, username, email, password)
    verb = "Created" if created else "Updated existing user as"
    print(f"{verb} superuser '{user.username}' <{user.email}>")


async def _seed() -> None:
    async with standalone_session() as session:
        await seed_database(session)
    print("Database seeded.")


def _ensure_bucket(attempts: int = 30) -> None:
    for attempt in range(1, attempts + 1):
        try:
            ensure_bucket()
            print(f"Bucket '{settings.S3_BUCKET}' is ready.")
            return
        except (BotoCoreError, ClientError) as exc:
            if attempt == attempts:
                raise
            print(f"Waiting for object storage ({exc.__class__.__name__})...")
            time.sleep(1)


def _reembed(model: str, dimensions: int, prepare: bool) -> None:
    # Imported here: it loads LiteLLM, which the other commands don't need.
    from app import reembed

    try:
        if prepare:
            path = asyncio.run(reembed.prepare(model, dimensions))
            if path is None:
                print(f"The embedding column already has {dimensions} dimensions.")
            else:
                print(f"Wrote {path.relative_to(reembed.BACKEND_DIR)}. Review and commit it.")
            return
        task_id = asyncio.run(reembed.start(model, dimensions))
    except (reembed.ReembedError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"Re-embedding every stale document with {model} (task {task_id}).")
    print("Documents leave search while they are queued and come back as they finish.")


def _reindex(workspace_id: str) -> None:
    from app import reembed

    try:
        parsed = uuid.UUID(workspace_id)
    except ValueError:
        sys.exit(f"Not a workspace id: {workspace_id}")
    task_id = reembed.reindex(parsed)
    print(f"Reindexing the ready and failed documents of workspace {parsed} (task {task_id}).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    su = sub.add_parser("create-superuser", help="Create (or promote) a superuser")
    su.add_argument("--username", required=True)
    su.add_argument("--password", required=True)
    su.add_argument("--email", default=None)

    sub.add_parser("seed", help="Insert demo data (local environment only)")
    sub.add_parser("ensure-bucket", help="Create the S3 bucket if it is missing")

    re_ = sub.add_parser("reembed", help="Switch the embedding model and re-embed every document")
    re_.add_argument("--model", required=True, help="the new LLM_EMBEDDING_MODEL")
    re_.add_argument("--dimensions", type=int, required=True, help="its vector size")
    re_.add_argument(
        "--prepare",
        action="store_true",
        help="only write the migration that resizes the vector column, if the size changes",
    )

    ri = sub.add_parser("reindex", help="Chunk and embed a workspace's documents again")
    ri.add_argument("--workspace", required=True, help="the workspace id")

    args = parser.parse_args(argv)
    if args.command == "create-superuser":
        if len(args.password) < 8:
            sys.exit("Password must be at least 8 characters.")
        email = args.email or f"{args.username}@example.com"
        asyncio.run(_create_superuser(args.username, email, args.password))
    elif args.command == "seed":
        if settings.ENVIRONMENT != "local":
            sys.exit("Refusing to seed outside the local environment.")
        asyncio.run(_seed())
    elif args.command == "ensure-bucket":
        _ensure_bucket()
    elif args.command == "reembed":
        _reembed(args.model, args.dimensions, args.prepare)
    elif args.command == "reindex":
        _reindex(args.workspace)


if __name__ == "__main__":
    main()
