from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.email import build_message, deliver


def invite_link(token: str) -> str:
    return f"{settings.FRONTEND_URL}/invite?token={token}"


@celery_app.task(name="workspaces.send_invite_email", autoretry_for=(OSError,), max_retries=5)
def send_invite_email(email: str, workspace_name: str, inviter: str, role: str, token: str) -> None:
    body = (
        f"Hi,\n\n"
        f'{inviter} invited you to the workspace "{workspace_name}" on '
        f"{settings.PROJECT_NAME}, as {role}.\n\n"
        f"Accept the invitation (sign up first with this email address if you have no "
        f"account):\n\n{invite_link(token)}\n\n"
        f"This link expires in {settings.WORKSPACE_INVITE_EXPIRE_DAYS} days."
    )
    subject = f"{inviter} invited you to {workspace_name}"
    deliver(build_message(email, subject, body))
