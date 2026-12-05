import base64
import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models import AnnotationUser

ROLES = {"ADMIN", "ANNOTATOR", "ARBITRATOR", "VIEWER"}
PBKDF2_ITERATIONS = 310_000


@dataclass(frozen=True, slots=True)
class Actor:
    username: str
    display_name: str
    role: str


def hash_password(password: str) -> str:
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt, expected = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            int(iterations),
        )
        return hmac.compare_digest(actual.hex(), expected)
    except (ValueError, TypeError):
        return False


def user_dict(user: AnnotationUser) -> dict[str, Any]:
    return {
        "username": user.username,
        "display_name": user.display_name,
        "role": user.role,
        "active": user.active,
        "created_at": user.created_at.isoformat(),
    }


class AuthService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        secret = settings.auth_secret_key.get_secret_value()
        if settings.auth_enabled and len(secret.encode("utf-8")) < 32:
            raise ValueError("Set AUTH_SECRET_KEY to at least 32 random bytes before enabling authentication")
        self._sessions = sessions
        self._secret = secret.encode("utf-8") if secret else secrets.token_bytes(32)
        self._expire_minutes = settings.auth_token_expire_minutes

    async def create_user(
        self,
        *,
        username: str,
        display_name: str,
        password: str,
        role: str,
    ) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{2,100}", username):
            raise ValueError("Username must use 2-100 letters, digits, dots, dashes or underscores")
        if role not in ROLES:
            raise ValueError(f"Role must be one of {sorted(ROLES)}")
        if not display_name.strip():
            raise ValueError("Display name is required")
        password_hash = hash_password(password)
        async with self._sessions() as session:
            existing = await session.scalar(
                select(AnnotationUser).where(AnnotationUser.username == username)
            )
            if existing is not None:
                raise ValueError(f"User already exists: {username}")
            user = AnnotationUser(
                username=username,
                display_name=display_name.strip(),
                password_hash=password_hash,
                role=role,
                active=True,
            )
            session.add(user)
            await session.commit()
            return user_dict(user)

    async def list_users(self) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            rows = await session.scalars(select(AnnotationUser).order_by(AnnotationUser.id))
            return [user_dict(user) for user in rows]

    def _signature(self, payload: bytes) -> str:
        digest = hmac.new(self._secret, payload, hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    async def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        async with self._sessions() as session:
            user = await session.scalar(
                select(AnnotationUser).where(AnnotationUser.username == username)
            )
            if user is None or not user.active or not verify_password(password, user.password_hash):
                return None
            expires_at = datetime.now(UTC) + timedelta(minutes=self._expire_minutes)
            payload = json.dumps(
                {
                    "sub": user.username,
                    "exp": int(expires_at.timestamp()),
                    "nonce": secrets.token_urlsafe(12),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            encoded_payload = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
            token = f"{encoded_payload}.{self._signature(encoded_payload.encode('ascii'))}"
            return {
                "access_token": token,
                "token_type": "bearer",
                "expires_at": expires_at.isoformat(),
                "user": user_dict(user),
            }

    async def verify_token(self, token: str) -> Actor:
        try:
            encoded_payload, supplied_signature = token.split(".")
            expected_signature = self._signature(encoded_payload.encode("ascii"))
            if not hmac.compare_digest(supplied_signature, expected_signature):
                raise ValueError("Invalid token signature")
            padding = "=" * (-len(encoded_payload) % 4)
            payload = json.loads(
                base64.urlsafe_b64decode(encoded_payload + padding).decode("utf-8")
            )
            if int(payload["exp"]) <= int(datetime.now(UTC).timestamp()):
                raise ValueError("Token has expired")
            username = payload["sub"]
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PermissionError("Invalid or expired access token") from exc
        async with self._sessions() as session:
            user = await session.scalar(
                select(AnnotationUser).where(AnnotationUser.username == username)
            )
            if user is None or not user.active:
                raise PermissionError("User is inactive or no longer exists")
            return Actor(
                username=user.username,
                display_name=user.display_name,
                role=user.role,
            )
