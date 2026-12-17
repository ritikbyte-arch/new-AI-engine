"""Verification of the short-lived delegated token that HIS mints for each request."""

from dataclasses import dataclass

import jwt

from app.core.settings import Settings


class InvalidToken(Exception):
    pass


@dataclass(frozen=True)
class Identity:
    token: str
    user_id: int
    hosp_id: int
    branch_id: int
    role_id: int
    permission_version: str
    capabilities: frozenset[str]
    conversation_id: str

    @property
    def scope_key(self) -> str:
        # permission_version is part of the key: a rights change drops cached state
        return (
            f"{self.hosp_id}:{self.branch_id}:{self.role_id}:{self.permission_version}:"
            f"{self.user_id}:{self.conversation_id}"
        )


def verify_token(token: str, settings: Settings, public_key: str | None = None) -> Identity:
    try:
        key = public_key or settings.delegation_public_key_file.read_text()
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=settings.delegation_audience,
            issuer=settings.delegation_issuer,
            options={"require": ["exp", "aud", "iss"]},
        )
        return Identity(
            token=token,
            user_id=int(claims["userId"]),
            hosp_id=int(claims["hospId"]),
            branch_id=int(claims["branchId"]),
            role_id=int(claims["roleId"]),
            permission_version=str(claims["permissionVersion"]),
            capabilities=frozenset(str(claims.get("caps", "")).split()),
            conversation_id=str(claims.get("conversationId", "default")),
        )
    except (jwt.PyJWTError, OSError, KeyError, ValueError) as exc:
        raise InvalidToken(type(exc).__name__) from exc
