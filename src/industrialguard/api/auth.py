"""Authentication-ready principal boundary; no authenticator is bundled yet."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Request


@dataclass(frozen=True, slots=True)
class Principal:
    subject: str


def get_current_principal(request: Request) -> Principal | None:
    """Read a principal established by trusted upstream middleware.

    Local development remains unauthenticated by default. When authentication
    is enabled, an upstream authenticator must populate ``request.state.principal``;
    this dependency never invents identities or accepts credentials itself.
    """
    if not request.app.state.settings.authentication_enabled:
        return None
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        raise HTTPException(
            status_code=401,
            detail="Authentication is required but no trusted identity is available",
        )
    return principal
