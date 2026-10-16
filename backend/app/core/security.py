"""Security and authentication utilities.

ARCHITECTURAL / INTERVIEW NOTE:
The `X-API-Key` header authentication implemented here is a lightweight local demo gate.
In a production enterprise setting, authentication should use standard identity protocols
(OAuth 2.0 / OIDC, JWT tokens with asymmetric RSA/ECDSA signatures) paired with Role-Based
Access Control (RBAC) and audited session management.
"""

from typing import Optional
from fastapi import Header, HTTPException, status

from app.core.config import settings


def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")) -> bool:
    """Validate incoming request using shared X-API-Key header if configured.

    If `settings.API_KEY` is empty, unset, or None, authentication is DISABLED (open local demo).
    If `settings.API_KEY` is configured, the client must provide a matching `X-API-Key` header.

    Raises:
        HTTPException: 401 Unauthorized if API key is configured but missing or mismatched.
    """
    expected_key = settings.API_KEY
    if not expected_key or not expected_key.strip():
        # Authentication is disabled for local developer ergonomics
        return True

    if not x_api_key or x_api_key.strip() != expected_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return True
