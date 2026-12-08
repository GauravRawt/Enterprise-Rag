"""Authentication service: PBKDF2-SHA256 password hashing, JWT issuance/verification, and demo seeding."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

import jwt
from jwt import InvalidTokenError

from app.config import Settings
from app.db.models import Tenant, User, UserRole
from app.db.repositories import TenantRepository, UserRepository
from app.services.audit_service import AuditService

_PBKDF2_ITERATIONS = 260_000


class AuthError(Exception):
    """Base authentication error."""


class DuplicateEmailError(AuthError):
    """Raised when registering an email that already exists."""


class InvalidCredentialsError(AuthError):
    """Raised when login credentials are invalid."""


class TokenValidationError(AuthError):
    """Raised when a JWT access token is invalid or expired."""


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a PBKDF2-HMAC-SHA256 password hash."""
    try:
        algo, iter_str, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(computed, expected)
    except Exception:
        return False


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or f"tenant-{uuid.uuid4().hex[:6]}"


class AuthService:
    """Handles user registration, login, JWT tokens, tenant onboarding, and demo seeding."""

    def __init__(
        self,
        settings: Settings,
        tenant_repo: TenantRepository,
        user_repo: UserRepository,
        audit_service: AuditService,
    ):
        self.settings = settings
        self.tenant_repo = tenant_repo
        self.user_repo = user_repo
        self.audit = audit_service

    def create_access_token(self, user: User) -> Tuple[str, int]:
        now = datetime.now(timezone.utc)
        expires_delta = timedelta(minutes=self.settings.jwt_access_token_expire_minutes)
        exp = now + expires_delta
        payload: Dict[str, Any] = {
            "sub": user.id,
            "tenant_id": user.tenant_id,
            "email": user.email,
            "role": user.role.value,
            "jti": uuid.uuid4().hex,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        token = jwt.encode(
            payload,
            self.settings.jwt_secret_key,
            algorithm=self.settings.jwt_algorithm,
        )
        return token, int(expires_delta.total_seconds())

    def decode_access_token(self, token: str) -> Dict[str, Any]:
        try:
            payload = jwt.decode(
                token,
                self.settings.jwt_secret_key,
                algorithms=[self.settings.jwt_algorithm],
            )
            if not payload.get("sub") or not payload.get("tenant_id"):
                raise TokenValidationError("Token missing required subject or tenant claims.")
            return payload
        except InvalidTokenError as exc:
            raise TokenValidationError(f"Invalid or expired token: {exc}") from exc

    def register(
        self,
        *,
        email: str,
        password: str,
        full_name: str,
        tenant_slug: Optional[str] = None,
        tenant_name: Optional[str] = None,
        role: Optional[UserRole] = None,
        ip_address: Optional[str] = None,
    ) -> Tuple[User, Tenant, str, int]:
        """
        Register a new user.
        - If `tenant_slug` matches an existing workspace, joins that workspace (defaults to `viewer`
          unless an explicit role is provided).
        - If `tenant_slug` is new or omitted (with `tenant_name`), creates a new isolated tenant
          and assigns the founding user as `admin`.
        """
        existing = self.user_repo.get_by_email(email)
        if existing is not None:
            raise DuplicateEmailError(f"Email '{email}' is already registered.")

        created_new_tenant = False
        if tenant_slug:
            normalized_slug = slugify(tenant_slug)
            tenant = self.tenant_repo.get_by_slug(normalized_slug)
            if tenant is None:
                tenant = self.tenant_repo.create(
                    name=tenant_name or tenant_slug,
                    slug=normalized_slug,
                )
                created_new_tenant = True
        else:
            default_tenant = self.tenant_repo.get_by_slug(self.settings.demo_tenant_slug)
            if tenant_name:
                base_slug = slugify(tenant_name)
                unique_slug = base_slug
                if self.tenant_repo.get_by_slug(unique_slug) is not None:
                    unique_slug = f"{base_slug}-{uuid.uuid4().hex[:6]}"
                tenant = self.tenant_repo.create(name=tenant_name, slug=unique_slug)
                created_new_tenant = True
            elif default_tenant is not None:
                tenant = default_tenant
            else:
                tenant = self.tenant_repo.create(
                    name=self.settings.demo_tenant_name,
                    slug=self.settings.demo_tenant_slug,
                )
                created_new_tenant = True

        assigned_role = role or (UserRole.ADMIN if created_new_tenant else UserRole.VIEWER)
        user = self.user_repo.create(
            tenant_id=tenant.id,
            email=email,
            full_name=full_name,
            role=assigned_role,
            password_hash=hash_password(password),
        )
        token, expires_in = self.create_access_token(user)

        self.audit.record(
            "auth.register",
            tenant_id=tenant.id,
            user_id=user.id,
            resource_type="user",
            resource_id=user.id,
            status="success",
            ip_address=ip_address,
            details={
                "email": user.email,
                "role": user.role.value,
                "created_tenant": created_new_tenant,
            },
        )
        return user, tenant, token, expires_in

    def login(
        self,
        *,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
    ) -> Tuple[User, Tenant, str, int]:
        user = self.user_repo.get_by_email(email)
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            self.audit.record(
                "auth.login_failed",
                tenant_id=user.tenant_id if user else None,
                user_id=user.id if user else None,
                resource_type="user",
                status="failure",
                ip_address=ip_address,
                details={"email": email.lower()},
            )
            raise InvalidCredentialsError("Invalid email or password.")

        tenant = self.tenant_repo.get_by_id(user.tenant_id)
        if tenant is None or not tenant.is_active:
            raise InvalidCredentialsError("Workspace is inactive or unavailable.")

        token, expires_in = self.create_access_token(user)
        self.audit.record(
            "auth.login",
            tenant_id=user.tenant_id,
            user_id=user.id,
            resource_type="user",
            resource_id=user.id,
            status="success",
            ip_address=ip_address,
            details={"email": user.email, "role": user.role.value},
        )
        return user, tenant, token, expires_in

    def seed_demo_workspace(self) -> Dict[str, Any]:
        """Idempotently seed the default demo workspace and admin/dev/viewer users."""
        tenant = self.tenant_repo.get_by_slug(self.settings.demo_tenant_slug)
        if tenant is None:
            tenant = self.tenant_repo.create(
                name=self.settings.demo_tenant_name,
                slug=self.settings.demo_tenant_slug,
                tenant_id="ten_default",
            )

        demo_accounts = [
            (
                self.settings.demo_admin_email,
                self.settings.demo_admin_password,
                "Demo Admin",
                UserRole.ADMIN,
            ),
            ("dev@codesense.dev", "dev12345", "Demo Developer", UserRole.DEVELOPER),
            ("viewer@codesense.dev", "viewer123", "Demo Viewer", UserRole.VIEWER),
        ]

        seeded_emails = []
        for email, password, full_name, role in demo_accounts:
            if self.user_repo.get_by_email(email) is None:
                self.user_repo.create(
                    tenant_id=tenant.id,
                    email=email,
                    full_name=full_name,
                    role=role,
                    password_hash=hash_password(password),
                )
                seeded_emails.append(email)

        return {"tenant_id": tenant.id, "slug": tenant.slug, "seeded_users": seeded_emails}
