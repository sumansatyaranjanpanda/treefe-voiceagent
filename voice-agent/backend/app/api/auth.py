"""
Authentication and JWT routing.

Provides endpoints for user registration, login, and token refresh.
Also provides the `get_current_user` dependency for securing other routes.
"""

from datetime import datetime, timedelta, timezone
from typing import Annotated

import bcrypt
from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.postgres import User, get_db
from app.exceptions import AuthError
from app.logger import get_logger
from app.models.user import TokenPair, UserCreate, UserLogin, UserOut

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

# OAuth2 scheme for Swagger UI (points to login endpoint)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# bcrypt enforces a 72-byte secret limit; truncate defensively for long inputs.
_BCRYPT_MAX_BYTES = 72


def _to_bcrypt_secret(password: str) -> bytes:
    """Encode and truncate password to the bcrypt 72-byte limit."""
    return password.encode("utf-8")[:_BCRYPT_MAX_BYTES]


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain password against its bcrypt hash."""
    return bcrypt.checkpw(
        _to_bcrypt_secret(plain_password),
        hashed_password.encode("utf-8"),
    )


def get_password_hash(password: str) -> str:
    """Generate a bcrypt hash for a password."""
    return bcrypt.hashpw(_to_bcrypt_secret(password), bcrypt.gensalt()).decode("utf-8")


def create_access_token(user_id: str) -> str:
    """Create a short-lived access JWT."""
    settings = get_settings()
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)
    
    to_encode = {
        "sub": user_id,
        "type": "access",
        "exp": expire,
    }
    
    return jwt.encode(to_encode, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_refresh_token(user_id: str) -> str:
    """Create a long-lived refresh JWT."""
    settings = get_settings()
    expire = datetime.now(timezone.utc) + timedelta(days=settings.refresh_token_expire_days)
    
    to_encode = {
        "sub": user_id,
        "type": "refresh",
        "exp": expire,
    }
    
    return jwt.encode(to_encode, settings.jwt_secret, algorithm=settings.jwt_algorithm)


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)]
) -> UserOut:
    """
    FastAPI Dependency to get the current authenticated user.
    
    Validates the JWT access token and ensures the user exists.
    Raises AuthError if invalid.
    """
    settings = get_settings()
    
    try:
        # Decode JWT
        payload = jwt.decode(
            token, 
            settings.jwt_secret, 
            algorithms=[settings.jwt_algorithm]
        )
        
        user_id: str | None = payload.get("sub")
        token_type: str | None = payload.get("type")
        
        if user_id is None or token_type != "access":
            raise AuthError(message="Invalid token payload", code="AUTH_INVALID_TOKEN")
            
    except JWTError as exc:
        logger.warning("invalid_token_attempt", error=str(exc))
        raise AuthError(message="Could not validate credentials", code="AUTH_INVALID_TOKEN")

    # Verify user exists in database
    async with get_db() as db:
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if user is None:
            raise AuthError(message="User not found", code="AUTH_USER_NOT_FOUND")
            
        return UserOut.model_validate(user)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/register", response_model=TokenPair, status_code=status.HTTP_201_CREATED)
async def register(user_data: UserCreate) -> dict:
    """Register a new user and return a token pair."""
    settings = get_settings()
    
    async with get_db() as db:
        # Check if email exists
        result = await db.execute(select(User).where(User.email == user_data.email))
        if result.scalar_one_or_none():
            logger.warning("registration_failed_email_exists", email=user_data.email)
            raise AuthError(message="Email already registered", code="AUTH_EMAIL_EXISTS")
            
        # Create user
        hashed_pw = get_password_hash(user_data.password)
        new_user = User(email=user_data.email, hashed_pw=hashed_pw)
        
        db.add(new_user)
        await db.commit()
        await db.refresh(new_user)
        
        logger.info("user_registered", user_id=new_user.id)
        
        # Generate tokens
        access_token = create_access_token(new_user.id)
        refresh_token = create_refresh_token(new_user.id)
        
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": settings.access_token_expire_minutes * 60
        }


@router.post("/login", response_model=TokenPair)
async def login(credentials: UserLogin) -> dict:
    """Authenticate a user and return a token pair."""
    settings = get_settings()
    
    async with get_db() as db:
        result = await db.execute(select(User).where(User.email == credentials.email))
        user = result.scalar_one_or_none()
        
        if not user or not verify_password(credentials.password, user.hashed_pw):
            logger.warning("login_failed_bad_credentials", email=credentials.email)
            raise AuthError(message="Incorrect email or password", code="AUTH_BAD_CREDENTIALS")
            
        logger.info("user_logged_in", user_id=user.id)
        
        # Generate tokens
        access_token = create_access_token(user.id)
        refresh_token = create_refresh_token(user.id)
        
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in": settings.access_token_expire_minutes * 60
        }


@router.post("/refresh", response_model=TokenPair)
async def refresh_token(refresh_token: str) -> dict:
    """Exchange a valid refresh token for a new token pair."""
    settings = get_settings()
    
    try:
        # Decode refresh token
        payload = jwt.decode(
            refresh_token, 
            settings.jwt_secret, 
            algorithms=[settings.jwt_algorithm]
        )
        
        user_id: str | None = payload.get("sub")
        token_type: str | None = payload.get("type")
        
        if user_id is None or token_type != "refresh":
            raise AuthError(message="Invalid refresh token", code="AUTH_INVALID_TOKEN")
            
    except JWTError as exc:
        logger.warning("refresh_failed_invalid_token", error=str(exc))
        raise AuthError(message="Could not validate credentials", code="AUTH_INVALID_TOKEN")

    # Verify user still exists
    async with get_db() as db:
        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        
        if user is None:
            raise AuthError(message="User not found", code="AUTH_USER_NOT_FOUND")
            
        logger.info("token_refreshed", user_id=user.id)
        
        # Generate new tokens
        new_access_token = create_access_token(user.id)
        new_refresh_token = create_refresh_token(user.id)
        
        return {
            "access_token": new_access_token,
            "refresh_token": new_refresh_token,
            "token_type": "bearer",
            "expires_in": settings.access_token_expire_minutes * 60
        }


@router.get("/me", response_model=UserOut)
async def get_me(current_user: Annotated[UserOut, Depends(get_current_user)]) -> UserOut:
    """Return the current authenticated user's profile."""
    return current_user
