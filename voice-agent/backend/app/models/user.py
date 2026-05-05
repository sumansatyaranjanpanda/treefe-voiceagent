"""
Pydantic models for User authentication and representation.
"""

from datetime import datetime
from pydantic import BaseModel, EmailStr, Field


class UserCreate(BaseModel):
    """Schema for registering a new user."""
    email: EmailStr = Field(..., description="User's email address")
    password: str = Field(..., min_length=8, description="Strong password (min 8 chars)")


class UserLogin(BaseModel):
    """Schema for user login."""
    email: EmailStr
    password: str


class UserOut(BaseModel):
    """Schema for returning user data (never includes password)."""
    id: str
    email: EmailStr
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenPair(BaseModel):
    """Schema for JWT token pairs returned on login/refresh."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = Field(..., description="Access token expiration in seconds")
