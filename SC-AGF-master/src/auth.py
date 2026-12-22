"""Compatibility wrapper forwarding to ifg.api.security and ifg.api.db."""
from ifg.api.security import hash_password as hash_pw, require_user, verify_password

__all__ = ["hash_pw", "require_user", "verify_password"]
