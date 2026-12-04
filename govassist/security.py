import hashlib
import hmac
import os
import secrets
import time
from fastapi import Cookie, Depends, HTTPException
from sqlalchemy.orm import Session
from .database import LoginSession, User, get_db

COOKIE = 'govassist_session'

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    value = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1).hex()
    return f'{salt}:{value}'

def verify_password(password: str, stored: str) -> bool:
    salt, value = stored.split(':')
    actual = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1).hex()
    return hmac.compare_digest(actual, value)

def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()

def create_session(db: Session, user: User, response):
    token = secrets.token_urlsafe(48)
    db.add(LoginSession(token_hash=digest(token), user_id=user.id, expires_at=int(time.time()) + 86400))
    db.commit()
    response.set_cookie(COOKIE, token, max_age=86400, httponly=True, secure=os.getenv('COOKIE_SECURE', 'false').lower() == 'true', samesite='strict', path='/')

def optional_user(govassist_session: str | None = Cookie(default=None), db: Session = Depends(get_db)):
    if not govassist_session: return None
    session = db.get(LoginSession, digest(govassist_session))
    if not session or session.expires_at <= time.time(): return None
    return db.get(User, session.user_id)

def require_user(user: User | None = Depends(optional_user)):
    if not user: raise HTTPException(401, 'Sign in to continue.')
    return user

def require_admin(user: User = Depends(require_user)):
    if user.role != 'ADMIN': raise HTTPException(403, 'Administrator access required.')
    return user

def public_user(user: User):
    return {'id': user.id, 'email': user.email, 'name': user.name, 'role': user.role}
