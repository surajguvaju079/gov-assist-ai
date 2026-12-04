"""Promote an existing local account without exposing an admin registration API."""
import argparse
from sqlalchemy import select
from .database import SessionLocal, User, init_db

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('email',help='Email of an account already registered through the application')
    args = parser.parse_args()
    init_db()
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == args.email.strip().lower()))
        if not user: raise SystemExit('Account not found. Register through the application first.')
        user.role = 'ADMIN'
        db.commit()
        print('Administrator role granted. Refresh the application to see document management.')
if __name__ == '__main__': main()
