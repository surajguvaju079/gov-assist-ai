"""Read-only export of application records for the NestJS migration.
The output contains password hashes; keep it private and remove it after verification.
"""
import argparse
import json
import os
from pathlib import Path
from sqlalchemy import select
from .database import DATA_DIR, SessionLocal, User, Document, QueryRecord

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with SessionLocal() as db:
        users = [{'id':u.id, 'email':u.email, 'name':u.name, 'role':u.role, 'password_hash':u.password_hash}
                 for u in db.scalars(select(User)) if u.password_hash != 'disabled']
        ids = {u['id'] for u in users}
        documents = [{**{k:getattr(d,k) for k in ('id','title','source_url','department','language','sha256','created_at','uploaded_by')},
                      'file_path':str(DATA_DIR / 'documents' / f'{d.id}.pdf')}
                     for d in db.scalars(select(Document)) if d.uploaded_by in ids]
        queries = [{k:getattr(q,k) for k in ('id','user_id','question','response','created_at','feedback')}
                   for q in db.scalars(select(QueryRecord)) if q.user_id in ids]
    value = {'format':1, 'users':users, 'documents':documents, 'queries':queries}
    # Never overwrite an earlier migration export.
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd,'w') as out: json.dump(value,out,ensure_ascii=False)
    print(f'Exported {len(users)} users, {len(documents)} documents, {len(queries)} queries. Source data unchanged.')
if __name__ == '__main__': main()
