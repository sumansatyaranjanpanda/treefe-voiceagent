import asyncio
import logging
logging.disable(logging.CRITICAL)
import os; os.environ.setdefault("LOG_LEVEL", "CRITICAL")

from app.db.postgres import init_db
from sqlalchemy import text
from app.db.postgres import _get_engine


async def check():
    await init_db()
    engine = _get_engine()
    async with engine.connect() as conn:
        row = await conn.execute(text("SELECT value FROM kb_meta WHERE key = 'kb_hash'"))
        h = row.scalar()
        print(f"KB hash: {h}")
        rows = await conn.execute(
            text("SELECT section_id, section_name, count(*) FROM kb_chunks GROUP BY section_id, section_name ORDER BY section_id")
        )
        for r in rows.fetchall():
            print(f"  section={r[0]:4d}  name={r[1][:35]}  chunks={r[2]}")


asyncio.run(check())
