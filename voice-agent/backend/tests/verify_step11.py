"""Step 11 verification: PostgreSQL Persistence Layer tests."""
import asyncio
from datetime import datetime, timezone
import json
import uuid
import sys

from app.db.postgres import get_db_status, archive_session
from app.config import get_settings


async def test_db_status():
    print("[TEST 1] Testing get_db_status()...")
    status = await get_db_status()
    if status.get("ok"):
        print("  [OK] Database connection successful.")
    else:
        print(f"  [FAIL] Database connection failed: {status.get('error')}")
        return False
    return True


async def test_archive_session():
    print("\n[TEST 2] Testing archive_session()...")
    
    # Create mock session data
    session_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4()) # We need a valid user ID, so let's create a user first for the test
    
    from app.db.postgres import get_db, User
    async with get_db() as db:
        test_user = User(id=user_id, email=f"testuser_{uuid.uuid4().hex[:8]}@example.com", hashed_pw="fake")
        db.add(test_user)
        # Commit will happen automatically
    
    session_data = {
        "id": session_id,
        "user_id": user_id,
        "language": "hi-IN",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "turn_count": 2
    }
    
    turns = [
        {
            "role": "user",
            "content": "Hello",
            "language": "en-IN",
            "latency_ms": 500.5
        },
        {
            "role": "assistant",
            "content": "Hi there!",
            "language": "en-IN",
            "latency_ms": 1200.0
        }
    ]
    
    conversation_id = await archive_session(session_data, turns)
    
    if conversation_id:
        print(f"  [OK] Successfully archived session. Conversation ID: {conversation_id}")
        
        # Verify the data was actually saved
        from sqlalchemy import select
        from app.db.postgres import Conversation, Turn
        async with get_db() as db:
            result = await db.execute(select(Conversation).where(Conversation.id == conversation_id))
            conv = result.scalar_one_or_none()
            if not conv:
                print("  [FAIL] Could not retrieve Conversation from DB.")
                return False
                
            if conv.turn_count != 2:
                print(f"  [FAIL] Expected 2 turns, got {conv.turn_count}")
                return False
                
            langs = json.loads(conv.languages_used)
            if "en-IN" not in langs:
                print(f"  [FAIL] Expected en-IN in languages used, got {langs}")
                return False
                
            # Verify turns
            result = await db.execute(select(Turn).where(Turn.conversation_id == conversation_id))
            db_turns = result.scalars().all()
            if len(db_turns) != 2:
                print(f"  [FAIL] Expected 2 turns retrieved, got {len(db_turns)}")
                return False
                
        print("  [OK] Verified Conversation and Turns were saved correctly to PostgreSQL.")
        return True
    else:
        print("  [FAIL] archive_session() returned None.")
        return False

async def main():
    print("Step 11 Persistence Layer Verification")
    print("=" * 50)
    
    ok1 = await test_db_status()
    ok2 = False
    if ok1:
        ok2 = await test_archive_session()
        
    print("\n" + "=" * 50)
    if ok1 and ok2:
        print("Step 11 Persistence Layer: ALL TESTS PASSED")
    else:
        print("Step 11 Persistence Layer: SOME TESTS FAILED")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
