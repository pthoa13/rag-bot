import asyncio

from app.models import *
from app.services.chat_service import generate_response
from app.db.session import SessionLocal, init_db
from app.services.document_processor import process_document


async def run_test():
    """Chạy test cho generate_response."""
    db = SessionLocal()
    init_db()

    file_path = "data/DelosAngeles et al. 2016 Electroencephalographic correlates of states of concentrative meditation.pdf"

    # Tạo dữ liệu giả lập (let the DB assign primary keys to avoid UNIQUE conflicts)
    user = User(email="annn@example.com", username="annn")
    db.add(user)
    db.commit()
    # refresh user to ensure id is populated
    db.refresh(user)

    kb = KnowledgeBase(name="Test KB", description="Test KB", user_id=user.id)
    db.add(kb)
    db.commit()
    db.refresh(kb)

    doc = Document(
        knowledge_base_id=kb.id,
        file_path=file_path,
        file_name=file_path,
        file_size=100,
        content_type="application/pdf",
        file_hash="123456",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Process document using the created knowledge base and document ids
    await process_document(file_path, file_path, kb.id, doc.id, 1000, 200)

    # History chat giả lập
    messages = {
        "messages": [
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello! How can I help you?"},
        ]
    }

    # generate_response
    print("\n🔍 Running test for `generate_response`...\n")
    async for chunk in generate_response(
        query="Principal component analysis?",
        messages=messages,
        knowledge_base_ids=[kb.id],
        chat_id=1,
        db=db,
    ):
        print(chunk, end="")

    print("\n✅ Done.")
    db.close()


if __name__ == "__main__":
    asyncio.run(run_test())
