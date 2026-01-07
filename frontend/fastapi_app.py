import logging
import os
import shutil
from pathlib import Path
from typing import List, Optional

from agents.extensions.memory.advanced_sqlite_session import AdvancedSQLiteSession
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend.app.db.session import SessionLocal, init_db
from backend.app.models import Chat, Document, User
from backend.app.services.chat_service_v2 import generate_response
from backend.app.services.document_processor import process_documents
from backend.app.services.embedding.embedding_factory import EmbeddingsFactory
from backend.app.services.google_drive_sv import UserDriveManager
from backend.app.services.vector_store.chroma import ChromaVectorStore
from settings.config import settings

# Initialize Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from langfuse import Langfuse

langfuse = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_BASE_URL,
)

app = FastAPI()

# Templates
templates = Jinja2Templates(directory="frontend/templates")

UPLOAD_DIR = Path("Publications-2")
UPLOAD_DIR.mkdir(exist_ok=True)

drive_sync_status = {}

init_db()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_current_user(request: Request, db=Depends(get_db)) -> User:
    user_id = request.cookies.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    user = db.query(User).filter(User.id == int(user_id)).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid user")

    return user


def setup_default_user1():
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == "nico@gmail.com").first()
        if not user:
            user = User(
                email="nico@gmail.com",
                username="nico",
                hashed_password="nico123",
            )
            db.add(user)
            db.commit()
            db.refresh(user)

    finally:
        db.close()


def setup_default_user2():
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == "dave@gmail.com").first()
        if not user:
            user = User(
                email="dave@gmail.com",
                username="dave",
                hashed_password="dave123",
            )
            db.add(user)
            db.commit()
            db.refresh(user)

    finally:
        db.close()


setup_default_user1()
setup_default_user2()


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    chat_id: int
    message: str
    history: List[ChatMessage]


class CreateChatRequest(BaseModel):
    title: str = "New Chat"


async def embed_new_documents(
    db,
    user_id: int,
    file_paths: List[str],
    file_names: List[str],
):
    ids_to_process = []

    for path, name in zip(file_paths, file_names):
        existing = (
            db.query(Document)
            .filter(
                Document.knowledge_base_id == user_id,
                Document.file_name == name,
            )
            .first()
        )
        if existing:
            continue

        last_doc = db.query(Document).order_by(Document.id.desc()).first()
        new_id = (last_doc.id + 1) if last_doc else 1

        doc = Document(
            id=new_id,
            knowledge_base_id=user_id,  # ✅ USER BASED KB
            file_path=path,
            file_name=name,
            file_size=os.path.getsize(path),
            content_type="application/pdf",
            file_hash=str(hash(name)),
        )
        db.add(doc)
        db.commit()

        ids_to_process.append(new_id)

    if ids_to_process:
        await process_documents(
            file_paths=file_paths,
            file_names=file_names,
            kb_id=user_id,  # ✅
            document_ids=ids_to_process,
        )


@app.get("/api/me")
async def get_me(user: User = Depends(get_current_user)):
    return {
        "id": user.id,
        "email": user.email,
        "username": user.username,
    }


@app.get("/api/files")
async def list_files(
    skip: int = 0,
    limit: int = 10,
    query: Optional[str] = None,
    user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        base_query = db.query(Document).filter(
            Document.knowledge_base_id == user.id
        )  # ✅ USER BASED KB

        if query:
            base_query = base_query.filter(Document.file_name.ilike(f"%{query}%"))

        total = base_query.count()
        documents = (
            base_query.order_by(Document.id.desc()).offset(skip).limit(limit).all()
        )

        return {
            "total": total,
            "items": [{"id": doc.id, "name": doc.file_name} for doc in documents],
            "skip": skip,
            "limit": limit,
        }
    finally:
        db.close()


@app.delete("/api/files/{doc_id}")
async def delete_file(
    doc_id: int,
    user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        # 🔐 chỉ xoá document của user hiện tại
        doc = (
            db.query(Document)
            .filter(
                Document.id == doc_id,
                Document.knowledge_base_id == user.id,
            )
            .first()
        )
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        if doc.file_path and os.path.exists(doc.file_path):
            os.remove(doc.file_path)

        try:
            embeddings = EmbeddingsFactory.create()
            vector_store = ChromaVectorStore(
                collection_name=f"kb_{user.id}",  # ✅ USER KB
                embedding_function=embeddings,
            )
            vector_store.delete_by_metadata(where_filter={"document_id": doc_id})
        except Exception as e:
            logger.error(f"Vector store delete error: {e}")

        # 🗄️ xoá DB record
        db.delete(doc)
        db.commit()

        return {"message": f"✅ Deleted document {doc_id}"}

    finally:
        db.close()


@app.get("/api/chats")
async def list_chats(user: User = Depends(get_current_user)):
    db = SessionLocal()
    try:
        chats = db.query(Chat).filter(Chat.user_id == user.id).all()
        return [{"id": c.id, "title": c.title} for c in chats]
    finally:
        db.close()


@app.post("/api/chats")
async def create_chat(
    chat_request: CreateChatRequest,
    user: User = Depends(get_current_user),
):
    db = SessionLocal()
    try:
        last_chat = db.query(Chat).order_by(Chat.id.desc()).first()
        new_id = (last_chat.id + 1) if last_chat else 1

        chat = Chat(
            id=new_id,
            title=chat_request.title,
            user_id=user.id,
        )
        db.add(chat)
        db.commit()
        return {"id": chat.id, "title": chat.title}
    finally:
        db.close()


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: int):
    db = SessionLocal()
    session_id = f"chat_{chat_id}"
    session = AdvancedSQLiteSession(
        session_id=session_id, db_path="sessions.db", create_tables=True
    )
    try:
        chat = db.query(Chat).filter(Chat.id == chat_id).first()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        db.delete(chat)
        db.commit()
        await session.clear_session()
        return {"message": "Chat deleted"}
    finally:
        db.close()


@app.get("/api/chats/{chat_id}/messages")
async def get_chat_messages(chat_id: int, skip: int = 0, limit: int = 20):
    session_id = f"chat_{chat_id}"
    session = AdvancedSQLiteSession(
        session_id=session_id, db_path="sessions.db", create_tables=True
    )
    try:
        messages = await session.get_items()

        view_messages = []
        for message in messages:
            if message.get("role") == "assistant":
                message["content"] = message["content"][-1]["text"]
                view_messages.append(message)
            elif message.get("role") == "user":
                view_messages.append(message)
            else:
                continue
        return view_messages
    except Exception as e:
        logger.error(f"Error fetching messages: {e}")
        return []


# @app.post("/api/chat")
# async def chat(
#     request: ChatRequest,
#     current_user: dict = Depends(get_current_user),
# ):
#     async def response_generator():
#         db = SessionLocal()

#         trace = langfuse.trace(
#             name="chat_stream",
#             user_id=str(current_user["id"]),
#             session_id=f"chat_{request.chat_id}",
#             input=request.message,
#             metadata={"chat_id": request.chat_id},
#         )

#         try:
#             session = AdvancedSQLiteSession(
#                 session_id=f"chat_{request.chat_id}",
#                 db_path="sessions.db",
#                 create_tables=True,
#             )

#             full_output = ""

#             async for chunk in generate_response(
#                 query=request.message,
#                 session=session,
#                 current_user=current_user,
#             ):
#                 full_output += chunk
#                 yield chunk

#             # log final output
#             trace.update(output=full_output)

#         except Exception as e:
#             trace.update(
#                 level="ERROR",
#                 status_message=str(e),
#             )
#             raise
#         finally:
#             trace.end()
#             db.close()

#     return StreamingResponse(
#         response_generator(),
#         media_type="text/plain",
#     )


@app.post("/api/chat")
async def chat(
    request: ChatRequest,
    current_user: User = Depends(get_current_user),
):
    async def response_generator():
        db = SessionLocal()

        # 🔹 Root span (trace-level)
        with langfuse.start_as_current_span(
            name="chat_request",
            input=request.message,
            metadata={
                "chat_id": request.chat_id,
                "user_id": current_user.id,
            },
        ) as span:

            try:
                session = AdvancedSQLiteSession(
                    session_id=f"chat_{request.chat_id}",
                    db_path="sessions.db",
                    create_tables=True,
                )

                full_output = ""

                # 🔹 LLM / Agent generation span
                with span.start_as_current_generation(
                    name="generate_response",
                    model="gpt-4",
                    model_parameters={
                        "temperature": 0.7,
                        "stream": True,
                    },
                    input={"query": request.message},
                ) as generation:

                    async for chunk in generate_response(
                        query=request.message,
                        session=session,
                        current_user=current_user,
                    ):
                        full_output += chunk
                        yield chunk

                    # ✅ update output + usage (nếu có)
                    generation.update(
                        output=full_output,
                        usage_details={},
                    )

            except Exception as e:
                span.update(
                    level="ERROR",
                    status_message=str(e),
                )
                raise
            finally:
                db.close()

    return StreamingResponse(
        response_generator(),
        media_type="text/plain",
    )


@app.get("/api/files/content/{file_name}")
async def get_file_content(file_name: str):
    file_path = UPLOAD_DIR / file_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/login")
async def login(request: Request):
    form = await request.form()
    email = form.get("email")
    password = form.get("password")

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()

        if not user or user.hashed_password != password:
            return templates.TemplateResponse(
                "login.html", {"request": request, "error": "Invalid email or password"}
            )

        response = RedirectResponse(url="/", status_code=303)
        response.set_cookie(key="user_id", value=str(user.id))
        return response
    finally:
        db.close()


@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})


@app.post("/register")
async def register(request: Request):
    form = await request.form()
    email = form.get("email")
    username = form.get("username")
    password = form.get("password")
    confirm_password = form.get("confirm_password")

    if password != confirm_password:
        return templates.TemplateResponse(
            "register.html", {"request": request, "error": "Passwords do not match"}
        )

    db = SessionLocal()
    try:
        existing_user = db.query(User).filter(User.email == email).first()
        if existing_user:
            return templates.TemplateResponse(
                "register.html",
                {"request": request, "error": "Email already registered"},
            )

        user = User(
            email=email,
            username=username,
            hashed_password=password,  # Should hash this!
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        return RedirectResponse(url="/login", status_code=303)
    finally:
        db.close()


def run_drive_sync(base_sync_dir: str, user_id: str) -> List[str]:
    try:
        manager = UserDriveManager(
            base_sync_dir=base_sync_dir,
            user_id=user_id,
        )
        manager.sync_user_drive()

        user_dir = Path(base_sync_dir) / f"{user_id}"
        if not user_dir.exists():
            return []

        pdf_files = list(user_dir.rglob("*.pdf"))
        return [str(p) for p in pdf_files]

    except Exception as e:
        logger.error(f"Drive sync failed for user {user_id}: {e}")
        return []


@app.post("/api/drive/sync", status_code=202)
async def sync_drive_embedding(
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
):

    async def task():
        db = SessionLocal()
        drive_sync_status[user.id] = {
            "status": "running",
            "message": "Processing files...",
        }
        try:
            pdf_paths = run_drive_sync(
                base_sync_dir="./drive_knowledge",
                user_id=str(user.id),
            )

            file_paths, file_names = [], []

            for p in pdf_paths:
                name = os.path.basename(p)
                exists = (
                    db.query(Document)
                    .filter(
                        Document.knowledge_base_id == user.id,
                        Document.file_name == name,
                    )
                    .first()
                )
                if not exists:
                    file_paths.append(p)
                    file_names.append(name)

            if file_paths:
                await embed_new_documents(
                    db=db,
                    user_id=user.id,
                    file_paths=file_paths,
                    file_names=file_names,
                )

            drive_sync_status[user.id] = {
                "status": "done",
                "message": "All files processed successfully!",
            }

        except Exception as e:
            logger.error(f"Drive sync failed: {e}")
            drive_sync_status[user.id] = {"status": "failed", "message": str(e)}
        finally:
            db.close()

    background_tasks.add_task(task)

    return {"message": "Drive sync started"}


@app.get("/api/drive/status")
async def drive_sync_status_api(user: User = Depends(get_current_user)):
    return drive_sync_status.get(user.id, {"status": "idle", "message": ""})


def get_current_user_page(request: Request, db=Depends(get_db)) -> User:
    user_id = request.cookies.get("user_id")
    if not user_id:
        raise HTTPException(
            status_code=303,
            headers={"Location": "/login"},
        )

    user = db.query(User).filter(User.id == int(user_id)).first()
    if not user:
        raise HTTPException(
            status_code=303,
            headers={"Location": "/login"},
        )

    return user


@app.get("/", response_class=HTMLResponse)
async def read_root(
    request: Request,
    user: User = Depends(get_current_user_page),
):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "user": user,
        },
    )


@app.post("/logout")
async def logout(request: Request):
    response = RedirectResponse(url="/login", status_code=303)

    response.delete_cookie("user_id")

    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
