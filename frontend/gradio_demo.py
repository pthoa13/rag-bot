import asyncio
import logging
import os
import re
import shutil
from pathlib import Path
from typing import List, Tuple

import gradio as gr

from backend.app.db.session import SessionLocal, init_db
from backend.app.models import Chat, Document, KnowledgeBase, User, Message
from backend.app.services.chat_service_v2 import generate_response
from backend.app.services.document_processor import process_documents
from backend.app.services.embedding.embedding_factory import EmbeddingsFactory
from backend.app.services.vector_store.chroma import ChromaVectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _parse_year(date_str: str) -> str:
    if not date_str:
        return "n.d."  # "no date"
    match = re.search(r"\b(19|20)\d{2}\b", date_str)
    if match:
        return match.group(0)
    return "n.d."


def _format_title_sentence_case(title: str) -> str:
    if not title:
        return ""
    # Đây là một cách đơn giản, không xử lý danh từ riêng
    return title.capitalize()


def _format_doi_url(doi: str) -> str:
    if not doi:
        return ""
    if doi.startswith("http"):
        return doi
    return f"https://doi.org/{doi.strip()}"


def _parse_volume_issue_page(vip_str: str) -> tuple:
    if not vip_str:
        return None, None, None

    vol, iss, page = None, None, None

    # Trích xuất Volume (ví dụ: "Vol. 42", "Volume 15")
    vol_match = re.search(r"vol(?:ume)?\.?\s*(\d+)", vip_str, re.IGNORECASE)
    if vol_match:
        vol = vol_match.group(1)

    # Trích xuất Issue (ví dụ: "Issue 1", "No. 2", "(1)")
    iss_match = re.search(
        r"iss(?:ue)?\.?\s*(\d+)|no\.?\s*(\d+)", vip_str, re.IGNORECASE
    )
    if iss_match:
        iss = iss_match.group(1) or iss_match.group(2)
    else:
        # Thử tìm dạng (1)
        iss_match_paren = re.search(r"\((\d+)\)", vip_str)
        if iss_match_paren:
            iss = iss_match_paren.group(1)

    # Trích xuất Page (ví dụ: "pp. 25-37", "p. 102")
    page_match = re.search(r"p(?:p)?\.?\s*(\d+[\-–]\d+|\d+)", vip_str, re.IGNORECASE)
    if page_match:
        page = page_match.group(1)

    return vol, iss, page


class RAGChatbot:
    """
    A class that encapsulates the RAG Chatbot logic for the Gradio UI.

    It handles database setup, file uploads, document processing,
    chat streaming, and document deletion.
    """

    def __init__(self):
        """Initialize the RAGChatbot instance."""
        self.db = None
        self.user_id = 1
        self.kb_id = 1
        self.chat_id = 1
        self.uploaded_files = []
        self.chat_history = []
        self.upload_dir = Path("./uploaded_docs")
        self.upload_dir.mkdir(exist_ok=True)
        self.reference_context = None

        # Add a lock to handle concurrent uploads
        self._upload_lock = asyncio.Lock()

        # Initialize database
        init_db()
        self._setup_database()

    def _setup_database(self):
        """Set up the initial database with a demo user and knowledge base."""
        self.db = SessionLocal()

        # Check if user exists, if not create
        user = self.db.query(User).filter(User.id == self.user_id).first()
        if not user:
            user = User(
                id=self.user_id,
                email="demo@example.com",
                username="demo_user",
                hashed_password="demo_password",
            )
            self.db.add(user)
            self.db.commit()

        # Check if knowledge base exists, if not create
        kb = self.db.query(KnowledgeBase).filter(KnowledgeBase.id == self.kb_id).first()
        if not kb:
            kb = KnowledgeBase(
                id=self.kb_id,
                name="Demo Knowledge Base",
                description="Demo KB for testing",
                user_id=self.user_id,
            )
            self.db.add(kb)
            self.db.commit()

        # Check if chat exists, if not create
        chat = self.db.query(Chat).filter(Chat.id == self.chat_id).first()
        if not chat:
            chat = Chat(id=self.chat_id, title="Demo Chat", user_id=self.user_id)
            self.db.add(chat)
            self.db.commit()

    async def upload_documents(self, files: List) -> List[str]:
        """
        Handle multiple uploaded PDF files.
        Step 1: Create DB entry and copy file (sequentially, with a lock).
        Step 2: Process file (chunk/embed) (asynchronously).

        Args:
            files: A list of file paths from the Gradio file uploader.

        Returns:
            A list of feedback strings for the UI.
        """
        if not files:
            return ["❌ Please upload at least one file!"]

        # Lists to pass to the processor
        paths_to_process = []
        names_to_process = []
        ids_to_process = []

        # List of created files (for rollback if processor fails)
        # (doc_id, dest_path_obj)
        files_created_in_db = []

        # Results to return to the UI
        feedback_results = []

        for file in files:
            if file is None:
                feedback_results.append("❌ Invalid file.")
                continue

            file_path = file.name
            file_name = os.path.basename(file_path)
            dest_path = self.upload_dir / file_name
            doc_id_to_process = None

            try:
                # --- Critical Section Start ---
                async with self._upload_lock:
                    # 1. Reload DB state
                    documents = (
                        self.db.query(Document.id, Document.file_name)
                        .filter(Document.knowledge_base_id == self.kb_id)
                        .order_by(Document.id)
                        .all()
                    )
                    self.uploaded_files = [[doc.id, doc.file_name] for doc in documents]

                    file_names = [doc[1] for doc in self.uploaded_files]
                    if file_name in file_names:
                        feedback_results.append(
                            f"⚠️ Document '{file_name}' already exists."
                        )
                        continue  # Skip this file, process the next one

                    # 2. Copy file
                    shutil.copy2(file_path, dest_path)
                    file_size = os.path.getsize(dest_path)

                    # 3. Calculate new ID
                    # WARNING: Manual ID calculation is brittle.
                    # This assumes sequential IDs and can fail if the last item was deleted.
                    # A better approach would be to let the DB auto-increment
                    # and retrieve the ID, but this requires changing process_documents.
                    if self.uploaded_files:
                        doc_id_to_process = self.uploaded_files[-1][0] + 1
                    else:
                        doc_id_to_process = 1

                    # 4. Create and commit DB record
                    doc = Document(
                        id=doc_id_to_process,
                        knowledge_base_id=self.kb_id,
                        file_path=str(dest_path),
                        file_name=file_name,
                        file_size=file_size,
                        content_type="application/pdf",
                        file_hash=str(hash(file_name)),
                    )
                    self.db.add(doc)
                    self.db.commit()

                    # 5. Update shared state
                    self.uploaded_files.append([doc.id, file_name])
                # --- Critical Section End ---

                # Add to the list for processing
                paths_to_process.append(str(dest_path))
                names_to_process.append(file_name)
                ids_to_process.append(doc_id_to_process)
                files_created_in_db.append((doc_id_to_process, dest_path))

            except Exception as e:
                logger.error(f"Error preparing file '{file_name}': {str(e)}")
                feedback_results.append(
                    f"❌ Error preparing file '{file_name}': {str(e)}"
                )
                # (Rollback file copy if it was already copied)
                if dest_path.exists():
                    os.remove(dest_path)

        if not paths_to_process:
            return feedback_results

        try:
            logger.info(f"Starting processing {len(paths_to_process)} file(s)...")
            _ = await process_documents(
                file_paths=paths_to_process,
                file_names=names_to_process,
                kb_id=self.kb_id,
                document_ids=ids_to_process,
            )

            # If successful, add success feedback
            for name in names_to_process:
                feedback_results.append(
                    f"✅ Successfully uploaded and processed: {name}"
                )

        except Exception as e:
            # Error occurred in processor
            logger.error(
                f"CRITICAL ERROR during batch processing: {str(e)}. Rolling back..."
            )
            feedback_results.append(
                f"❌ CRITICAL ERROR during processing: {str(e)}. Rolling back..."
            )

            # --- Rollback ---
            try:
                for doc_id, path in files_created_in_db:
                    doc_to_delete = (
                        self.db.query(Document).filter(Document.id == doc_id).first()
                    )
                    if doc_to_delete:
                        self.db.delete(doc_to_delete)
                    if path.exists():
                        os.remove(path)
                self.db.commit()
                logger.info("Rollback successful.")
                feedback_results.append("✅ Rollback successful.")
            except Exception as e_del:
                logger.error(f"CRITICAL ERROR: Could not roll back: {str(e_del)}")
                feedback_results.append(
                    f"⚠️ CRITICAL ERROR: Could not roll back: {str(e_del)}"
                )

        return feedback_results

    async def chat_stream(self, message: str, history: List[Tuple[str, str]]):
        """
        Handle chat interaction with streaming response.
        Appends APA references at the end of the full response.

        Args:
            message: The user's input message.
            history: The Gradio chat history.

        Yields:
            The updated chat history.
        """
        if not message.strip():
            yield history
            return

        # Reset reference context cho tin nhắn mới này
        self.reference_context = None

        # Tải lại danh sách file từ DB nếu self.uploaded_files trống
        if not self.uploaded_files:
            self.get_uploaded_files_list()

        if not self.uploaded_files:
            response = "⚠️ Please upload at least one PDF document before chatting!"
            history.append((message, response))
            yield history
            return

        try:
            # Chuẩn bị tin nhắn cho context
            messages = {"messages": []}
            for user_msg, bot_msg in history:
                # LOẠI BỎ references cũ khỏi lịch sử gửi cho LLM
                bot_msg_cleaned = bot_msg.split("\n\n---\n**References**")[0]
                messages["messages"].append({"role": "user", "content": user_msg})
                messages["messages"].append(
                    {"role": "assistant", "content": bot_msg_cleaned}
                )

            # Thêm tin nhắn của người dùng vào lịch sử ngay lập tức
            history.append((message, ""))
            yield history

            # Tạo phản hồi với streaming
            full_response = ""
            async for chunk in generate_response(
                query=message,
                messages=messages,
                knowledge_base_ids=[self.kb_id],
                chat_id=self.chat_id,
                db=self.db,
            ):
                # Phân tích định dạng stream tùy chỉnh (ví dụ: '0:"..."\n')
                if chunk.startswith('0:"'):
                    content = chunk[3:-2]  # Xóa 0:" và "\n

                    # Kiểm tra dấu phân cách tùy chỉnh cho context
                    if "__LLM_RESPONSE__" in content:
                        response_parts = content.split("__LLM_RESPONSE__")
                        self.reference_context = response_parts[0]  # Lưu context base64
                        content = response_parts[-1]

                        if (
                            content
                        ):  # Chỉ thêm nếu có nội dung thực sự sau dấu phân cách
                            full_response += content
                    else:
                        full_response += content

                    # Dọn dẹp phản hồi (sửa lỗi dấu ngoặc kép và xuống dòng)
                    cleaned_response = full_response.replace('\\"', '"').replace(
                        "\\n", "\n"
                    )
                    # remove citation
                    cleaned_response = re.sub(r"\[citation:\d+\]", "", cleaned_response)

                    # Cập nhật tin nhắn cuối cùng trong lịch sử
                    history[-1] = (message, cleaned_response)
                    yield history

            # reference_string = self._format_references_apa()
            final_llm_response = history[-1][1]

            final_response_with_refs = final_llm_response

            history[-1] = (message, final_response_with_refs)
            yield history

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            history[-1] = (message, error_msg)
            yield history

    def clear_chat(self):
        """Clear chat history."""
        # Fetch all messages for this chat to avoid acting on None
        messages = self.db.query(Message).filter(Message.chat_id == self.chat_id).all()

        if not messages:
            gr.Warning("No messages found. Nothing to delete.")
            logger.info(
                f"No messages found for chat_id {self.chat_id}. Nothing to delete."
            )
            self.chat_history = []
            return []

        logger.info(
            f"Deleting {len(messages)} message(s) for chat_id {self.chat_id} from main DB..."
        )
        try:
            for msg in messages:
                self.db.delete(msg)
            self.db.commit()
            logger.info("Committed delete from main DB.")
            gr.Success("Committed delete from main DB.")
        except Exception as e:
            logger.error(f"Error deleting messages for chat_id {self.chat_id}: {e}")
            self.db.rollback()

        self.chat_history = []
        return []

    def get_uploaded_files_list(self):
        """Get the list of uploaded files from the database."""
        documents = (
            self.db.query(Document)
            .filter(Document.knowledge_base_id == self.kb_id)
            .order_by(Document.id)
            .all()
        )
        self.uploaded_files = [[doc.id, doc.file_name] for doc in documents]
        if not self.uploaded_files:
            return
        return self.uploaded_files

    def delete_document(self, document_id):
        """
        Delete a document from:
        1. Disk (physical file)
        2. Vector Store (ChromaDB)
        3. Main database (PostgreSQL/SQLite)

        Args:
            document_id: The ID of the document to delete.

        Returns:
            A tuple (status_message, updated_file_list).
        """
        try:
            document_id_int = int(document_id)
            document = (
                self.db.query(Document).filter(Document.id == document_id_int).first()
            )

            if not document:
                return "❌ Document not found", self.uploaded_files

            # --- 1. Delete physical file ---
            try:
                doc_path = Path(document.file_path)
                if doc_path.exists():
                    os.remove(doc_path)
                    logger.info(f"Deleted physical file: {doc_path}")
            except Exception as e:
                logger.warning(f"Error deleting physical file: {str(e)}")
                return (
                    f"⚠️ Error deleting physical file (can be ignored): {str(e)}",
                    self.get_uploaded_files_list(),
                )

            # --- 2. Delete from Vector Store (ChromaDB) ---
            try:
                logger.info(
                    f"Deleting chunks for document_id {document_id_int} from Chroma..."
                )

                # Initialize resources
                embeddings = EmbeddingsFactory.create()
                vector_store = ChromaVectorStore(
                    collection_name=f"kb_{self.kb_id}",
                    embedding_function=embeddings,
                )

                # *** CALL DELETE METHOD FROM CHROMAVECTORSTORE CLASS ***
                vector_store.delete_by_metadata(
                    where_filter={"document_id": document_id_int}
                )

                logger.info(
                    f"Sent delete command for document_id {document_id_int} chunks."
                )

            except Exception as e_vec:
                logger.error(
                    f"CRITICAL ERROR deleting chunks from vector store: {str(e_vec)}"
                )
                self.db.rollback()
                return (
                    f"❌ Error deleting chunks from vector store: {str(e_vec)}",
                    self.get_uploaded_files_list(),
                )

            # --- 3. Delete DB record (and related chunks via cascade) ---
            logger.info(f"Deleting document_id {document_id_int} from main DB...")
            self.db.delete(document)
            self.db.commit()
            logger.info("Committed delete from main DB.")

            return (
                f"✅ Successfully deleted (ID: {document_id_int})",
                self.get_uploaded_files_list(),
            )

        except ValueError:
            return "❌ Invalid document ID", self.uploaded_files
        except Exception as e:
            self.db.rollback()
            logger.error(f"Unknown error deleting document: {str(e)}")
            return f"❌ Error deleting document: {str(e)}", self.uploaded_files


def create_demo():
    """Create and configure the Gradio interface."""
    chatbot_instance = RAGChatbot()

    custom_css = """
    /* Nhắm mục tiêu vào thẻ <p> (văn bản) 
    bên trong bong bóng chat có class 'message' VÀ 'bot' 
    */
    .message.bot p {
        font-family: "Georgia", serif;  /* <-- Đổi font chữ tại đây */
        line-height: 1.6;              /* <-- Đổi khoảng cách dòng tại đây */
    }
    """

    with gr.Blocks(title="RAG Chatbot Demo", css=custom_css) as demo:
        gr.Markdown(
            """
        # 🤖 RAG Chatbot Demo
        Upload PDF documents and chat with them using AI!
        """
        )

        with gr.Tab("💬 Chat"):
            with gr.Row():
                chatbot = gr.Chatbot(
                    label="Conversation", height=500, show_copy_button=True
                )

            with gr.Row():
                msg_input = gr.Textbox(
                    label="Your Message",
                    placeholder="Ask a question about your documents...",
                    scale=4,
                )
                with gr.Column(scale=1):
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear Chat", variant="stop")

            # with gr.Row():
            #     reference_doc = gr.Markdown(
            #         label="Reference Document",
            #         value="No reference document selected.",
            #     )

            # with gr.Row():
            #     reference_view_btn = gr.Button("View Reference", size="sm")
            #     reference_view_btn.click(
            #         chatbot_instance.view_reference, outputs=reference_doc
            #     )

        with gr.Tab("📚 Knowledge"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 Upload Documents")
                    file_upload = gr.File(
                        label="Upload PDF File(s)",
                        file_types=[".pdf"],
                        type="filepath",
                        file_count="multiple",
                        height=150,
                    )

                    upload_btn = gr.Button("Process Document(s)", variant="primary")

            gr.Markdown("---")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🗂️ Uploaded Documents")
                    files_list = gr.DataFrame(
                        label="Document List",
                        interactive=False,
                        headers=["Document ID", "File Name"],
                        elem_id="uploaded_docs",
                    )
                # Load the initial list of files when the UI loads
                demo.load(
                    fn=chatbot_instance.get_uploaded_files_list, outputs=[files_list]
                )

            with gr.Row():
                delete_tb = gr.Textbox(
                    label="Document ID to Delete", placeholder="Enter ID (e.g., 1)"
                )
                status_box = gr.Textbox(label="Status", interactive=False)
            with gr.Column():
                delete_btn = gr.Button("Delete Document", variant="stop")
                delete_btn.click(
                    chatbot_instance.delete_document,
                    inputs=delete_tb,
                    outputs=[status_box, files_list],
                )

        gr.Markdown(
            """
        ---
        ### 📖 How to use:
        1. Go to the **Knowledge** tab.
        2. Upload one or more PDF documents using the file uploader.
        3. Click "Process Document(s)" to add them to the knowledge base.
        4. Go to the **Chat** tab and start asking questions!
        5. After a response, click "View Reference" to see the source text.
        """
        )

        # --- Event handlers ---
        async def upload_handler(files):
            """Wrapper for file upload to handle Gradio feedback."""
            if not files:
                gr.Info("Please select files to upload.")
                return chatbot_instance.get_uploaded_files_list()

            # Call the upload_documents function, which now returns a feedback list
            feedback_list = await chatbot_instance.upload_documents(files)

            # Display results for each file
            for msg in feedback_list:
                if "✅" in msg:
                    gr.Info(msg)
                elif "⚠️" in msg:
                    gr.Warning(msg)
                elif "❌" in msg:
                    gr.Error(msg)  # Use Error for errors
                else:
                    gr.Info(msg)

            # Reload the file list
            files_list_data = chatbot_instance.get_uploaded_files_list()
            return files_list_data

        upload_btn.click(fn=upload_handler, inputs=[file_upload], outputs=[files_list])

        # Chat with streaming
        msg_input.submit(
            fn=chatbot_instance.chat_stream,
            inputs=[msg_input, chatbot],
            outputs=[chatbot],
        ).then(
            fn=lambda: "", outputs=[msg_input]
        )  # Clear input box after submit

        send_btn.click(
            fn=chatbot_instance.chat_stream,
            inputs=[msg_input, chatbot],
            outputs=[chatbot],
        ).then(
            fn=lambda: "", outputs=[msg_input]
        )  # Clear input box after click

        clear_btn.click(fn=chatbot_instance.clear_chat, outputs=[chatbot])

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(server_name="0.0.0.0", server_port=3002, share=False)
