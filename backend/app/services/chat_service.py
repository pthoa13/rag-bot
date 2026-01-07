import base64
import json
from typing import AsyncGenerator, List

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import (
    create_history_aware_retriever,
)
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.globals import set_debug, set_verbose
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import Session

from ..models.chat import Message
from ..models.knowledge import Document, KnowledgeBase
from .embedding.embedding_factory import EmbeddingsFactory
from .llm.llm_factory import LLMFactory
from .vector_store.chroma import ChromaVectorStore
import re

set_verbose(False)
set_debug(False)

llm = LLMFactory.create()


async def generate_response(
    query: str, messages: dict, knowledge_base_ids: List[int], chat_id: int, db: Session
) -> AsyncGenerator[str, None]:
    try:
        # Create user message
        user_message = Message(content=query, role="user", chat_id=chat_id)
        db.add(user_message)
        db.commit()

        # Create bot message placeholder
        bot_message = Message(content="", role="assistant", chat_id=chat_id)
        db.add(bot_message)
        db.commit()

        # Get knowledge bases and their documents
        knowledge_bases = (
            db.query(KnowledgeBase)
            .filter(KnowledgeBase.id.in_(knowledge_base_ids))
            .all()
        )
        # Initialize embeddings
        embeddings = EmbeddingsFactory.create()

        # Create a vector store for each knowledge base
        vector_stores = []
        for kb in knowledge_bases:
            documents = (
                db.query(Document).filter(Document.knowledge_base_id == kb.id).all()
            )
            if documents:
                # Use the factory to create the appropriate vector store
                vector_store = ChromaVectorStore(
                    collection_name=f"kb_{kb.id}",
                    embedding_function=embeddings,
                )
                print(
                    f"Collection {f'kb_{kb.id}'} count:",
                    vector_store._store._collection.count(),
                )
                vector_stores.append(vector_store)

        if not vector_stores:
            error_msg = "I don't have any knowledge base to help answer your question."
            yield f'0:"{error_msg}"\n'
            yield 'd:{"finishReason":"stop","usage":{"promptTokens":0,"completionTokens":0}}\n'
            bot_message.content = error_msg
            db.commit()
            return

        # # Use first vector store for now
        # retriever = vector_stores[0].as_retriever(
        #     search_type="similarity",  # Or "mmr", "similarity_score_threshold"
        #     search_kwargs={"k": 4},
        # )

        # print("ok"*100)
        # print(retriever)

        original_retriever = vector_stores[0].as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10},
            score_threshold=0.1,
        )

        def clean_retrieved_docs(docs):
            """
            Ensure every doc has metadata and a 'source' key.
            This prevents errors if a doc has None metadata or metadata missing 'source'.
            """
            for doc in docs:
                if doc.metadata is None:
                    doc.metadata = {"reference": "unknown"}
                elif "reference" not in doc.metadata:
                    doc.metadata["reference"] = "unknown"

            return docs

        # 3. Tạo một "retriever an toàn"
        safe_retriever = original_retriever | RunnableLambda(clean_retrieved_docs)

        # Initialize the language model

        # Create contextualize question prompt
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, just "
            "reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        # 3. Tạo một "retriever an toàn"
        safe_retriever = original_retriever | RunnableLambda(clean_retrieved_docs)

        # Create history aware retriever
        history_aware_retriever = create_history_aware_retriever(
            llm, safe_retriever, contextualize_q_prompt
        )

        # Create QA prompt
        qa_system_prompt = (
            "You are given a user question, and please write clean, concise and accurate answer to the question. "
            "You will be given a set of related contexts to the question, which are numbered sequentially starting from 1. "
            "Each context has an implicit reference number based on its position in the array (first context is 1, second is 2, etc.). "
            "Please use these contexts and cite them using the format [citation:x] at the end of each sentence where applicable. "
            "Your answer must be correct, accurate and written by an expert using an unbiased and professional tone. "
            "Say 'information is missing on' followed by the related topic, if the given context do not provide sufficient information. "
            "If a sentence draws from multiple contexts, please list all applicable citations, like [citation:1][citation:2]. "
            "Other than code and specific names and citations, your answer must be written in the same language as the question. "
            "Be concise.\n\nContext: {context}\n\n"
            "Remember: Cite contexts by their position number (1 for first context, 2 for second, etc.) and don't blindly "
            "repeat the contexts verbatim."
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", qa_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        # document_prompt = PromptTemplate.from_template("\n\n- {page_content}\n\n")
        document_prompt = PromptTemplate.from_template(
            "---\nAbstract: {abstract}\nContent: {page_content}\nReference: {reference}\n---"
        )
        # Create QA chain
        question_answer_chain = create_stuff_documents_chain(
            llm,
            qa_prompt,
            document_variable_name="context",
            document_prompt=document_prompt,
        )

        # Create retrieval chain
        rag_chain = create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain,
        )

        # Generate response
        chat_history = []
        window_size = 10

        all_messages = messages.get("messages", [])
        recent_messages = all_messages[-window_size:]

        for message in recent_messages:
            if message["role"] == "user":
                chat_history.append(HumanMessage(content=message["content"]))
            elif message["role"] == "assistant":
                # if include __LLM_RESPONSE__, only use the last part
                if "__LLM_RESPONSE__" in message["content"]:
                    message["content"] = message["content"].split("__LLM_RESPONSE__")[
                        -1
                    ]
                chat_history.append(AIMessage(content=message["content"]))

        full_response = ""

        # remove citation
        async for chunk in rag_chain.astream(
            {"input": query, "chat_history": chat_history}
        ):
            if "context" in chunk:
                serializable_context = []
                for context in chunk["context"]:
                    serializable_doc = {
                        "page_content": context.page_content.replace('"', '\\"'),
                        "metadata": context.metadata,
                    }
                    serializable_context.append(serializable_doc)

                escaped_context = json.dumps({"context": serializable_context})
                # print(escaped_context, end="\n\n=====\n\n")
                base64_context = base64.b64encode(escaped_context.encode()).decode()

                separator = "__LLM_RESPONSE__"

                yield f'0:"{base64_context}{separator}"\n'
                full_response += base64_context + separator

            if "answer" in chunk:
                answer_chunk = chunk["answer"]
                full_response += answer_chunk
                # Escape quotes and use json.dumps to properly handle special characters
                escaped_chunk = answer_chunk.replace('"', '\\"').replace("\n", "\\n")

                yield f'0:"{escaped_chunk}"\n'

        reference_context = []
        citations = list(set(re.findall(r"\[citation:(\d+)\]", full_response)))
        if citations:
            for citation in citations:
                if int(citation) > len(serializable_context):
                    continue
                reference_context.append(
                    serializable_context[int(citation) - 1]["metadata"]
                )

        if reference_context:
            async for chunk in generate_apa_references(json.dumps(reference_context)):
                yield f'0:"{chunk}"\n'

        # Update bot message content
        bot_message.content = full_response
        db.commit()

    except Exception as e:
        error_message = f"Error generating response: {str(e)}"
        print(error_message)
        yield "3:{text}\n".format(text=error_message)

        # Update bot message with error
        if "bot_message" in locals():
            bot_message.content = error_message
            db.commit()
    finally:
        db.close()


async def generate_apa_references(
    context: str,
) -> AsyncGenerator[str, None]:
    system_prompt = (
        "Bạn là chuyên gia format tài liệu khoa học. "
        "Hãy tạo danh sách tài liệu tham khảo theo APA phiên bản thứ 7. "
        "Dưới đây là nội dung context gồm thông tin các bài báo/paper liên quan. "
        "Chỉ trả về danh sách reference, mỗi dòng một paper."
        "Hãy luôn luôn trả về định dạng như sau:"
        "\n\nReference: \n 1. <reference_1> \n 2. <reference_2> \n ..."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context},
    ]
    yield "\n\n"
    async for chunk in llm.astream(messages):
        if chunk.content:
            yield chunk.content
