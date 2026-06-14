import os
import json
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM

# ----------------------------------
# Page Config
# ----------------------------------
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

# ----------------------------------
# Title
# ----------------------------------
st.title("📄 RAG PDF Chatbot using Ollama")

# ----------------------------------
# Session State
# ----------------------------------
if "pdf_chats" not in st.session_state:
    st.session_state.pdf_chats = {}

if "pdf_dbs" not in st.session_state:
    st.session_state.pdf_dbs = {}

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

# ----------------------------------
# Sidebar
# ----------------------------------
with st.sidebar:

    uploaded_file = st.file_uploader(
        "📄 Upload New PDF",
        type="pdf"
    )

    st.divider()

    st.subheader("📚 Documents")

    if st.session_state.current_pdf:
        st.success(
            f"Current PDF: {st.session_state.current_pdf}"
        )

    for pdf_name in list(st.session_state.pdf_chats.keys()):

        col1, col2 = st.columns([4, 1])

        with col1:

            if st.button(
                f"📄 {pdf_name}",
                key=f"pdf_{pdf_name}",
                use_container_width=True
            ):
                st.session_state.current_pdf = pdf_name
                st.rerun()

        with col2:

            if st.button(
                "❌",
                key=f"delete_{pdf_name}"
            ):

                if pdf_name in st.session_state.pdf_chats:
                    del st.session_state.pdf_chats[pdf_name]

                if pdf_name in st.session_state.pdf_dbs:
                    del st.session_state.pdf_dbs[pdf_name]

                pdf_file = os.path.join(
                    "uploads",
                    pdf_name
                )

                if os.path.exists(pdf_file):
                    os.remove(pdf_file)

                if st.session_state.current_pdf == pdf_name:
                    st.session_state.current_pdf = None

                st.rerun()
    if st.button("➕ New Chat"):

        if st.session_state.current_pdf:
            st.session_state.pdf_chats[
                st.session_state.current_pdf
            ] = []

        st.rerun()
    if st.session_state.current_pdf:

        st.divider()

        st.subheader("🕘 Questions")

        chats = st.session_state.pdf_chats.get(
            st.session_state.current_pdf,
            []
        )

        for msg in chats:

            if msg["question"].lower() not in [
                "hi",
                "hii",
                "hiii",
                "hello",
                "hey"
            ]:
                st.caption(
                    f"• {msg['question']}"
                )
    st.divider()

    if st.session_state.current_pdf:

        chat_text = ""

        chats = st.session_state.pdf_chats.get(
            st.session_state.current_pdf,
            []
        )

        for msg in chats:

            chat_text += f"Q: {msg['question']}\n"
            chat_text += f"A: {msg['answer']}\n\n"

        st.download_button(
            label="📥 Export Chat",
            data=chat_text,
            file_name=f"{st.session_state.current_pdf}_chat.txt",
            mime="text/plain"
        )

# ----------------------------------
# Upload PDF
# ----------------------------------

if uploaded_file:

    os.makedirs("uploads", exist_ok=True)
    os.makedirs("chroma_db", exist_ok=True)

    pdf_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    st.info(
        f"📄 Currently chatting with: {uploaded_file.name}"
    )

    # ----------------------------------
    # New PDF Uploaded
    # ----------------------------------
    current_pdf = uploaded_file.name

    if st.session_state.current_pdf != current_pdf:

        st.session_state.current_pdf = current_pdf

        # Reset vector database
        st.session_state.db = None

        # Clear previous chat
        st.session_state.messages = []

    # ----------------------------------
    # Load PDF
    # ----------------------------------
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    st.info(
        f"📑 PDF contains {len(documents)} pages"
    )

    # ----------------------------------
    # Split PDF
    # ----------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(
        documents
    )

    # ----------------------------------
    # Create Vector Database Once
    # ----------------------------------
    if current_pdf not in st.session_state.pdf_dbs:

        with st.spinner(
            "Creating embeddings..."
        ):

            embeddings = OllamaEmbeddings(
                model="nomic-embed-text"
            )

            st.session_state.pdf_dbs[current_pdf] = Chroma.from_documents(
                chunks,
                embeddings,
                persist_directory=f"chroma_db/{current_pdf}"
            )

    db = st.session_state.pdf_dbs[current_pdf]

    # ----------------------------------
    # Display Chat History
    # ----------------------------------
    messages = st.session_state.pdf_chats.get(
        st.session_state.current_pdf,
        []
    )

    for msg in messages:

        with st.chat_message("user"):
            st.write(msg["question"])

        with st.chat_message("assistant"):
            st.write(msg["answer"])

            if "pages" in msg:
                st.caption(
                    "📄 Source Pages: "
                    + ", ".join(
                        str(page)
                        for page in msg["pages"]
                    )
                )

    # ----------------------------------
    # Chat Input
    # ----------------------------------
    question = st.chat_input(
        "Ask anything about the PDF..."
    )

    if question:

        docs = db.similarity_search(
            question,
            k=5
        )

        context = "\n".join(
            [
                doc.page_content
                for doc in docs
            ]
        )

        # ----------------------------------
        # Retrieved Context
        # ----------------------------------
        with st.expander(
            "🔍 Retrieved Context"
        ):

            for i, doc in enumerate(docs):

                st.markdown(
                    f"### Chunk {i + 1}"
                )

                st.write(
                    doc.page_content[:500]
                )

        # ----------------------------------
        # Source Pages
        # ----------------------------------
        pages = set()

        for doc in docs:

            page = doc.metadata.get(
                "page",
                None
            )

            if page is not None:
                pages.add(page + 1)

        # ----------------------------------
        # LLM
        # ----------------------------------
        llm = OllamaLLM(
            model="qwen2.5:1.5b"
        )

        prompt = f"""
You are a helpful PDF assistant.


If the user asks about the PDF,
answer using the provided context.

If the answer is not present in the PDF,
reply:

Information not found in the PDF.

If the user is greeting you
(hello, hi, hiii, hey),
respond naturally.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner(
            "Generating answer..."
        ):
            with st.chat_message("assistant"):
                placeholder = st.empty()

                response = ""

                for chunk in llm.stream(prompt):

                    response += chunk

                    placeholder.markdown(
                        response + "▌"
                    )

                placeholder.markdown(
                    response
                )

                answer = response

        # ----------------------------------
        # Save Chat
        # ----------------------------------
        current_pdf = st.session_state.current_pdf

        if current_pdf not in st.session_state.pdf_chats:
            st.session_state.pdf_chats[current_pdf] = []

        st.session_state.pdf_chats[current_pdf].append(
            {
                "question": question,
                "answer": answer,
                "pages": sorted(list(pages))
            }
        )
        with open(
            "chat_history.json",
            "w"
        ) as f:

            json.dump(
                st.session_state.pdf_chats,
                f,
                indent=4
            )

        # Refresh UI immediately
        st.rerun()

