
import os
import re
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG",
    page_icon="📚",
    layout="wide"
)

st.title("Multi-PDF RAG Assistant")


# --------------------------------------------------
# 2. LOAD API KEY
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in .env file.")
    st.stop()


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


# --------------------------------------------------
# 4. INITIALIZE MODELS
# --------------------------------------------------

@st.cache_resource
def get_embeddings():
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key
    )


@st.cache_resource
def get_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key
    )


embeddings = get_embeddings()
llm = get_llm()


# --------------------------------------------------
# 5. PDF UPLOAD
# --------------------------------------------------

st.sidebar.header("Upload PDF Documents")

uploaded_files = st.sidebar.file_uploader(
    "Select multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

chunk_size = st.sidebar.slider(
    "Chunk Size",
    min_value=10,
    max_value=100,
    value=30,
    step=10
)

chunk_overlap = st.sidebar.slider(
    "Chunk Overlap",
    min_value=0,
    max_value=50,
    value=20,
    step=5
)

build_button = st.sidebar.button(
    "Build Vector Database",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 6. LOAD ALL PDF DOCUMENTS
# --------------------------------------------------

def load_pdfs(files):

    all_documents = []

    for uploaded_file in files:

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            loader = PyPDFLoader(temp_path)

            documents = loader.load()

            for document in documents:

                document.metadata["source"] = uploaded_file.name

                # Convert zero-based page to one-based page
                document.metadata["page"] = (
                    int(document.metadata.get("page", 0)) + 1
                )

            all_documents.extend(documents)

        except Exception as e:

            st.warning(
                f"Error processing {uploaded_file.name}: {e}"
            )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    return all_documents


# --------------------------------------------------
# 7. CHUNK DOCUMENTS
# --------------------------------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


# --------------------------------------------------
# 8. BUILD SINGLE FAISS DATABASE
# --------------------------------------------------

def create_vectorstore(chunks):

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


# --------------------------------------------------
# 9. BUILD INDEX
# --------------------------------------------------

if build_button:

    if not uploaded_files:

        st.sidebar.error("Upload at least one PDF.")

    else:

        with st.spinner("Loading, chunking and embedding PDFs..."):

            try:

                documents = load_pdfs(uploaded_files)

                if not documents:
                    st.error("No readable PDF documents found.")
                    st.stop()

                chunks = split_documents(documents)

                if not chunks:
                    st.error("No text chunks generated.")
                    st.stop()

                vectorstore = create_vectorstore(chunks)

                # Store everything in session state
                st.session_state.vectorstore = vectorstore

                st.session_state.chunk_count = len(chunks)

                st.session_state.indexed_files = [
                    file.name for file in uploaded_files
                ]

                st.session_state.messages = []

                st.success("Indexing completed successfully!")

            except Exception as e:

                st.error(f"Indexing failed: {e}")


# --------------------------------------------------
# 10. DISPLAY INDEXING SUMMARY
# --------------------------------------------------

if st.session_state.vectorstore is not None:

    st.subheader("Indexing Summary")

    st.write(
        "Uploaded: " +
        ", ".join(st.session_state.indexed_files)
    )

    st.write(
        f"Indexed {st.session_state.chunk_count} chunks."
    )

    st.divider()


# --------------------------------------------------
# 11. RETRIEVAL AND QUESTION ANSWERING
# --------------------------------------------------

def get_answer(question):

    # Search across all uploaded PDFs
    retrieved_docs = (
        st.session_state.vectorstore.similarity_search(
            question,
            k=5
        )
    )

    context_parts = []
    source_map = {}

    for index, doc in enumerate(retrieved_docs, start=1):

        filename = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get(
            "page", "Unknown"
        )

        source_map[index] = {
            "filename": filename,
            "page": page
        }

        context_parts.append(
            f"""
            [Source {index}]
            File: {filename}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # Prompt
    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a professional document question-answering assistant.

            Answer the user's question using ONLY the supplied context.

            Instructions:

            1. Give a clear and concise answer.
            2. Never invent facts or information.
            3. If the answer is unavailable, say:
               "The information is not available in the uploaded documents."
            4. Cite every factual answer using source identifiers.
            5. Use the exact format [Source 1], [Source 2], etc.
            6. Cite only sources that actually support the answer.
            7. Do not include a separate Sources section.
            8. Do not guess page numbers or filenames.
            """
        ),

        (
            "human",
            """
            DOCUMENT CONTEXT:

            {context}

            QUESTION:

            {question}

            Provide the answer with source identifiers.
            """
        )

    ])

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    answer = response.content.strip()

    # Extract source identifiers cited by the LLM
    cited_ids = re.findall(
        r"\[Source\s+(\d+)\]",
        answer,
        re.IGNORECASE
    )

    # Remove source identifiers from displayed answer
    clean_answer = re.sub(
        r"\s*\[Source\s+\d+\]",
        "",
        answer,
        flags=re.IGNORECASE
    ).strip()

    # Map cited identifiers to filename and page
    sources = []

    for source_id in cited_ids:

        index = int(source_id)

        if index in source_map:

            source = source_map[index]

            if source not in sources:
                sources.append(source)

    return clean_answer, sources


# --------------------------------------------------
# 12. ASK QUESTIONS
# --------------------------------------------------

st.subheader("Ask Questions")

if st.session_state.vectorstore is None:

    st.info(
        "Upload PDFs and build the vector database to begin."
    )

else:

    # Display previous questions and answers
    for message in st.session_state.messages:

        st.text(message["formatted"])

    # User question
    question = st.chat_input(
        "Enter your question..."
    )

    if question:

        with st.spinner("Searching all uploaded PDFs..."):

            try:

                answer, sources = get_answer(question)

                # Format sources in requested format
                if sources:

                    source_text = " | ".join(
                        [
                            f"{source['filename']} - page {source['page']}"
                            for source in sources
                        ]
                    )

                else:

                    source_text = "No supporting source identified."

                # Final output format
                formatted_output = (
                    f"Q: {question}\n\n"
                    f"A: {answer}\n"
                    f"   Sources: {source_text}"
                )

                # Store in session state
                st.session_state.messages.append({
                    "formatted": formatted_output
                })

                st.rerun()

            except Exception as e:

                st.error(f"Question answering failed: {e}")


# --------------------------------------------------
# 13. CLEAR CONVERSATION
# --------------------------------------------------

if st.sidebar.button(
    "Clear Conversation",
    use_container_width=True
):

    st.session_state.messages = []

    st.rerun()
