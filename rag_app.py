
import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------
# 1. STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-PDF RAG Assistant")

st.write(
    "Upload multiple PDF documents and ask questions "
    "across all documents simultaneously."
)


# --------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 3. API KEY CONFIGURATION
# --------------------------------------------------
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OpenAI API key not found in .env file.")
    st.stop()
   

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
# 5. PDF UPLOAD SECTION
# --------------------------------------------------

st.sidebar.header("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

chunk_size = st.sidebar.slider(
    "Chunk Size",
    min_value=300,
    max_value=2000,
    value=1000,
    step=100
)

chunk_overlap = st.sidebar.slider(
    "Chunk Overlap",
    min_value=0,
    max_value=500,
    value=200,
    step=50
)

build_index = st.sidebar.button(
    "🚀 Build Vector Database",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 6. LOAD MULTIPLE PDF DOCUMENTS
# --------------------------------------------------

def load_pdfs(files):

    documents = []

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

            pdf_documents = loader.load()

            for document in pdf_documents:

                document.metadata["source"] = (
                    uploaded_file.name
                )

                # PyPDFLoader uses zero-based page numbers.
                document.metadata["page"] = (
                    int(document.metadata.get("page", 0)) + 1
                )

            documents.extend(pdf_documents)

        except Exception as e:

            st.warning(
                f"Could not process {uploaded_file.name}: {e}"
            )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    return documents


# --------------------------------------------------
# 7. CHUNK DOCUMENTS
# --------------------------------------------------

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# --------------------------------------------------
# 8. CREATE ONE FAISS VECTOR DATABASE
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

if build_index:

    if not uploaded_files:

        st.sidebar.error(
            "Please upload at least one PDF."
        )

    else:

        with st.spinner("Processing and indexing PDFs..."):

            try:

                # Load all PDFs
                documents = load_pdfs(uploaded_files)

                if not documents:
                    st.error(
                        "No readable PDF pages were found."
                    )
                    st.stop()

                # Split all documents together
                chunks = split_documents(documents)

                if not chunks:
                    st.error(
                        "No text chunks were generated."
                    )
                    st.stop()

                # Create a single vector database
                vectorstore = create_vectorstore(chunks)

                # Store in Streamlit session state
                st.session_state.vectorstore = vectorstore

                st.session_state.chunk_count = len(chunks)

                st.session_state.indexed_files = [
                    file.name for file in uploaded_files
                ]

                # Clear previous conversation
                st.session_state.messages = []

                st.success("Vector database built successfully!")

            except Exception as e:

                st.error(f"Indexing failed: {e}")


# --------------------------------------------------
# 10. DISPLAY INDEXING INFORMATION
# --------------------------------------------------

if st.session_state.vectorstore is not None:

    st.subheader("📊 Indexing Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Chunks Indexed",
            st.session_state.chunk_count
        )

    with col2:
        st.metric(
            "PDF Files Indexed",
            len(st.session_state.indexed_files)
        )

    with st.expander("View Indexed Documents"):

        for filename in st.session_state.indexed_files:
            st.write(f"📄 {filename}")


# --------------------------------------------------
# 11. RETRIEVAL AND QUESTION ANSWERING
# --------------------------------------------------

def get_answer(question):

    # Retrieve relevant chunks from ALL PDFs
    retrieved_docs = (
        st.session_state.vectorstore.similarity_search(
            question,
            k=5
        )
    )

    context_parts = []
    sources = []

    for index, doc in enumerate(retrieved_docs, start=1):

        filename = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get(
            "page", "Unknown"
        )

        context_parts.append(
            f"""
            [Source {index}]
            File: {filename}
            Page: {page}

            Content:
            {doc.page_content}
            """
        )

        sources.append({
            "filename": filename,
            "page": page,
            "content": doc.page_content
        })

    context = "\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a document-based question answering assistant.

            Answer questions using ONLY the supplied document context.

            Rules:
            1. Do not invent information.
            2. If the answer is not available in the context,
               clearly state that.
            3. Cite supporting information using [Source 1],
               [Source 2], etc.
            4. Preserve important facts and figures.
            5. If multiple documents contain relevant information,
               combine the information where appropriate.
            """
        ),
        (
            "human",
            """
            Document Context:

            {context}

            User Question:

            {question}

            Provide a clear and accurate answer with source citations.
            """
        )
    ])

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content, sources


# --------------------------------------------------
# 12. CHAT INTERFACE
# --------------------------------------------------

st.divider()

st.subheader("💬 Ask Questions Across Your PDFs")

if st.session_state.vectorstore is None:

    st.info(
        "Upload multiple PDFs and build the vector database "
        "to start asking questions."
    )

else:

    # Display conversation history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📚 View Answer Sources"):

                    for source in message["sources"]:

                        st.markdown(
                            f"""
                            **File:** {source['filename']}

                            **Page:** {source['page']}
                            """
                        )

    # Accept user question
    question = st.chat_input(
        "Ask a question about your uploaded PDFs..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching documents..."):

                try:

                    answer, sources = get_answer(question)

                    st.markdown(answer)

                    st.markdown("### 📚 Sources")

                    for i, source in enumerate(
                        sources, start=1
                    ):

                        st.markdown(
                            f"""
                            **[Source {i}]**

                            - File: `{source['filename']}`
                            - Page: {source['page']}
                            """
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(
                        f"Error generating answer: {e}"
                    )


# --------------------------------------------------
# 13. CLEAR CHAT
# --------------------------------------------------

if st.sidebar.button(
    "🗑️ Clear Conversation",
    use_container_width=True
):

    st.session_state.messages = []
    st.rerun()
