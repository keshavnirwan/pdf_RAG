import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
import tempfile
import os

os.environ["GOOGLE_API_KEY"] = "AIzaSyDD08vu63rBcq-9HdTC7SqAtGQPHExtwCc" 

st.title("📄 PDF Q&A with Gemini")

# 1. Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    # 2. Load and split
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    if not documents:
        st.error("❌ No text found in this PDF. Try another file.")
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        # 3. Embeddings + FAISS
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.from_documents(chunks, embeddings)
        retriever = db.as_retriever()

        # 4. Gemini LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.1)

        # 5. RetrievalQA Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

        # 6. Q&A
        query = st.text_input("Ask a question about the PDF:")
        if query:
            with st.spinner("Thinking..."):
                try:
                    result = qa_chain.invoke({"query": query})
                    st.write("**Answer:**", result["result"].strip())
                except Exception as e:
                    st.error(f"Error: {str(e)}")
else:
    st.info("👆 Upload a PDF to get started") 