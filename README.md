# 📄 PDF RAG (Retrieval-Augmented Generation)

A Streamlit app that allows you to **upload a PDF** and then ask **questions** about its content using **LangChain + Google Gemini + FAISS**.  
This app uses **embeddings** to store chunks of your document and retrieves the most relevant ones to answer queries.

---

## ✨ Features
- 📂 Upload any PDF file  
- 🔍 Ask natural language questions about the PDF  
- 🧠 Uses **HuggingFace sentence-transformers** for embeddings  
- ⚡ Vector database powered by **FAISS**  
- 🤖 LLM powered by **Google Gemini** (via LangChain)  
- 🎨 Simple web UI with **Streamlit**  

---

## 🛠️ Tech Stack
- [Python 3.10+](https://www.python.org/)  
- [Streamlit](https://streamlit.io/) (frontend)  
- [LangChain](https://www.langchain.com/) (RAG pipeline)  
- [HuggingFace Transformers](https://huggingface.co/) (embeddings)  
- [FAISS](https://github.com/facebookresearch/faiss) (vector search)  
- [Google Gemini](https://ai.google.dev/) (LLM backend)  

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/keshavnirwan/pdf_RAG.git
cd pdf_RAG

2️⃣ Create Virtual Environment
python -m venv .venv
.\.venv\Scripts\activate   # On Windows
source .venv/bin/activate  # On Mac/Linux

3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Add API Key
Create a .env file in the project root and add:

ini
Copy
Edit
GOOGLE_API_KEY=your_gemini_api_key_here
5️⃣ Run the App
bash
Copy
Edit
streamlit run app.py
