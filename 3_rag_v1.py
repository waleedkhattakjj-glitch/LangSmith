# pip install -U langchain langchain-openai langchain-community faiss-cpu pypdf python-dotenv

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
os.environ['LANGCHAIN_PROJECT'] = 'RAG 1'
load_dotenv() 

PDF_PATH = "new data.pdf" 

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()  

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)

# 3) Embed + index
emb = OllamaEmbeddings(model="bge-m3:567m")
vs = FAISS.from_documents(splits, emb)
retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# 5) Chain
model = ChatGoogleGenerativeAI(model = 'gemini-3.1-flash-lite')
def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

chain = (
    {"context": retriever | RunnableLambda(format_docs), 
     "question": RunnablePassthrough()}
    | prompt 
    | model 
    | StrOutputParser()
)

# 6) Ask questions
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
while True:
    q = input("\nQ: ")
    ans = chain.invoke(q.strip())
    print("\nA:", ans)
