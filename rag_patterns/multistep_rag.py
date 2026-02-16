"""
RAG with Multi-Step Retrieval (Iterative/Chained)
"""
from langchain.chains import ConversationalRetrievalChain
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

# Example setup
docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()

chain = ConversationalRetrievalChain.from_llm(llm, retriever)

chat_history = []
query = "Explain quantum computing in simple terms."
result = chain({"question": query, "chat_history": chat_history})
print(result["answer"])
