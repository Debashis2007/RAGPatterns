"""
RAG with Fusion-in-Decoder (FiD)
"""
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

# Example setup (FiD is a model architecture, but we can simulate passage fusion)
docs = ["Passage 1 about quantum computing...", "Passage 2 with more details..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()

rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

query = "Explain quantum computing using all available information."
result = rag_chain.run(query)
print(result)
