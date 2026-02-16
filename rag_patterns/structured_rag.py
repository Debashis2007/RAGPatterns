"""
RAG with Structured Data Retrieval
"""
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.retrievers import SQLDatabaseRetriever
from langchain.sql_database import SQLDatabase

# Example setup (replace with your own DB)
db = SQLDatabase.from_uri("sqlite:///example.db")
retriever = SQLDatabaseRetriever(database=db)
llm = OpenAI()

rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

query = "What is the population of France?"
result = rag_chain.run(query)
print(result)
