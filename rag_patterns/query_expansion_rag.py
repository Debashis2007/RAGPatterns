"""
RAG with Query Expansion
"""
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

# Example setup
def expand_query(query):
    # Dummy expansion: add synonym
    if "heart attack" in query:
        return query + " myocardial infarction"
    return query

docs = ["A myocardial infarction is also known as a heart attack..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()

query = "What is a heart attack?"
expanded_query = expand_query(query)

rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
result = rag_chain.run(expanded_query)
print(result)
