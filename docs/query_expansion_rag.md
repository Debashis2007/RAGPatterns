# RAG with Query Expansion

**Description:**
Expand the user’s query (e.g., with synonyms or related terms) before retrieval to improve recall.

**Use Case:**
Improving retrieval for queries with synonyms or domain-specific terms.

**Code Example:**
```python
def expand_query(query):
    if "heart attack" in query:
        return query + " myocardial infarction"
    return query
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

docs = ["A myocardial infarction is also known as a heart attack..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
query = "What is a heart attack?"
expanded_query = expand_query(query)
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
result = rag_chain.run(expanded_query)
print(result)
```
