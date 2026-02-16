# RAG with Structured Data Retrieval

**Description:**
Retrieve from databases, tables, or knowledge graphs, not just text.

**Use Case:**
Answering questions that require structured data (e.g., SQL databases).

**Code Example:**
```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.retrievers import SQLDatabaseRetriever
from langchain.sql_database import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///example.db")
retriever = SQLDatabaseRetriever(database=db)
llm = OpenAI()
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
query = "What is the population of France?"
result = rag_chain.run(query)
print(result)
```
