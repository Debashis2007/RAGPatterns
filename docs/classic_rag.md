# Classic RAG

**Description:**
Retrieve relevant documents for a query, then generate an answer using both the query and retrieved docs.

**Use Case:**
General question answering from a knowledge base.

**Code Example:**
```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
query = "What is quantum computing?"
result = rag_chain.run(query)
print(result)
```
