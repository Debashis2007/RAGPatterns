# Multi-Step RAG

**Description:**
Retrieve, generate a follow-up query, retrieve again, repeat as needed. Useful for complex or multi-hop questions.

**Use Case:**
Complex question answering, iterative clarification.

**Code Example:**
```python
from langchain.chains import ConversationalRetrievalChain
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
chain = ConversationalRetrievalChain.from_llm(llm, retriever)
chat_history = []
query = "Explain quantum computing in simple terms."
result = chain({"question": query, "chat_history": chat_history})
print(result["answer"])
```
