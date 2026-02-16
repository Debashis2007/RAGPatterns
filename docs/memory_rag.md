# RAG with Memory/Conversational Context

**Description:**
Retrieve not just from a static corpus, but also from previous conversation turns or user history.

**Use Case:**
Chatbots, assistants, or any system needing context from prior interactions.

**Code Example:**
```python
from langchain.chains import ConversationalRetrievalChain
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.memory import ConversationBufferMemory

docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
chain = ConversationalRetrievalChain.from_llm(llm, retriever, memory=memory)
query = "What is quantum computing?"
result = chain({"question": query, "chat_history": []})
print(result["answer"])
```
