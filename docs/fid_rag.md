# RAG with Fusion-in-Decoder (FiD)

**Description:**
Feed multiple retrieved passages separately into the decoder, letting the model “fuse” information during generation. (Simulated here with standard RAG.)

**Use Case:**
Complex answers requiring synthesis from multiple sources.

**Code Example:**
```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

docs = ["Passage 1 about quantum computing...", "Passage 2 with more details..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
query = "Explain quantum computing using all available information."
result = rag_chain.run(query)
print(result)
```
