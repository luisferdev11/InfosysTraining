## Humanized Research Paper Generator

### **Objective**

- Build an AI system that:
  - Generates research-style content using **RAG + Agent**
  - Converts it into **human-like, natural writing** (not robotic AI text)

### **Problem Statement**

- Create an **AI Research Writing Assistant** that:
- Takes a **topic or query**
- Retrieves information using:
  - RAG (PDFs / documents)
  - Wikipedia / Web / Arxiv
- Generates a **research-style draft**
- Passes it through a **Humanizer Agent** that:
  - Improves readability
  - Adds natural tone
  - Reduces “AI-like” patterns

So, the task is the following, we have to enter a Topic, and optionally we can upload specific documents. Then the agent has to look for more information, trough wikipedia, web, and preferrably from arxivo to get more documents and store the most relevant. Then with RAG the agent has to generate a human-like, natural writting paper that has never seen before. There has to be a complete structure of a JCR paper, and be ready to double check.
