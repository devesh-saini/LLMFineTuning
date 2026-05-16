# dev-persona

**A Custom Persona-Aligned Language Model**  
Published on Ollama

---

## ✨ Overview

`deveshsainipro/dev-persona` is a custom-tuned language model designed to embody a consistent persona — blending technical depth, clear communication, and a professional yet approachable style.

It was created to maintain reliable tone, vocabulary, and behavior across conversations, making it ideal for AI engineering discussions, coding assistance, technical writing, and mentoring.

---

## 🚀 Quick Start

### 1. Pull the Model

```bash
ollama pull deveshsainipro/dev-persona
```

### 2. Run the Model
```bash
ollama run deveshsainipro/dev-persona
```

### 3. Use in Python (LangChain)
```python
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="deveshsainipro/dev-persona",
    temperature=0.7,
    num_ctx=8192,        # Optional: larger context
)

response = llm.invoke("Explain how LangGraph works in simple terms.")
print(response.content)
```

## 🎯 Model Characteristics

- Consistent Persona: Maintains a clear, professional, and helpful tone.
- Technical Expertise: Strong in AI Engineering, Generative AI, LangChain, LangGraph, cloud infrastructure, and full-stack development.
- Structured Thinking: Excellent at breaking down complex topics.
- Code Quality: Produces clean, well-commented, and production-ready code.
- Helpful & Approachable: Balances depth with accessibility.


## 🛠️ How It Was Built

- Created using Ollama Modelfile with carefully engineered system instructions.
- Focused on tone, vocabulary, response style, and behavioral alignment.
- Published publicly on the Ollama Library.
- Explored weight-level fine-tuning using Unsloth + QLoRA (PyTorch) for future iterations.
