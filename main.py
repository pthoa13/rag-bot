from backend.app.services.llm.llm_factory import LLMFactory

def main():
    llm = LLMFactory.create()
    response = llm.invoke("What is RAG?")
    print(response)

if __name__ == "__main__":
    main()
