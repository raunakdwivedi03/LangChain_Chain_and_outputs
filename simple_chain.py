from langchain_huggingface import HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Prompt template
prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
)

# Mistral model (FREE, FAST, NO DOWNLOAD)
model = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.7,
    max_new_tokens=300
)

# Output parser
parser = StrOutputParser()

# Chain
chain = prompt | model | parser

# Invoke once
result = chain.invoke({"topic": "cricket"})

print(result)