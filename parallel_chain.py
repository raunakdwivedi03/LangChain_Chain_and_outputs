from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

# Models
model1 = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.7,
    max_new_tokens=300
)

model2 = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.7,
    max_new_tokens=300
)

# Prompts
prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text \n{text}",
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template="generate a 5 short quizz questions from the following text \n{text}",
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template="merge the provided notes and quizz into a single document \n notes --> {notes} and quizz --> {quizz}",
    input_variables=['notes', 'quizz']
)

parser = StrOutputParser()

## building chain in 2 parts 

## parallel chain 
parallel_chain = RunnableParallel(
    notes=prompt1 | model1 | parser,
    quizz=prompt2 | model2 | parser
)

# merging chain
merge_chain = prompt3 | model1 | parser 

# final chain = merge chain + parallel chain 
chain = parallel_chain | merge_chain

text = """
Artificial Intelligence (AI) is a field of computer science that focuses on creating systems capable of performing tasks that normally require human intelligence.
These tasks include learning from data, reasoning, problem-solving, and understanding language.
AI is commonly used in applications such as chatbots, recommendation systems, virtual assistants, and healthcare diagnostics.
Machine Learning is a subset of AI that enables systems to improve automatically through experience.
"""

result = chain.invoke({'text': text})

print(result)

chain.get_graph().print_ascii()