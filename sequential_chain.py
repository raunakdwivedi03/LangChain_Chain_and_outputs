from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

prompt1=PromptTemplate(
    template='Generate a detailed report on a {topic}',
    input_variables=['topic'],
)
prompt2=PromptTemplate(
    template='Generate a 5 pointer summary from the following test \n {text}',
    input_variables=['text'],
    
)

model= ChatHuggingFace()

parser=StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser # this is the sequential chain 

result=chain.invoke({'topic':'Unemployment in india'})

print(result)

# for showing how the structure is showing 

chain.get_graph().print_ascii()