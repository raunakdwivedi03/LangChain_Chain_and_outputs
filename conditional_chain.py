from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda,RunnableBranch
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv() 

# Models
model1 = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.7,
    max_new_tokens=300
)
parser=StrOutputParser()

class Feedback(BaseModel):
    sentiment:Literal['positive' , 'negative'] = Field(description='give the sentiment of feedback ')

parser2=PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive or negative \n{feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction' : parser2.get_format_instructions()}
)

classifier_chain= prompt1 | model1 | parser2

prompt2=PromptTemplate(
    template='write an appropriate response to this positive feedback \n {feedback }',
    input_variables=['feedback']
)
prompt3=PromptTemplate(
    template='write an appropriate response to this positive feedback \n {feedback }',
    input_variables=['feedback']
)

branch_chain=RunnableParallel(
    (lambda x:x['sentiment']== 'positive',prompt2 | model1 |parser),
    (lambda x:x['sentiment']== 'neagtive',prompt3 | model1 |parser),  
    RunnableLambda(lambda x:"could not point sentiment"),
)

chain=classifier_chain | branch_chain

result= chain.invoke({'feedback':'this is a terrible phone'})

print(result)

chain.get_graph().print_ascii()




