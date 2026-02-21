from langchain_huggingface import ChatHuggingFace
from dotenv import load_dotenv 
from typing import TypedDict,Annotated,Optional,List,Literal
from pydantic import BaseModel,Field

load_dotenv()

model=ChatHuggingFace()

#schema
class Review(BaseModel):
    
    key_themes:list[str]=Field(description="write down all the keys themes discussed in the review in a list ")
    summary:str =Field(description="A brief summary of the review")
    sentiment:Literal['pos','neg']=Field(description="Return sentiment of the review either neagtive , positive or neutral")
    pros:Optional[list[str]]=Field(default=None,description="Write down all the pros inside a list ")
    cons:Optional[list[str]]=Field(default=None,description="Write down all the cons inside a list ")
    name:Optional[str]=Field(default=None,description="Write the name of the reviewer")
    
    
structured_model=model.with_structured_output(Review)

result=structured_model.invoke("""I’ve been using this product for a few weeks
             now, and it has exceeded my expectations.
             The quality is impressive, it’s easy to use,
             and it delivers exactly what it promises. 
             There’s slight room for improvement, but overall 
             it’s definitely worth the price. I would recommend it to 
             anyone looking for
             something reliable and efficient.
             Pros:
✔️ Easy to use
✔️ Good quality and durability
✔️ Value for money
✔️ Reliable performance

Cons:
❌ Slightly expensive compared to alternatives
❌ Limited advanced features
""")

print(result.name)

