from langchain_huggingface import ChatHuggingFace
from dotenv import load_dotenv 
from typing import TypedDict,Annotated,Optional,List,Literal

load_dotenv()

model=ChatHuggingFace()

#schema
class Review(TypedDict):
    
    key_themes:Annotated[list[str],"write down all the keys themes discussed in the review in a list "]
    summary :Annotated[str,"A brief summary of the review"]
    sentiment:Annotated[Literal["pos","neg"],"Return sentiment of the review either neagtive , positive or neutral"]
    pros: Annotated[Optional[list[str]],"Write down all the pros inside a list "]
    cons: Annotated[Optional[list[str]],"Write down all the cons inside a list "]
    name: Annotated[Optional[str],"Write the name of the reviewer"]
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

print(result)

