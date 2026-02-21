from pydantic import BaseModel, EmailStr,Field
from typing import Optional

class Student(BaseModel):
    name: str = 'raunak'
    age: Optional[int] = None
    email: EmailStr
    cgpa:float=Field(gt=0,lt=10,default=5,description='A decimal value representing the cgpa of the students') #constraintts

new_student = {
    'age': 32,
    'email': 'abc@gmail.com',
    'cgpa': 50
}

student = Student(**new_student)

print(student)
print(type(student))
