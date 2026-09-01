import re
from typing import List, Union, Literal, Iterator, Any

from rate.system import Message

def record_to_system_input(record):
    return Message(False, None, None, None, record["task"], None)

def ds1000_data_process(dataset):
    list_data_dict = []
    for data in dataset:
        task = data["prompt"]
        test = data["code_context"]
        task += "Test case:\n"   # I find if not tell model test case, the  output format is essentially invalid. 
        task += (
            test + '\n'
            + f'code = <generated solution>\n'
            + 'test_execution(code)\n'
            + ('test_string(code)\n'  if 'test_string(' in test else '\n')
        )

        list_data_dict.append({"task": task, "test": test})
    return list_data_dict

def ds1000_answer_process(answers:List[Message]):
    final_answer = ""
    for answer in answers:
        if not answer.EOF:
            final_answer = answer.textual_output

    final_answer = final_answer.lstrip("```python\n").rstrip("\n```")
    return final_answer