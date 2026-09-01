#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re
import traceback
from copy import deepcopy
from collections import defaultdict, Counter
from typing import List, Any, Optional

from rate.llm.format import LLM_Message
from rate.system import Operation, Message
from rate.environment.prompt import PromptSetRegistry, PromptSet
from rate.llm import LLMRegistry, LLM
from rate.environment.operations.operation_registry import OperationRegistry


@OperationRegistry.register("CodeTesting")
class CodeTesting(Operation):
    def __init__(
        self,
        domain: str,
        model_name: Optional[str] = None,
        operation_description: str = "Address the given code writing problem.",
    ):
        super().__init__(operation_description)
        self.domain = domain
        self.llm = LLMRegistry.get(model_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    @property
    def operation_name(self):
        return self.__class__.__name__

    async def _execute(
        self,
        raw_inputs: Message,
        neighbor_messages: List[Message],
        **kwargs
    ):
        role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
        agent_role = self.prompt_set.get_role(self.agent_role)
        constraint = self.prompt_set.get_thought_constraint(self.agent_role)
        prompt = self.prompt_set.get_message_prompt(
            raw_inputs=raw_inputs, 
            neighbor_messages=neighbor_messages,
            role=self.agent_role
        )

        llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                       LLM_Message(role="user", content=prompt)]
        response = await self.llm.agen(llm_message)

        pattern = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
        code_blocks = pattern.findall(response)
        execution_results = ""
        for idx, code in enumerate(code_blocks, start=1):
            try:
                namespace = {}
                exec(code, namespace)
                execution_results = f"Code:\n{code}\nResult:\nPassed the test cases.\n"
                break
            except Exception as e:
                #execution_results += f"Code {idx}:\n{code}\nResult:\nFailed with error < {e} >\n"
                full_tb = traceback.format_exc()
                err_lineno = None
                err_line_content = ""
                all_line_matches = re.findall(r'File "<string>", line (\d+)', full_tb)
                if all_line_matches:
                    err_lineno = int(all_line_matches[-1])
                    code_lines = code.splitlines()
                    if 1 <= err_lineno <= len(code_lines):
                        err_line_content = code_lines[err_lineno - 1].strip()

                execution_results += (
                    f"Code {idx}:\n{code}\n"
                    f"Result:\nFailed with error <{type(e).__name__}>\n"
                    f"Error line number in code block: {err_lineno}\n"
                    f"Failed line: {err_line_content}\n\n"
                )
        #print("role_prompt:", role_prompt)
        #print("constraint:", constraint)
        #print("prompt:", prompt)
        #print("response:", response)
        #print("execution_results:", execution_results)
        #raise ValueError("check")
        if not execution_results:
            return [Message(0, self.agent_id, agent_role, self.id, raw_inputs.task, response)]
        else:
            return [Message(0, self.agent_id, agent_role, self.id, raw_inputs.task, execution_results)]
            



