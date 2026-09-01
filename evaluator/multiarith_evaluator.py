import os
import json
import math
import time
import torch
import asyncio
import shortuuid
import numpy as np
import pandas as pd
from tqdm import tqdm
from copy import deepcopy
from typing import Iterable, Optional, Iterator, Union, Literal, List, Dict, Tuple, Any

from rate.system import System, Agent, Message
from rate.utils.log import result_logger
from rate.utils.globals import PromptTokens, CompletionTokens
from evaluator.accuracy import Accuracy
from dataset.multiarith.multiarith_dataset import multiarith_get_predict, record_to_system_input

class Evaluator():
    def __init__(
        self,
        system: System,
        logger: result_logger,
        train_dataset: List,
        val_dataset: List,
    ) -> None:

        self._system: System = system
        self._logger = logger
        self._train_dataset: List = train_dataset
        self._val_dataset: List = val_dataset

    async def evaluate_system(
        self,
        limit_questions: Optional[int] = None,
        batch_size: int = 4,
    ) -> float:
        assert self._system is not None
        dataset = self._val_dataset
        print(f"Evaluating system on multiarith split val")

        edgelist = None
        CompletionTokens.instance().reset()
        PromptTokens.instance().reset()
        accuracy = Accuracy()

        def eval_loader(batch_size: int) -> Iterator[List[Any]]:
            records = []
            for i_record, record in enumerate(dataset):
                if limit_questions is not None:
                    if i_record >= limit_questions:
                        break
                records.append(record)
                if len(records) >= batch_size:
                    yield records
                    records = []
            if len(records) > 0:
                yield records
            return

        data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
        num_batches = int(math.ceil(data_len / batch_size))

        total_time = 0
        for i_batch, record_batch in enumerate(eval_loader(batch_size=batch_size)):
            self._system.flush_memory()
            print(f"Evaluation batch: {i_batch+1}/{num_batches}", end=" | ")
            start_ts = time.time()
            tasks = []
            for record in record_batch:
                #if structure == 'RandomConnectedSystem':
                #    edgelist = self._system.connection_dist.realize_random()
                #assert edgelist is not None, "edgelist is None"

                raw_inputs = record_to_system_input(record)
                tasks.append(self._system.arun(raw_inputs))

            answers_batch = await asyncio.gather(*tasks)
            batch_time = time.time() - start_ts
            print("time: {:.3f}".format(batch_time), end=" | ")
            total_time += batch_time
            for answers, record in zip(answers_batch, record_batch):
                answer = multiarith_get_predict(answers)
                # print("system answer:", answer)
                correct_answer = record["answer"]
                # print("Correct answer:", correct_answer)
                accuracy.math_update(answer, correct_answer)
            accuracy.print()

        print("Done!")
        accuracy = accuracy.get()
        self._logger.get_eval_accuracy(accuracy)
        self._logger.get_eval_time(total_time)
        return accuracy

    def evaluate_answer(
        self,
        answer: List[Message],
        record: Any,
    )->Tuple[int, str]:
        answer = multiarith_get_predict(answer)
        correct_answer = record["answer"]
        return int(float(answer) == float(correct_answer)), f"Ground Truth is {correct_answer}, but give {answer}."

    def record_to_input(
        self,
        record: Any,
    )-> Message:
        return record_to_system_input(record)