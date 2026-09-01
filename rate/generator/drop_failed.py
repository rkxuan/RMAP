import os
import json

from rate.environment.tools.reader.readers import JSONLReader


def drop_failed(
    domain: str,
    model_name: str,
    save_folder_path: str,
):
    save_file_path = os.path.join(save_folder_path, domain, model_name + "_train_dynamic.jsonl")

    if not os.path.exists(save_file_path):
        print(f"There is no file in {save_file_path}")
        return

    dataset = JSONLReader.parse_file(save_file_path)
    valid_dataset = [data for data in dataset if data["query"] is not None]
    
    with open(save_file_path, "w", encoding="utf-8") as f:
        for valid_data in valid_dataset:
            json.dump(valid_data, f, ensure_ascii=False)
            f.write("\n")