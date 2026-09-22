import os
import torch
import random
import asyncio
import argparse
import datetime
from typing import Union, Literal, Optional

from rmap.system import System
from rmap.trainer import Trainer, Post_Trainer
from rmap.lm import Language_Model
from rmap.generator import Generator
from rmap.utils.log import result_logger
from rmap.utils.const import SELF_ROOT
from rmap.utils.str2bool import str2bool
from rmap.utils.globals import PromptTokens, CompletionTokens
from rmap.environment.tools.reader.readers import JSONLReader
from evaluator.gsm8k_evaluator import Evaluator
from dataset.gsm8k.gsm8k_dataset import gsm_data_process

def parse_args():
    parser = argparse.ArgumentParser(description="Process some parameters.")
    parser.add_argument('--batch_size', type=int, default=4,
                        help="The batch size of train and eval. Default 4")
    parser.add_argument('--model_name', type=str, default='gpt-4o-mini',
                        help="Model name, None runs the default ChatGPT4.")
    parser.add_argument('--lm_name', type=str, default='MiniLM',
                        help="language model to embed texts.")
    parser.add_argument('--domain', type=str, default="gsm8k",
                        help="Domain (the same as dataset name), default 'gsm8k'")
    parser.add_argument('--draw', type=str2bool, default=False,
                        help="visualize the topology or not")
    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Set for a quick debug cycle")
    parser.add_argument('--lr', type=float, default=0.001,
                        help='The learning rate for optimization')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='The label smoothing for optimization')
    parser.add_argument('--epochs', type=int, default=200,
                        help="The number of optimization iterations. Default 200.")
    parser.add_argument("--post_rl", type=str2bool, default=False,
                        help="Whether use post-training with RL.")
    parser.add_argument('--post_lr', type=float, default=1e-4,
                        help="The learning rate for post-training. Default 1e-4.")
    parser.add_argument('--nstep', type=int, default=20,
                        help="The number of steps for post-training. Default 20.")
    parser.add_argument('--ngroup', type=int, default=8,
                        help="The number of groups for post-training. Default 8.")
    parser.add_argument('--ntrajectory', type=int, default=8,
                        help="The number of trajectories for post-training. Default 8 and must be larger than 1.")
    parser.add_argument('--agent_semantic', type=str, default='full',
                        choices=['full', 'wo_running', 'wo_topo'],
                        help="The type of topology among agents")
    parser.add_argument('--max_length', type=int, default=8,
                        help="The maximum length of the topology. Default 8.")
    args = parser.parse_args()
    return args


async def main():
    datetime_str = datetime.datetime.now().strftime("%m-%d-%H-%M")
    agent_names = ["Inspector", "MathSolver", "MathematicalAnalyst", "MathProgrammingExpert"]
    args = parse_args()
    draw = args.draw
    debug = args.debug
    model_name = args.model_name
    lm_name = args.lm_name
    domain = args.domain
    logger = result_logger("run_gsm8k", datetime_str, vars(args))
    batch_size = 1 if debug else args.batch_size
    epochs = 50 if debug else args.epochs
    lr = args.lr
    post_rl = args.post_rl
    post_lr = args.post_lr
    nstep = 2 if debug else args.nstep
    ngroup = 2 if debug else args.ngroup
    ntrajectory = 2 if debug else args.ntrajectory
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    label_smoothing = args.label_smoothing
    agent_semantic = args.agent_semantic
    max_length = args.max_length
    dataset_save_folder_path = os.path.join(SELF_ROOT, "dataset")
    model_save_folder_path = os.path.join(SELF_ROOT, "model")
    if not os.path.exists(model_save_folder_path):
        os.makedirs(model_save_folder_path)

    dataset_path = os.path.join(dataset_save_folder_path, "gsm8k/gsm8k.jsonl")
    dataset = JSONLReader.parse_file(dataset_path)
    dataset = gsm_data_process(dataset)
    split_index = int(len(dataset) * 0.9)
    train_dataset = dataset[:split_index]
    val_dataset = dataset[split_index:]
    limit_questions = 2 if debug else len(val_dataset)

    system = System(
        domain=domain,
        agent_names=agent_names,
        model_name=model_name,
        final_agent_class="SystemDecision",
        agent_semantic=agent_semantic,
        max_length=max_length,
        device=device
    )

    evaluator = Evaluator(
        system=system,
        logger=logger,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )

    enc_path = os.path.join(model_save_folder_path, lm_name + "_" + agent_semantic + "_agent_encoder.pth")
    leaf_pred_path = os.path.join(model_save_folder_path, lm_name + "_" + agent_semantic + "_leaf_predictor.pth")
    link_pred_path = os.path.join(model_save_folder_path, lm_name + "_" + agent_semantic + "_link_predictor.pth")

    if os.path.exists(enc_path) and os.path.exists(leaf_pred_path) and os.path.exists(link_pred_path):
        agent_encoder = torch.load(enc_path).to(device)
        leaf_predictor = torch.load(leaf_pred_path).to(device)
        link_predictor = torch.load(link_pred_path).to(device)
        lm = Language_Model(lm_name, device=device)

    else:
        generator = Generator(
            domain=domain,
            system=system,
            agent_names=agent_names,
            model_name=model_name,
            final_agent_class="SystemDecision",
            save_folder_path=dataset_save_folder_path,
            evaluator=evaluator,
        )

        await generator.generate_systems(train_dataset[:200])
        dataset_file_path = os.path.join(dataset_save_folder_path, domain, model_name + "_train_dynamic.jsonl")
        datas = JSONLReader.parse_file(dataset_file_path)
        datas = [data for data in datas if data["query"] is not None]

        trainer = Trainer(
            datas=datas,
            domain=domain,
            agent_names=agent_names,
            final_agent_class="SystemDecision",
            lm_name=lm_name,
            save_folder_path=model_save_folder_path,
            logger=logger,

            lr=lr,
            label_smoothing=label_smoothing,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            agent_semantic=agent_semantic,
        )
        trainer.train()

        agent_encoder = torch.load(enc_path).to(device)
        leaf_predictor = torch.load(leaf_pred_path).to(device)
        link_predictor = torch.load(link_pred_path).to(device)
        lm = trainer.lm

    if post_rl:
        # Post_Trainer (sagent_encoder=None) saves state dicts with "_False_" prefix
        post_denc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_False_dagent_encoder.pth")
        post_leaf_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_False_leaf_predictor.pth")

        if not os.path.exists(post_denc_path):
            post_trainer = Post_Trainer(
                system=system,
                lm=lm,
                dagent_encoder=agent_encoder,
                sagent_encoder=None,
                leaf_predictor=leaf_predictor,
                link_predictor=link_predictor,
                train_dataset=train_dataset,
                evaluator=evaluator,
                save_folder_path=model_save_folder_path,
                logger=logger,
                nstep=nstep,
                ngroup=ngroup,
                ntrajectory=ntrajectory,
                lr=post_lr,
                device=device,
            )

            await post_trainer.train()

        agent_encoder.load_state_dict(torch.load(post_denc_path, map_location=device))
        leaf_predictor.load_state_dict(torch.load(post_leaf_pred_path, map_location=device))

    system = evaluator.system
    system.lm = lm
    system.agent_encoder = agent_encoder
    system.leaf_predictor = leaf_predictor
    system.link_predictor = link_predictor

    score = await evaluator.evaluate_system(
        limit_questions=limit_questions,
        batch_size=batch_size,
    )

    print(f"Score: {score}")
    avg_completion_tokens = CompletionTokens.instance().value / (limit_questions)
    avg_prompt_tokens = PromptTokens.instance().value / (limit_questions)
    logger.get_tokens(avg_prompt_tokens + avg_completion_tokens)

    if draw and system:
        system.display_topology(system.tasks[0], "run_gsm8k", datetime_str)

    if not debug:
        logger.output2txt()

if __name__ == "__main__":
    asyncio.run(main())
