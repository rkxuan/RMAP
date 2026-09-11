import os
import torch
import random
import asyncio
import argparse
import datetime
from typing import Union, Literal, Optional

from rmap.system import System
from rmap.trainer import Trainer, Trainer_, Post_Trainer
from rmap.lm import Language_Model
from rmap.generator import Generator, drop_failed
from rmap.emb import AgentEncoder, AgentEncoder_, LeafPredictor, LinkPredictor
from rmap.utils.dataset_edge_static import dataset_edge_static
from rmap.utils.log import result_logger
from rmap.utils.const import SELF_ROOT
from rmap.utils.str2bool import str2bool
from rmap.utils.globals import PromptTokens, CompletionTokens
from rmap.utils.globals import Execution_Time, Encoding_Time
from rmap.utils.globals import Ageneration_Time, Lgeneration_Time
from rmap.utils.globals import Encoding_Memory, Ageneration_Memory, Lgeneration_Memory
from rmap.utils.get_module_memory import get_module_memory
from rmap.utils.filter_isomorphic_graphs import filtering_graphs
from rmap.environment.tools.reader.readers import JSONLReader
from evaluator.mbpp_evaluator import Evaluator
from dataset.mbpp.mbpp_dataset import mbpp_data_process

def parse_args():
    parser = argparse.ArgumentParser(description="Process some parameters.")
    parser.add_argument('--batch_size', type=int, default=4,
                        help="The batch size of train and eval. Default 4")
    parser.add_argument('--model_name', type=str, default='gpt-4o-mini',
                        help="Model name, None runs the default ChatGPT4.")
    parser.add_argument('--generator_model_name', type=str, default='gemini',
                        help="Model name, None runs the default ChatGPT4.")
    parser.add_argument('--lm_name', type=str, default='MiniLM',
                        help="language model to embed texts.")
    parser.add_argument('--domain', type=str, default="mbpp",
                        help="Domain (the same as dataset name), default 'mbpp'")
    parser.add_argument('--draw', type=str2bool, default=False,
                        help="visualize the topology or not")
    parser.add_argument('--debug', type=str2bool, default=False,
                        help="Set for a quick debug cycle")
    parser.add_argument('--predict_cross_layer', type=str2bool, default=True,
                        help="Whether predict connections between <t and t+1.")
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='The learning rate for optimization')
    parser.add_argument('--epochs', type=int, default=1000,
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
    parser.add_argument('--max_length', type=int, default=5,
                        help="The maximum length of the topology. Default 5.")
    args = parser.parse_args()
    return args

async def main():
    datetime_str = datetime.datetime.now().strftime("%m-%d-%H-%M")
    agent_names = ["AlgorithmDesigner", "ProjectManager", "BugFixer", "ProgrammingExpert", "CodeTester"]
    args = parse_args()
    draw = args.draw
    debug = args.debug
    model_name = args.model_name
    generator_model_name = args.generator_model_name
    lm_name = args.lm_name
    domain = args.domain
    logger = result_logger("run_mbpp", datetime_str, vars(args))
    limit_questions = 2 if debug else 153
    batch_size = 1 if debug else args.batch_size
    epochs = 50 if debug else args.epochs
    lr = args.lr
    post_rl = args.post_rl
    post_lr = args.post_lr
    nstep = 2 if debug else args.nstep
    ngroup = 2 if debug else args.ngroup
    ntrajectory = 2 if debug else args.ntrajectory
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agent_semantic = args.agent_semantic
    predict_cross_layer = args.predict_cross_layer
    max_length = args.max_length
    dataset_save_folder_path = os.path.join(SELF_ROOT, "dataset")
    model_save_folder_path = os.path.join(SELF_ROOT, "model", domain)
    if not os.path.exists(model_save_folder_path):
        os.makedirs(model_save_folder_path)
    
    dataset_path = os.path.join(dataset_save_folder_path, "mbpp/mbpp.jsonl")
    dataset = JSONLReader.parse_file(dataset_path)
    dataset = mbpp_data_process(dataset)
    train_dataset = dataset[600:]
    val_dataset = dataset[10:510]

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

    dataset_file_path = os.path.join(dataset_save_folder_path, domain, model_name + "_train_dynamic.jsonl")
    if not os.path.exists(dataset_file_path):
        generator = Generator(
            domain=domain,
            system=system,
            system_model_name=model_name,
            generating_model_name=generator_model_name,
            agent_names=agent_names,
            final_agent_class="SystemDecision",
            save_folder_path=dataset_save_folder_path,
            evaluator=evaluator,
        )
        await generator.generate_systems(train_dataset)

    drop_failed(domain, model_name, dataset_save_folder_path)
    datas = JSONLReader.parse_file(dataset_file_path)
    datas = [data for data in datas if data["query"] is not None]
    datas = filtering_graphs(datas)
    _, total_inter_layer_edges, total_cross_layer_edges = dataset_edge_static(datas)
    if total_cross_layer_edges < 0.02 * total_inter_layer_edges:
        predict_cross_layer = False

    if predict_cross_layer:
        senc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_True_sagent_encoder.pth")
        denc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_True_dagent_encoder.pth")
        leaf_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_True_leaf_predictor.pth")
        link_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_True_link_predictor.pth")
    else:
        denc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_False_agent_encoder.pth")
        leaf_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + "_False_leaf_predictor.pth")
        senc_path = None
        link_pred_path = None

    if os.path.exists(denc_path):
        lm = Language_Model(lm_name, device=device)
        hidden_dim = lm.hidden_dim
        dagent_encoder =  AgentEncoder(hidden_dim, device)
        denc_state = torch.load(denc_path, map_location=device)
        dagent_encoder.load_state_dict(denc_state)
        leaf_predictor = LeafPredictor(hidden_dim, device)
        leaf_pred_state = torch.load(leaf_pred_path, map_location=device)
        leaf_predictor.load_state_dict(leaf_pred_state)
        if predict_cross_layer:
            sagent_encoder = AgentEncoder_(hidden_dim, device)
            senc_state = torch.load(senc_path, map_location=device)
            sagent_encoder.load_state_dict(senc_state)
            link_predictor = LinkPredictor(hidden_dim, device)
            link_pred_state = torch.load(link_pred_path, map_location=device)
            link_predictor.load_state_dict(link_pred_state)
        else:
            sagent_encoder = None
            link_predictor = None

    else:
        if predict_cross_layer:
            trainer = Trainer(
                datas=datas,
                leafposs=total_inter_layer_edges,
                linkposs=total_cross_layer_edges,
                domain=domain,
                agent_names=agent_names,
                final_agent_class="SystemDecision",
                lm_name=lm_name,
                model_name=model_name,
                save_folder_path=model_save_folder_path,
                logger=logger,
                lr=lr,
                epochs=epochs,
                batch_size=16,
                device=device,
                agent_semantic=agent_semantic,
            )
        else:
            trainer = Trainer_(
                datas=datas,
                poss=total_inter_layer_edges,
                domain=domain,
                agent_names=agent_names,
                final_agent_class="SystemDecision",
                lm_name=lm_name,
                model_name=model_name,
                save_folder_path=model_save_folder_path,
                logger=logger,
                lr=lr,
                epochs=epochs,
                batch_size=16,
                device=device,
                agent_semantic=agent_semantic,
            )
        trainer.train()
        lm = trainer.lm
        hidden_dim = lm.hidden_dim
        dagent_encoder =  AgentEncoder(hidden_dim, device)
        denc_state = torch.load(denc_path, map_location=device)
        dagent_encoder.load_state_dict(denc_state)
        leaf_predictor = LeafPredictor(hidden_dim, device)
        leaf_pred_state = torch.load(leaf_pred_path, map_location=device)
        leaf_predictor.load_state_dict(leaf_pred_state)
        if predict_cross_layer:
            sagent_encoder = AgentEncoder_(hidden_dim, device)
            senc_state = torch.load(senc_path, map_location=device)
            sagent_encoder.load_state_dict(senc_state)
            link_predictor = LinkPredictor(hidden_dim, device)
            link_pred_state = torch.load(link_pred_path, map_location=device)
            link_predictor.load_state_dict(link_pred_state)
        else:
            sagent_encoder = None
            link_predictor = None

    if post_rl:
        if predict_cross_layer:
            senc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_True_sagent_encoder.pth")
            denc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_True_dagent_encoder.pth")
            leaf_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_True_leaf_predictor.pth")
            link_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_True_link_predictor.pth")
        else:
            denc_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_False_agent_encoder.pth")
            leaf_pred_path = os.path.join(model_save_folder_path, model_name + "_" + agent_semantic + f"_PostTrain{nstep}" + "_False_leaf_predictor.pth")
            senc_path = None
            link_pred_path = None

        if not os.path.exists(denc_path):
            post_trainer = Post_Trainer(
                system=system,
                lm=lm,
                dagent_encoder=dagent_encoder,
                sagent_encoder=sagent_encoder,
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

        dagent_encoder = AgentEncoder(hidden_dim, device)
        denc_state = torch.load(denc_path, map_location=device)
        dagent_encoder.load_state_dict(denc_state)
        leaf_predictor = LeafPredictor(hidden_dim, device)
        leaf_pred_state = torch.load(leaf_pred_path, map_location=device)
        leaf_predictor.load_state_dict(leaf_pred_state)

        if predict_cross_layer:
            sagent_encoder = AgentEncoder_(hidden_dim, device)
            senc_state = torch.load(senc_path, map_location=device)
            sagent_encoder.load_state_dict(senc_state)
            link_predictor = LinkPredictor(hidden_dim, device)
            link_pred_state = torch.load(link_pred_path, map_location=device)
            link_predictor.load_state_dict(link_pred_state)
        else:
            sagent_encoder = None
            link_predictor = None

    system = evaluator._system
    system.lm = lm
    system.dagent_encoder = dagent_encoder
    system.sagent_encoder = sagent_encoder
    system.leaf_predictor = leaf_predictor
    system.link_predictor = link_predictor
    system.predict_cross_layer = predict_cross_layer

    #print("Language model memory usage: {:.2f} MB".format(get_module_memory(system.lm)))
    #print("Agent sencoder memory usage: {:.2f} MB".format(get_module_memory(system.sagent_encoder)))
    #print("Agent dencoder memory usage: {:.2f} MB".format(get_module_memory(system.dagent_encoder)))
    #print("Leaf decoder memory usage: {:.2f} MB".format(get_module_memory(system.leaf_predictor)))
    #print("Link decoder memory usage: {:.2f} MB".format(get_module_memory(system.link_predictor)))

    score = await evaluator.evaluate_system(
        limit_questions=limit_questions,
        batch_size=batch_size,
    )
    print(f"Score: {score}")
    #print(f"Agent generation memory usage: {Ageneration_Memory.instance().calculate_peak_memory():.2f} MB")
    #print(f"Link generation memory usage: {Lgeneration_Memory.instance().calculate_peak_memory():.2f} MB")
    #print(f"Encoding memory usage: {Encoding_Memory.instance().calculate_peak_memory():.2f} MB")
    #print(f"Execution time: {Execution_Time.instance().calculate_time()}")
    #print(f"Encoding time: {Encoding_Time.instance().calculate_time()}")
    #print(f"Agent generation time: {Ageneration_Time.instance().calculate_time()}")
    #print(f"Link generation time: {Lgeneration_Time.instance().calculate_time()}")
    avg_completion_tokens = CompletionTokens.instance().value / (limit_questions)
    avg_prompt_tokens = PromptTokens.instance().value / (limit_questions)
    logger.get_tokens(avg_prompt_tokens + avg_completion_tokens)

    if draw and system:
        system.display_topology(system.tasks[0], "run_mbpp", datetime_str)

    if not debug:
        logger.output2txt()

if __name__ == "__main__":
    asyncio.run(main())