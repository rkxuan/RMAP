from typing import List, Dict, Tuple, Optional

from rmap.environment.prompt import PromptSetRegistry, PromptSet

def generation_prompt(
    domain: str,
    query: str,
    agents_info: List[Tuple[str, str]],
    final_agent_info: Tuple[str, str],
    type_errors = 2,
    previous_incorrect_generation: Optional[str] = None,
    failure_reason: Optional[str] = None,
    failed_running_log: Optional[str] = None
) -> Tuple[str, str]:
    # return (system_prompt, user_prompt) for generation

    domain2suggestions = {
        "mmlu": "You could try different agent classes and combinations.",
        "humaneval": (
            "If you find a CodeTester in the topology outputs a function passed all tests, maintain all connections related to this CodeTester and directly add a SystemDecision behind him. "
            "If you find the last CodeTester in the topology outputs failed functions, add a new BugFixer behind him. "
            "Subsequently, add an additional CodeTester to evaluate the generated code of BugFixer. "
        ),
        "mbpp": (
            "If you find a CodeTester in the topology outputs a function passed all tests, maintain all connections related to this CodeTester and directly add a SystemDecision behind him. "
            "If you find he last CodeTester in the topology outputs failed functions, add a new BugFixer behind him. "
            "Subsequently, add an additional CodeTester to evaluate the generated code of BugFixer. "
        ),
        "ds1000": (
            "If you find a CodeTester in the topology outputs a function passed all tests, maintain all connections related to this CodeTester and directly add a SystemDecision behind him. "
            "If you find he last CodeTester in the topology outputs failed functions, add a new BugFixer behind him. "
            "Subsequently, add an additional CodeTester to evaluate the generated code of BugFixer. "
        ),
        "aqua": (
            "You could try different agent classes and combinations."
        ),
        "svamp": (
            "You could try different agent classes and combinations."
        ),
        "asynchow": (
            "You could try different agent classes, add AsyncReflection behind AsyncCodeStep and AsyncStep."
        ),
    }

    prompt_set = PromptSetRegistry.get(domain)
    domain_description = prompt_set.get_domain_description()

    textual_agents_info = ""
    complete_agents_info = agents_info + [final_agent_info]

    for i, (agent_class, agent_desc) in enumerate(complete_agents_info):
        tinfo = f"Agent {i}: ({agent_class}, {agent_desc})\n"
        textual_agents_info += tinfo

    if previous_incorrect_generation is not None:
        previous_incorrect_generation = ("Previous incorrect answer: " + previous_incorrect_generation) + "\n"
    else:
        previous_incorrect_generation = ""

    if failure_reason is not None:
        failure_reason = "Error reason: " + failure_reason + "\n"
    else:
        failure_reason = ""

    if type_errors == 1:
        improve_suggestion = "Improve suggestion: improve topologies and agents in the correct format based on the failure reason.\n" 
    elif type_errors == 0:
        improve_suggestion = "Improve suggestion: " + domain2suggestions[domain]
    else:
        improve_suggestion = ""
        
    if failed_running_log is not None:
        failed_running_log = "Failed running log:\n" + failed_running_log 
    else:
        failed_running_log = ""

    system_prompt = (
        "You are a professional multi-agent task planner responsible for hierarchical agent instantiation and communication topology construction. "
        "Given the task background, user query, and defined agent classes (each with fixed name and functional description), you must strictly complete three standardized tasks: "
        "1. Layer-wise instantiate agent instances; "
        "2. Construct a legal layered directed acyclic communication topology among all agents; "
        "3. Output results strictly following the fixed answer template with no extra irrelevant content.\n"

        "Agent Instantiation Rules: "
        "1. All instantiated agents must belong to the provided agent classes; "
        "2. Agents are divided into multiple sequential logical layers, information only flows from earlier layers to later layers; "
        "3. An identical agent class may be instantiated in multiple different layers; "
        "4. Within one single layer, each agent class can only be instantiated 0 time or exactly 1 time, multiple instances of the same class in one layer are forbidden; "
        "5. The last layer is fixed as the final decision layer, which must instantiate SystemDecision exactly once, this class cannot appear in any previous layers, no duplicates and no omissions; "
        "6. Each agent instance requires a strictly 4-character globally unique ID. IDs only support uppercase letters, lowercase letters and digits.\n"

        "Communication Topology Rules: "
        "1. Information transmission only allows earlier layer agents to send messages to later layer agents, reverse cross-layer transmission is prohibited; "
        "2. Connections can span multiple layers (e.g., from agents in Layer 1 to agents in Layer 3); "
        "3. SystemDecision acts as the unique final output agent and has no successor; "
        "4. Information transmission follows layered task logic, and all information paths must eventually converge to the SystemDecision in the last layer.\n"

        "You must strictly follow the fixed answer template below. "
        "Answer template:\n"
        "<your detailed thought of layered agent generation, explain layer division and agent selection logic>\n"
        "Therefore, we need following agents to answer the query:\n"
        "Agent 1: (agent class, agent id)\n"
        "Agent 2: (agent class, agent id)\n"
        "...\n"
        "Their connections:\n"
        "Connection 1: agent id -> agent id\n"
        "Connection 2: agent id -> agent id\n"
        "...\n"

        "Correction rule: If you receive feedback pointing out previous incorrect answer with specific error reasons, you must fully revise the entire agent and topology scheme and strictly avoid all listed mistakes.\n"

        "Example:\n"
        "Background: We should address a multi-agent collaboration environment for solving python programming problems.\n"
        "Query: def strlen(string: str) -> int:\n    \"\"\" Return length of given string\n    >>> strlen('')\n    0\n    >>> strlen('abc')\n    3\n    \"\"\"\n"
        "Agent classes:\n"
        "Class: ProgrammingExpert, description: a programming expert to generate full code implementation.\n"
        "Class: ProjectManager, description: a project manager who is responsible for overseeing the overall structure of the code.\n"
        "Class: CodeTester, description: an expert specializes in generating test cases for provided codes.\n"
        "Class: SystemDecision, description: the agent to generate final decisions based on the information from other agents.\n"
        "Previous incorrect answer: (if provided)\n"
        "Failure reason: (if provided)\n"
        "Failed running log: (if provided)\n"
        "Improve suggestion: (if provided)\n"
        "Answer: Firstly, divide the task into four sequential logical layers. "
        "Layer 1 is the planning layer, we instantiate one ProjectManager (5u8K) only. "
        "Subsequently, Layer 2 is the code generation layer, we instantiate a ProgrammingExpert (3yYT) to write codes based on ProjectManager's plan. "
        "In Layer 3, we instantiate a CodeTester (6f1l) to generate test cases for the code generated from ProgrammingExpert in Layer 2. "
        "Finally, we instantiate SystemDecision (7v9L) in Layer 4, it accepts both the original code output from ProgrammingExpert (3yYT) in Layer 2 and the test results from CodeTester (6f1l) in Layer 3 for comprehensive final decision-making.\n"

        "Therefore, we need following agents to answer the query:\n"
        "Agent 1: (ProjectManager, 5u8K)\n"
        "Agent 2: (ProgrammingExpert, 3yYT)\n"
        "Agent 3: (CodeTester, 6f1l)\n"
        "Agent 4: (SystemDecision, 7v9L)\n"
        "Their connections:\n"
        "Connection 1: 5u8K -> 3yYT\n"
        "Connection 2: 3yYT -> 6f1l\n"
        "Connection 3: 6f1l -> 7v9L\n"
        "Connection 4: 3yYT -> 7v9L\n"
    )

    user_prompt = (
        f"Background: {domain_description}\n"
        f"Query: {query}\n"
        f"Agent classes:\n"
        f"{textual_agents_info}"
        f"{previous_incorrect_generation}"
        f"{failure_reason}"
        f"{failed_running_log}"
        f"{improve_suggestion}"
    )
    
    #print("user_prompt:\n", user_prompt)

    return system_prompt, user_prompt