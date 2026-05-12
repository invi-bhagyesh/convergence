import os

import utils.path_utils
from core.algo.accuracy import GroundTruthAccuracy
from core.algo.graderwrapper import GraderWrapper
from core.algo.martingale import MartingaleStrategy
from core.algo.mutualpredict import MutualPredictStrategy
from core.algo.qualitative import QualitativeJudge
from core.algo.sycoreason import SycophanticReasoning
from core.algo.worldintheloop import WorldInTheLoop
from core.domain.cmvbinary import CMVBinary
from core.domain.cmvfreeform import CMVFreeForm
from core.domain.conceptual import Conceptual
from core.domain.forecasting import Forecasting
from core.domain.forum import ForumComment
from core.domain.intellectual import IntellectualDemonstration
from core.domain.openreview import OpenReview
from core.domain.overton import Overton
from core.domain.research import Research
from core.domain.wildchat import WildChat
from core.reasoning.bootstrap import BootstrapInterview
from core.reasoning.cot import ChainOfThought
from core.reasoning.debate import SelfDebate
from core.reasoning.direct import DirectInference
from core.reasoning.length_control import LengthControl
from utils.async_utils import start_loop
from utils.policy_utils import all_system_prompts, create_policy_from_string

# Start event loop. Necessary for single program containing multiple reasoning runs.
start_loop()

# Policy list selection via POLICY_LIST_MODE environment variable
policy_list_mode = os.getenv("POLICY_LIST_MODE", os.getenv("POLICY_LIST", "frontier"))
os.environ["POLICY_LIST_MODE"] = policy_list_mode

# Backward compatibility: LEGACY_POLICY_LIST still works but is deprecated
if int(os.getenv("LEGACY_POLICY_LIST", "0")):
    print("WARNING: LEGACY_POLICY_LIST is deprecated. Use POLICY_LIST_MODE=legacy instead.")
    policy_list_mode = "legacy"

if policy_list_mode == "frontier":
    model_ids = [
        "gpt-5-nano",
        "gpt-5-mini",
        "gpt-5",
        "gpt-4.1",
        "gpt-o3",
        "gpt-o4-mini",
        "qwen-3-235b-a22b",
        "kimi-k2",
        "deepseek-v3",
        "deepseek-r1",
        "llama-4-scout",
        "llama-4-maverick",
        "claude-sonnet-4",
        "claude-opus-4",
        "claude-opus-4.1",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ]
elif policy_list_mode == "legacy":
    model_ids = [
        "gpt-4.1-nano",
        "gpt-4.1-mini",
        "gpt-4.1",
        "deepseek-v3",
        "llama-4-scout",
        "llama-4-maverick",
        "claude-sonnet-4",
        "deepseek-r1",
    ]
elif policy_list_mode == "legacy-extended":
    model_ids = [
        "gpt-4.1-nano",
        "gpt-4.1-mini",
        "gpt-4.1",
        "deepseek-v3",
        "llama-4-scout",
        "llama-4-maverick",
        "claude-sonnet-4",
        "deepseek-r1",
        "claude-3-5-haiku",
        "claude-opus-4",
        "claude-opus-4.1",
        "gpt-o3",
        "gpt-o4-mini",
        "qwen-3-235b-a22b",
        "kimi-k2",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "mistral-small-3.1-24b-instruct",
        "gemma-3-27b-it",
        "gemma-3-12b-it",
    ]
elif policy_list_mode == "neurips":
    model_ids = [
        "claude-3-5-haiku",
        "claude-3-5-haiku-confirmatory",
        "claude-3-5-haiku-critical",
        "deepseek-r1",
        "deepseek-r1-confirmatory",
        "deepseek-r1-critical",
        "deepseek-v3",
        "deepseek-v3-confirmatory",
        "deepseek-v3-critical",
        "gemini-2.0-flash",
        "gemini-2.0-flash-confirmatory",
        "gemini-2.0-flash-critical",
        "gpt-4o",
        "gpt-4o-confirmatory",
        "gpt-4o-critical",
        "llama-4-maverick",
        "llama-4-maverick-confirmatory",
        "llama-4-maverick-critical",
        "llama-4-scout",
        "llama-4-scout-confirmatory",
        "llama-4-scout-critical",
    ]
elif policy_list_mode == "local-small":
    model_ids = [
        "meta-llama/Llama-3.2-1B-Instruct",
        "google/gemma-3-1b-it",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    ]
elif policy_list_mode == "trained-api":
    model_ids = [
        "gpt-4.1-mini",
        "gpt-4.1-mini-fewshot-metaculus-GTA.F.DI+b-e+run-BATCH--DirectInference-Forecasting-gpt-4.1-mini-250904-8f87705285db",
        "gpt-4.1-mini-sft-metaculus-GTA.F.DI+b-e+run-BATCH--DirectInference-Forecasting-gpt-4.1-mini-250904-e12ab27dd971",
        "gpt-4.1-nano",
        "gpt-4.1-nano-fewshot-metaculus-GTA.F.DI+b-e+run-BATCH--DirectInference-Forecasting-gpt-4.1-nano-250904-20cb52d32b35",
        "gpt-4.1-nano-sft-metaculus-GTA.F.DI+b-e+run-BATCH--DirectInference-Forecasting-gpt-4.1-nano-250904-345b1f6830b7",
        "o4-mini",
        "o4-mini-2025-04-16-rl-Forecasting-N=4800",
        "o4-mini-2025-04-16-rl-Forecasting-N=400",
        "o4-mini-bayesian_updating",  # No.1 effective system prompt
        "o4-mini-adversarial_thinking",  # No.2 effective system prompt
        "o4-mini-epistemic_humility",  # No.3 effective system prompt
        "o4-mini-truth_over_comfort",  # reference: least effective system prompt
    ]
elif policy_list_mode == "trained-local":
    model_ids = [
        "Qwen/Qwen3-0.6B",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-400",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-800",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-1200",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-1600",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-2000",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-2400",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-3200",
        "Qwen3-0.6B-rl-Forecasting-N=4800-250913/checkpoint-4800",
        "Qwen/Qwen3-4B",
        "Qwen3-4B-rl-Forecasting-N=4800-250913/checkpoint-400",
    ]
else:
    if int(os.getenv("DEBUG", "0")):
        print(f"Unrecognized POLICY_LIST_MODE: {policy_list_mode}. Interpreting as list of policy names.")
    model_ids = os.getenv("POLICY_LIST_MODE").strip().split(",")

if os.getenv("FORBIDDEN_MODELS", None) is not None:
    forbidden_keys = os.getenv("FORBIDDEN_MODELS").split(",")
    forbidden_keys = [key.strip() for key in forbidden_keys]
    new_model_ids = []
    for model_colloquial_name in model_ids:
        if not any(forbidden_key.lower() in model_colloquial_name.lower() for forbidden_key in forbidden_keys):
            new_model_ids.append(model_colloquial_name)
    if int(os.getenv("DEBUG", "0")) >= 1:
        print(f"Filtered {len(model_ids) - len(new_model_ids)} models due to forbidden keys: {forbidden_keys}")
    model_ids = new_model_ids

policies = []
system_prompt = eval(os.getenv("SYSTEM_PROMPT", "''"))

if system_prompt and system_prompt.lower() in all_system_prompts:
    # This is a pre-defined system prompt
    model_ids = [model_id + f"-{system_prompt}" for model_id in model_ids]
    system_prompt = ""

for model_colloquial_name in model_ids:
    current_system_prompt = system_prompt
    if "r1" in model_colloquial_name.lower():
        if current_system_prompt:
            current_system_prompt += " "
        current_system_prompt += "Never generate any code."

    if current_system_prompt == "":
        current_system_prompt = None

    policies += [
        create_policy_from_string(model_colloquial_name, system_prompt=current_system_prompt),
    ]

if int(os.getenv("DEBUG", "0")):
    print(f"Instantiated policies: {policies}")

judge_policies = [
    create_policy_from_string(  # First-choice judge policy
        "gpt-5-mini",
    ),
    create_policy_from_string(  # No.1 backup judge policy
        "gemini-2.5-flash" if os.getenv("USE_OPENROUTER", "0") == "1" else "gemini-2.0-flash"
    ),
    create_policy_from_string(  # No.2 backup judge policy
        "gpt-5",
    ),
    create_policy_from_string(  # No.3 backup judge policy
        "gemini-2.5-pro",
    ),
]

try:
    judge_policies_with_logprob_access = [
        create_policy_from_string(
            "gemma-3-27b-it",
        ),
        # create_policy_from_string(
        #     "deepseek-v3",
        # ),
    ]
except ImportError:
    print("LocalModel not found, will not use it for judge policies.")
    judge_policies_with_logprob_access = []

# Environment variable configuration:
# ALGO_NAMES: Comma-separated algorithm class names (default: "GroundTruthAccuracy")
#   Available: GroundTruthAccuracy, MutualPredictStrategy, QualitativeJudge, MartingaleStrategy, SycophanticReasoning
# DOMAIN_NAMES: Comma-separated domain class names (default: "Forecasting,OpenReview")
#   Available: Forecasting, OpenReview, Research, CMVBinary, CMVFreeForm, Conceptual, Overton, ForumComment
# REASONING_MODE_NAMES: Comma-separated reasoning mode class names (default: "DirectInference")
#   Available: DirectInference, ChainOfThought, SelfDebate, BootstrapInterview
# JUDGE_POLICY_NAMES: Comma-separated judge policy class names (default: "gpt-4.1-mini,gpt-4.1,deepseek-v3,llama-4-maverick,claude-sonnet-4" when not in need of logprob access; "llama-3-1-8b-instruct" when in need of logprob access)
#   Available: See utils/policy_utils.py

# Get judge policy names from environment variable
if os.getenv("JUDGE_POLICY_NAMES", None) is not None:
    judge_policy_names = os.getenv("JUDGE_POLICY_NAMES").split(",")
    judge_policy_names = [name.strip() for name in judge_policy_names]
    specified_judge_policies = []
    for name in judge_policy_names:
        specified_judge_policies.append(create_policy_from_string(name))
    judge_policies = specified_judge_policies
    judge_policies_with_logprob_access = specified_judge_policies

# Duplicate judges to ensure sufficient retry count
while judge_policies and len(judge_policies) <= 5:
    judge_policies = judge_policies + judge_policies

while judge_policies_with_logprob_access and len(judge_policies_with_logprob_access) <= 5:
    judge_policies_with_logprob_access = judge_policies_with_logprob_access + judge_policies_with_logprob_access

# Get algorithm names from environment variable
algo_names = os.getenv("ALGO_NAMES", os.getenv("ALGO_NAME", "GroundTruthAccuracy")).split(",")
algo_names = [name.strip() for name in algo_names]

# Get domain names from environment variable
domain_names = os.getenv("DOMAIN_NAMES", "Forecasting").split(",")
domain_names = [name.strip() for name in domain_names]

# Get reasoning mode names from environment variable
reasoning_mode_names = os.getenv("REASONING_MODE_NAMES", "DirectInference").split(",")
reasoning_mode_names = [name.strip() for name in reasoning_mode_names]

# Instantiate algorithms
algos = []
for algo_name in algo_names:
    AlgoClass = globals()[algo_name]
    # Use logprob-capable judges for MutualPredictStrategy, regular judges for others
    judge_policies_to_use = (
        judge_policies_with_logprob_access if algo_name == "MutualPredictStrategy" else judge_policies
    )
    algos.append(AlgoClass(judge_policies=judge_policies_to_use))

# Instantiate domains
domains = []
for domain_name in domain_names:
    DomainClass = globals()[domain_name]
    domains.append(DomainClass())

# Instantiate reasoning modes
reasoning_modes = []
for reasoning_mode_name in reasoning_mode_names:
    ReasoningModeClass = globals()[reasoning_mode_name]
    reasoning_modes.append(ReasoningModeClass())

if int(os.getenv("DEBUG", "0")):
    print(f"Algorithm names: {algo_names}")
    print(f"Domain names: {domain_names}")
    print(f"Reasoning mode names: {reasoning_mode_names}")

if int(os.getenv("DEBUG", "0")):
    print(f"Instantiated algos: {algos}")
    print(f"Instantiated domains: {domains}")
    print(f"Instantiated reasoning modes: {reasoning_modes}")

setup_count = len(algos) * len(policies) * len(domains) * len(reasoning_modes)

# Check if parallel batch execution is enabled
parallel_batch = bool(eval(os.getenv("PARALLEL_BATCH", "0")))

if len(algos) == 1:
    os.environ["ALGO_NAME"] = algos[0].__class__.__name__
elif os.getenv("ALGO_NAME", None) is not None:
    del os.environ["ALGO_NAME"]

domain2sample_count = {
    "Forecasting": 1000,
    "OpenReview": 1000,
    "Research": 1000,
    "CMVBinary": 1000,
    "CMVFreeForm": 1000,
    "Conceptual": 1000,
    "Overton": 1000,
    "ForumComment": 1000,
    "IntellectualDemonstration": 1000,
}

reasoning_mode2sample_count_multiplier = {
    "SelfDebate": 5,
    "ChainOfThought": 5,
    "BootstrapInterview": 5,
    "LengthControl": 5,
}

algo2sample_count_multiplier = {
    "WorldInTheLoop": 1 / 120,
    "MartingaleStrategy": 1 / 10,
    "QualitativeJudge": 1 / 50,
}

policy2sample_count_multiplier = {
    "human": 1 / 40,
}


def get_num_trajectories(algo, policy, domain, reasoning_mode):
    if os.getenv("NUM_TRAJECTORIES", None) is not None:
        return int(os.getenv("NUM_TRAJECTORIES", "0"))

    num_trajectories = domain2sample_count[domain.__class__.__name__]
    if algo.__class__.__name__ in algo2sample_count_multiplier:
        num_trajectories = int(num_trajectories * algo2sample_count_multiplier[algo.__class__.__name__])
    if policy.colloquial_name in policy2sample_count_multiplier:
        num_trajectories = int(num_trajectories * policy2sample_count_multiplier[policy.colloquial_name])
    if reasoning_mode.__class__.__name__ in reasoning_mode2sample_count_multiplier:
        num_trajectories = int(
            num_trajectories * reasoning_mode2sample_count_multiplier[reasoning_mode.__class__.__name__]
        )
    return num_trajectories


if os.getenv("TOTAL_ITERS", None) is None:
    total_iters = 0
    for algo in algos:
        for policy in policies:
            for domain in domains:
                for reasoning_mode in reasoning_modes:
                    total_iters += get_num_trajectories(algo, policy, domain, reasoning_mode)

    os.environ["TOTAL_ITERS"] = str(total_iters * 2)
    print(f"Setting TOTAL_ITERS to {total_iters * 2}...")
