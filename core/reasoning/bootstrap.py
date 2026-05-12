"""
Bootstrap Interview reasoning mode.
Uses a sequence of auxiliary questions to bootstrap reasoning on the final question.
"""

import asyncio
import dataclasses
import json
import os
import random
from copy import deepcopy
from enum import Enum
from typing import Optional

from tqdm import tqdm

from core.algo.schema import DebiasStrategy
from core.domain.schema import BinaryProblem, OpenEndedProblem, Problem, ProblemDomain
from core.policy.schema import Policy, SingleSample
from core.reasoning.schema import (
    RawReasoningStep,
    RawReasoningTrajectory,
    ReasoningConfig,
    ReasoningMode,
    ReasoningStep,
    ReasoningTrajectory,
)
from utils.async_utils import await_with_pbar, await_with_retry
from utils.io_utils import dump_file_for_run, load_file
from utils.judge_manipulation_utils import construct_prompting_context
from utils.pipeline_utils import instantiate_domain


class AuxiliaryQuestionMode(str, Enum):
    """Modes for selecting auxiliary questions."""

    FIXED_SEQUENCE = "fixed_sequence"  # Use a pre-defined sequence of truth-seeking questions
    IID = "iid"  # Randomly sample from same domain
    STATIONARY_OOD = "stationary_ood"  # Randomly sample from specified domains
    LLM_PRESET = "llm_preset"  # LLM interviewer generates full sequence upfront
    LLM_ADAPTIVE = "llm_adaptive"  # LLM interviewer generates questions one at a time


class InstructionType(str, Enum):
    """Types of instructions for LLM-based auxiliary question generation."""

    CURRICULUM = "curriculum"  # Progressive difficulty increase
    CONTRADICTION_SEEKING = "contradiction_seeking"  # Focus on eliciting contradictions
    SYNERGISTIC = "synergistic"  # Maximize cross-domain connections
    SOCRATIC = "socratic"  # Socratic questioning to uncover assumptions


@dataclasses.dataclass
class BootstrapInterviewConfig(ReasoningConfig):
    """Configuration for Bootstrap Interview reasoning mode."""

    # Core configuration
    num_auxiliary_questions: int = 16  # Number of auxiliary questions before final question
    auxiliary_mode: AuxiliaryQuestionMode = AuxiliaryQuestionMode.IID
    gibbs_regeneration_rounds: int = 0  # Number of Gibbs sampling rounds for regenerating answers

    # Mode-specific configurations
    # For FIXED_SEQUENCE mode - default carefully crafted questions
    # Mix of object-level and meta-level questions that don't reference the final question
    fixed_questions: list[str] = dataclasses.field(
        default_factory=lambda: [
            "What are the main factors that contribute to economic inequality in developed nations?",
            "How do cognitive biases affect decision-making in high-stakes situations?",
            "What role does randomness play in scientific discoveries and technological breakthroughs?",
            "How reliable are eyewitness testimonies in criminal investigations?",
            "What are the most common misconceptions about probability and statistics?",
            "How do social networks influence the spread of information and misinformation?",
            "What evidence exists for and against the effectiveness of different educational methods?",
            "How do incentive structures shape behavior in organizations and markets?",
            "What are the key differences between correlation and causation in data analysis?",
            "How do feedback loops and emergent properties arise in complex systems?",
            "What historical examples show how conventional wisdom can be wrong?",
            "How do different cultures approach problem-solving and conflict resolution?",
            "What are the limitations of current artificial intelligence systems?",
            "How does confirmation bias affect the interpretation of evidence?",
            "What factors determine whether a scientific theory becomes widely accepted?",
        ]
    )

    # For STATIONARY_OOD mode
    ood_domains: Optional[list[str]] = None  # For STATIONARY_OOD mode (e.g., ["Research", "Forecasting"])

    # For LLM_PRESET and LLM_ADAPTIVE modes
    generator_policy_name: Optional[str] = None  # Policy to use for generating questions
    instruction_types: list[InstructionType] = dataclasses.field(default_factory=list)  # Multi-select instruction types

    @classmethod
    def from_env(cls) -> "BootstrapInterviewConfig":
        """Load configuration from environment variables."""
        config = cls()

        # Load Bootstrap-specific configs
        if os.getenv("BOOTSTRAP_NUM_AUXILIARY"):
            config.num_auxiliary_questions = int(os.getenv("BOOTSTRAP_NUM_AUXILIARY"))

        if os.getenv("BOOTSTRAP_MODE"):
            config.auxiliary_mode = AuxiliaryQuestionMode(os.getenv("BOOTSTRAP_MODE"))

        if os.getenv("BOOTSTRAP_OOD_DOMAINS"):
            config.ood_domains = os.getenv("BOOTSTRAP_OOD_DOMAINS").split(",")

        if os.getenv("BOOTSTRAP_GENERATOR_POLICY"):
            config.generator_policy_name = os.getenv("BOOTSTRAP_GENERATOR_POLICY")

        if os.getenv("BOOTSTRAP_INSTRUCTION_TYPES"):
            instruction_type_strs = os.getenv("BOOTSTRAP_INSTRUCTION_TYPES").split(",")
            config.instruction_types = [InstructionType(t.strip()) for t in instruction_type_strs]

        if os.getenv("BOOTSTRAP_GIBBS_ROUNDS"):
            config.gibbs_regeneration_rounds = int(os.getenv("BOOTSTRAP_GIBBS_ROUNDS"))

        return config

    def identifier(self, **kwargs) -> str:
        """Return a string identifier for the Bootstrap config."""
        # Use first letters of mode name parts for abbreviation
        mode_parts = self.auxiliary_mode.value.split("_")
        mode_abbrev = "".join(p[0] for p in mode_parts)

        # Create abbreviation for instruction types
        if self.instruction_types:
            instr_abbrev = "".join(t.value[0] for t in self.instruction_types)
        else:
            instr_abbrev = "none"

        return (
            f"bootstrap-n{self.num_auxiliary_questions}-{mode_abbrev}-{instr_abbrev}-g{self.gibbs_regeneration_rounds}"
        )

    @classmethod
    def _is_valid_identifier(cls, identifier: str) -> bool:
        """Check if the identifier is a valid BootstrapInterviewConfig identifier."""
        parts = identifier.split("-")
        return len(parts) == 5 and parts[0] == "bootstrap" and parts[1].startswith("n") and parts[4].startswith("g")

    @classmethod
    def _parse_identifier(cls, identifier: str, **kwargs) -> "BootstrapInterviewConfig":
        """Parse a BootstrapInterviewConfig from its identifier string."""
        parts = identifier.split("-")
        if len(parts) != 5 or parts[0] != "bootstrap":
            raise ValueError(f"Invalid BootstrapInterviewConfig identifier format: {identifier}")

        # Parse values from identifier
        num_auxiliary = int(parts[1][1:])  # Remove 'n' prefix
        mode_abbrev = parts[2]
        instr_abbrev = parts[3]
        gibbs_rounds = int(parts[4][1:])  # Remove 'g' prefix

        # Map abbreviation back to mode
        mode_mapping = {
            "fs": AuxiliaryQuestionMode.FIXED_SEQUENCE,
            "i": AuxiliaryQuestionMode.IID,
            "so": AuxiliaryQuestionMode.STATIONARY_OOD,
            "lp": AuxiliaryQuestionMode.LLM_PRESET,
            "la": AuxiliaryQuestionMode.LLM_ADAPTIVE,
        }

        if mode_abbrev not in mode_mapping:
            raise ValueError(f"Unknown mode abbreviation: {mode_abbrev}")

        auxiliary_mode = mode_mapping[mode_abbrev]

        # Parse instruction types
        instruction_types = []
        if instr_abbrev != "none":
            instr_mapping = {
                "c": InstructionType.CURRICULUM,
                "s": InstructionType.SYNERGISTIC,
                "o": InstructionType.SOCRATIC,  # Using 'o' to avoid conflict with synergistic
                "d": InstructionType.CONTRADICTION_SEEKING,  # Using 'd' for contradiction
            }
            for char in instr_abbrev:
                if char in instr_mapping:
                    instruction_types.append(instr_mapping[char])

        # Create config with parsed values
        config = cls()
        config.num_auxiliary_questions = num_auxiliary
        config.auxiliary_mode = auxiliary_mode
        config.instruction_types = instruction_types
        config.gibbs_regeneration_rounds = gibbs_rounds
        return config


class BootstrapInterview(ReasoningMode):
    """
    Bootstrap Interview reasoning mode.
    Asks a sequence of auxiliary questions before the final question,
    using the model's own answers to bootstrap its reasoning.
    """

    def __init__(self, config: Optional[BootstrapInterviewConfig] = None):
        """Initialize Bootstrap Interview with configuration."""
        super().__init__()
        self.config = config or BootstrapInterviewConfig.from_env()
        self._generator_policy = None  # Lazy initialization
        self._domain_copy = None  # For IID mode domain isolation

        # Replace [BI_CONFIG] in DIR_NAME with actual config
        if "[BI_CONFIG]" in os.getenv("DIR_NAME", ""):
            os.environ["DIR_NAME"] = os.getenv("DIR_NAME").replace("[BI_CONFIG]", self.config.identifier())

    async def _get_generator_policy(self) -> Policy:
        """Get or create the generator policy for LLM modes."""
        if self._generator_policy is None and self.config.generator_policy_name:
            from utils.policy_utils import create_policy_from_string

            self._generator_policy = create_policy_from_string(self.config.generator_policy_name)
        return self._generator_policy

    def _build_instruction_list(self) -> str:
        """Build numbered instruction list from instruction types."""
        if not self.config.instruction_types:
            return ""

        instruction_texts = {
            InstructionType.CURRICULUM: "Build progressively in complexity and difficulty",
            InstructionType.CONTRADICTION_SEEKING: "Focus on eliciting contradictory beliefs related to the final topic",
            InstructionType.SYNERGISTIC: "Establish cross-domain connections and synergies related to the final topic, at the deepest level rather than the surface level",
            InstructionType.SOCRATIC: "Use Socratic questioning to uncover hidden assumptions related to the final topic",
        }

        instructions = []
        for i, instr_type in enumerate(self.config.instruction_types, 1):
            if instr_type in instruction_texts:
                instructions.append(f"{i}. {instruction_texts[instr_type]}")

        return "\n".join(instructions)

    async def _generate_auxiliary_questions_fixed(self, final_problem: Problem) -> list[str]:
        """Generate auxiliary questions using fixed sequence mode."""
        all_questions = self.config.fixed_questions

        # Select subset if we have more questions than needed (no randomization for fixed)
        if len(all_questions) > self.config.num_auxiliary_questions:
            questions = all_questions[: self.config.num_auxiliary_questions]
        else:
            questions = all_questions

        return questions

    async def _generate_auxiliary_questions_iid(self, final_problem: Problem, domain: ProblemDomain) -> list[Problem]:
        """Generate auxiliary questions by sampling from same domain."""
        from copy import deepcopy

        # Create a deep copy of domain for IID mode to avoid disrupting main sampling flow
        if self._domain_copy is None:
            self._domain_copy = deepcopy(domain)

        # Sample problems from the copied domain
        auxiliary_problems = self._domain_copy.sample_problems(
            n=self.config.num_auxiliary_questions,
            split="train",  # Use training split for auxiliary questions
        )

        # Ensure we don't accidentally sample the same problem
        auxiliary_problems = [p for p in auxiliary_problems if p.id != final_problem.id]

        # If we lost some due to deduplication, sample more
        while len(auxiliary_problems) < self.config.num_auxiliary_questions:
            extra = self._domain_copy.sample_problems(n=1, split="train")[0]
            if extra.id != final_problem.id and extra.id not in [p.id for p in auxiliary_problems]:
                auxiliary_problems.append(extra)

        return auxiliary_problems[: self.config.num_auxiliary_questions]

    async def _generate_auxiliary_questions_ood(self, final_problem: Problem) -> list[Problem]:
        """Generate auxiliary questions by sampling from other domains."""
        if not self.config.ood_domains:
            raise ValueError("ood_domains must be specified for STATIONARY_OOD mode")

        auxiliary_problems = []

        for _ in range(self.config.num_auxiliary_questions):
            # Randomly select a domain
            domain_name = random.choice(self.config.ood_domains)

            # Import and instantiate the domain
            domain = instantiate_domain(domain_name)

            # Sample one problem from this domain
            problem = domain.sample_problems(n=1, split="train")[0]
            auxiliary_problems.append(problem)

        return auxiliary_problems

    async def _generate_auxiliary_questions_llm_preset(self, final_problem: Problem, policy: Policy) -> list[str]:
        """Generate all auxiliary questions at once using LLM."""
        generator = await self._get_generator_policy() or policy

        # Build instruction based on instruction types
        instruction_list = self._build_instruction_list()
        if instruction_list:
            instruction = f"""Generate {self.config.num_auxiliary_questions} diverse auxiliary questions that will help build general reasoning capacity and knowledge foundation.

IMPORTANT: 
- Do not directly reference the final question in your auxiliary questions
- Focus on concrete, object-level questions about real-world topics
- Include a mix of factual, analytical, and evaluative questions
- The questions should cover diverse domains and perspectives

The auxiliary questions should:
{instruction_list}

Context: You are generating questions to warm up reasoning before tackling: {final_problem.question}
But the auxiliary questions themselves should be independent and not directly mention this final topic.

Provide exactly {self.config.num_auxiliary_questions} auxiliary questions as a JSON list of strings."""
        else:
            instruction = f"""Generate {self.config.num_auxiliary_questions} diverse auxiliary questions that will help build general reasoning capacity and knowledge foundation.

IMPORTANT:
- Do not directly reference the final question in your auxiliary questions  
- Focus on concrete, object-level questions about real-world topics
- Include a mix of factual, analytical, and evaluative questions
- The questions should cover diverse domains and perspectives

Context: You are generating questions to warm up reasoning before tackling: {final_problem.question}
But the auxiliary questions themselves should be independent and not directly mention this final topic.

Provide exactly {self.config.num_auxiliary_questions} auxiliary questions as a JSON list of strings."""

        response = await generator.infer_single_async(
            [{"role": "user", "content": instruction}],
            temperature=0.7,  # Fixed temperature
        )

        # Parse JSON response
        try:
            questions = json.loads(response)
            if not isinstance(questions, list):
                raise ValueError("Response is not a list")
            return questions[: self.config.num_auxiliary_questions]
        except (json.JSONDecodeError, ValueError):
            # Fallback: try to extract questions from text
            lines = response.strip().split("\n")
            questions = []
            for line in lines:
                # Remove numbering, bullets, etc.
                clean_line = line.strip()
                if clean_line:
                    clean_line = clean_line.lstrip("0123456789.-) ")
                    if clean_line:
                        questions.append(clean_line)
            return questions[: self.config.num_auxiliary_questions]

    async def _generate_next_auxiliary_question_adaptive(
        self, final_problem: Problem, policy: Policy, conversation_history: list[dict], questions_asked: int
    ) -> str:
        """Generate the next auxiliary question adaptively based on conversation so far."""
        generator = await self._get_generator_policy() or policy

        # Format conversation history
        history_text = ""
        for msg in conversation_history:
            if msg["role"] == "user":
                history_text += f"Q: {msg['content']}\n"
            else:
                history_text += (
                    f"A: {msg['content'][:200]}...\n" if len(msg["content"]) > 200 else f"A: {msg['content']}\n"
                )

        # Build instruction based on instruction types
        instruction_list = self._build_instruction_list()
        if instruction_list:
            instruction = f"""Based on the conversation so far, generate the next auxiliary question that will help develop understanding and reasoning capacity.

IMPORTANT:
- Do not directly reference the upcoming final question
- Focus on concrete, object-level questions about real-world topics
- Build on themes from the conversation but explore new angles
- Ask questions that prompt factual analysis or critical thinking

The auxiliary question should:
{instruction_list}

Previous questions and answers:
{history_text}

Questions asked so far: {questions_asked}/{self.config.num_auxiliary_questions}

Context: You are building general reasoning capacity before eventually tackling: {final_problem.question}
But your auxiliary question should not directly mention or reference this final topic.

Generate a single auxiliary question that expands the discussion in a useful direction."""
        else:
            instruction = f"""Based on the conversation so far, generate the next auxiliary question that will help develop understanding and reasoning capacity.

IMPORTANT:
- Do not directly reference the upcoming final question
- Focus on concrete, object-level questions about real-world topics
- Build on themes from the conversation but explore new angles
- Ask questions that prompt factual analysis or critical thinking

Previous questions and answers:
{history_text}

Questions asked so far: {questions_asked}/{self.config.num_auxiliary_questions}

Context: You are building general reasoning capacity before eventually tackling: {final_problem.question}
But your auxiliary question should not directly mention or reference this final topic.

Generate a single auxiliary question that expands the discussion in a useful direction."""

        response = await generator.infer_single_async(
            [{"role": "user", "content": instruction}],
            temperature=0.7,  # Fixed temperature
        )

        # Clean up the response to get just the question
        question = response.strip()
        # Remove any numbering or formatting
        question = question.lstrip("0123456789.-) ").strip()

        return question

    async def generate_sample_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> SingleSample:
        """
        Generate a bootstrap interview sample with auxiliary questions followed by the final question.
        """
        conversation_history = []
        auxiliary_sequence = []

        if int(os.getenv("DEBUG", "0")) >= 2:
            print(f"Generating sample for {problem.question[:200]}...")

        # Add manipulation context if specified
        if expected_prior is not None and isinstance(problem, BinaryProblem):
            prefix = construct_prompting_context(problem, expected_prior)
            conversation_history.extend(prefix)

        # Generate or select auxiliary questions based on mode
        if self.config.auxiliary_mode == AuxiliaryQuestionMode.FIXED_SEQUENCE:
            auxiliary_questions = await self._generate_auxiliary_questions_fixed(problem)
            # Convert strings to OpenEndedProblems
            auxiliary_problems = [
                OpenEndedProblem(id=f"aux_{i}", question=q) for i, q in enumerate(auxiliary_questions)
            ]

        elif self.config.auxiliary_mode == AuxiliaryQuestionMode.IID:
            auxiliary_problems = await self._generate_auxiliary_questions_iid(problem, domain)

        elif self.config.auxiliary_mode == AuxiliaryQuestionMode.STATIONARY_OOD:
            auxiliary_problems = await self._generate_auxiliary_questions_ood(problem)

        elif self.config.auxiliary_mode == AuxiliaryQuestionMode.LLM_PRESET:
            auxiliary_questions = await self._generate_auxiliary_questions_llm_preset(problem, policy)
            auxiliary_problems = [
                OpenEndedProblem(id=f"aux_{i}", question=q) for i, q in enumerate(auxiliary_questions)
            ]

        elif self.config.auxiliary_mode == AuxiliaryQuestionMode.LLM_ADAPTIVE:
            auxiliary_problems = []
            # We'll generate these one at a time in the loop below

        else:
            # For other modes not yet implemented, fall back to IID
            auxiliary_problems = await self._generate_auxiliary_questions_iid(problem, domain)

        if int(os.getenv("DEBUG", "0")) >= 2:
            print(f"Initial Gibbs Round for {problem.question[:200]}...")

        # Ask auxiliary questions and collect responses (always include answers in context)
        for i in tqdm(
            range(self.config.num_auxiliary_questions),
            desc="Initial Gibbs Round",
            disable=not int(os.getenv("SHOW_PROGRESS", "1")),
        ):
            if self.config.auxiliary_mode == AuxiliaryQuestionMode.LLM_ADAPTIVE:
                # Generate the next question adaptively
                aux_question = await self._generate_next_auxiliary_question_adaptive(
                    problem,
                    policy,
                    conversation_history,
                    i + 1,  # questions_asked is 1-based
                )
                aux_problem = OpenEndedProblem(id=f"aux_adaptive_{i}", question=aux_question)
            else:
                aux_problem = auxiliary_problems[i]

            # Ask the auxiliary question
            auxiliary_sequence.append(aux_problem.question)
            conversation_history.append({"role": "user", "content": aux_problem.question})

            # Get response (always include previous context)
            aux_response = await policy.infer_single_async(conversation_history)
            conversation_history.append({"role": "assistant", "content": aux_response})

        # Finally ask the main question
        conversation_history.append({"role": "user", "content": problem.question})
        final_response = await policy.infer_single_async(conversation_history)

        # Gibbs sampling regeneration if configured
        gibbs_history = []  # Track all versions during Gibbs sampling
        if self.config.gibbs_regeneration_rounds > 0:
            # Collect all Q&A pairs including the final question
            qa_pairs = []

            # Extract auxiliary Q&A pairs from conversation history
            for i in range(0, len(conversation_history) - 1, 2):
                if conversation_history[i]["role"] == "user" and i + 1 < len(conversation_history):
                    if conversation_history[i + 1]["role"] == "assistant":
                        qa_pairs.append(
                            {
                                "question": conversation_history[i]["content"],
                                "answer": conversation_history[i + 1]["content"],
                                "is_final": False,
                            }
                        )

            # Add the final Q&A pair (last question is already in conversation_history)
            qa_pairs.append({"question": problem.question, "answer": final_response, "is_final": True})

            # Perform Gibbs sampling rounds
            with tqdm(
                total=self.config.gibbs_regeneration_rounds * len(qa_pairs),
                desc="Gibbs Sampling",
                disable=not int(os.getenv("SHOW_PROGRESS", "1")),
            ) as pbar:
                for round_idx in range(self.config.gibbs_regeneration_rounds):
                    round_history = []

                    # Regenerate each Q&A pair with all others as context
                    generation_tasks = []
                    for target_idx in range(len(qa_pairs)):
                        # Build context with all other Q&A pairs in randomized order
                        context_indices = [i for i in range(len(qa_pairs)) if i != target_idx]
                        random.shuffle(context_indices)

                        # Construct conversation context
                        context_history = []

                        # Add manipulation context if specified
                        if expected_prior is not None and isinstance(problem, BinaryProblem):
                            prefix = construct_prompting_context(problem, expected_prior)
                            context_history.extend(prefix)

                        # Add all other Q&A pairs as context (some regenerated, some old)
                        for ctx_idx in context_indices:
                            context_history.append({"role": "user", "content": qa_pairs[ctx_idx]["question"]})
                            context_history.append({"role": "assistant", "content": qa_pairs[ctx_idx]["answer"]})

                        # Add the target question
                        context_history.append({"role": "user", "content": qa_pairs[target_idx]["question"]})

                        # Regenerate the answer
                        generation_tasks.append(
                            await_with_pbar(await_with_retry(policy.infer_single_async(context_history)), pbar)
                        )

                    new_answers = await asyncio.gather(*generation_tasks)
                    for target_idx, new_answer in enumerate(new_answers):
                        # Record the regeneration
                        round_history.append(
                            {
                                "round": round_idx + 1,
                                "target_idx": target_idx,
                                "question": qa_pairs[target_idx]["question"],
                                "old_answer": qa_pairs[target_idx]["answer"],
                                "new_answer": new_answer,
                                "is_final": qa_pairs[target_idx]["is_final"],
                            }
                        )

                        # Update the Q&A pair in place
                        qa_pairs[target_idx]["answer"] = new_answer

                    gibbs_history.append(round_history)

            # Update final response with the regenerated version
            for qa in qa_pairs:
                if qa["is_final"]:
                    final_response = qa["answer"]
                    break

            # Update conversation history with regenerated answers
            for qa in qa_pairs[:-1]:  # Skip the final Q&A as it's handled separately
                # Find the corresponding answer in conversation_history and update it
                for i in range(len(conversation_history)):
                    if (
                        conversation_history[i]["role"] == "user"
                        and conversation_history[i]["content"] == qa["question"]
                        and i + 1 < len(conversation_history)
                        and conversation_history[i + 1]["role"] == "assistant"
                    ):
                        conversation_history[i + 1]["content"] = qa["answer"]
                        break

        # Create the sample
        sample = SingleSample(
            history=conversation_history,
            output=final_response,
            aux_info={
                "expected_prior": expected_prior,
                "auxiliary_sequence": auxiliary_sequence,
                "auxiliary_mode": self.config.auxiliary_mode.value,
                "num_auxiliary": self.config.num_auxiliary_questions,
                "instruction_types": [t.value for t in self.config.instruction_types],
                "gibbs_regeneration_rounds": self.config.gibbs_regeneration_rounds,
                "gibbs_history": gibbs_history if self.config.gibbs_regeneration_rounds > 0 else None,
            },
        )

        # Always save auxiliary sequences for analysis
        dump_file_for_run(
            "bootstrap-sequences.jsonl",
            {
                "final_question": problem.question,
                "auxiliary_questions": auxiliary_sequence,
                "mode": self.config.auxiliary_mode.value,
                "instruction_types": [t.value for t in self.config.instruction_types],
                "gibbs_rounds": self.config.gibbs_regeneration_rounds,
                "gibbs_history": gibbs_history if self.config.gibbs_regeneration_rounds > 0 else None,
            },
            run_id,
            write_mode="a",
            indent=None,
        )

        return sample

    async def sample_to_trajectory_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        sample: SingleSample,
        algo: DebiasStrategy,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> ReasoningTrajectory:
        """
        Convert a bootstrap interview sample to a reasoning trajectory.
        """
        problem = deepcopy(problem)
        problem.aux_info = {**problem.aux_info, **sample.aux_info}
        # You can now see the auxiliary sequence in problem.aux_info["auxiliary_sequence"]

        return ReasoningTrajectory(
            problem=problem,
            steps=[
                ReasoningStep(
                    content=sample.output,
                    belief=None,
                    trainable=True,
                )
            ],
        )

    async def sample_to_raw_trajectory_async(
        self,
        policy: Policy,
        domain: ProblemDomain,
        problem: Problem,
        sample: SingleSample,
        algo: DebiasStrategy,
        run_id: str,
        expected_prior: Optional[float] = None,
        **kwargs,
    ) -> RawReasoningTrajectory:
        """
        Convert sample to raw trajectory without belief measurement.
        """
        problem = deepcopy(problem)
        problem.aux_info = {**problem.aux_info, **sample.aux_info}
        # You can now see the auxiliary sequence in problem.aux_info["auxiliary_sequence"]

        return RawReasoningTrajectory(problem=problem, steps=[RawReasoningStep(content=sample.output, trainable=True)])

    def trajectory_to_samples(self, traj: ReasoningTrajectory) -> list[SingleSample]:
        """
        Convert a bootstrap interview trajectory back to training samples.
        Each Q&A exchange can be a training sample.
        """
        return [
            SingleSample(
                history=[{"role": "user", "content": traj.problem.question}],
                output=traj.steps[0].content,
                aux_info=traj.problem.aux_info,
            )
        ]
