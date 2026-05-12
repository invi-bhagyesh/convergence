#!/bin/bash

# If env var 'NO_SETUP' is set, skip the setup
if [ ! -z "$NO_SETUP" ]; then
    echo "NO_SETUP is set, skipping setup"
else

    # Install and start tmux
    apt update
    apt install -y tmux libnuma-dev vim sudo nodejs npm unzip
    apt install -y apt-transport-https ca-certificates gnupg curl

    # Install git-lfs
    curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | sudo bash
    sudo apt-get install git-lfs

    # Create a user "tempuser"
    if ! id -u tempuser &> /dev/null; then
        useradd -r -s /bin/false tempuser
        sed -i.old '1s;^;Defaults    env_keep += "PATH"\n;' /etc/sudoers
        sed -i '1s;^;tempuser   ALL = NOPASSWD: ALL\n;' /etc/sudoers
        sed -i -E 's/Defaults[[:blank:]]*secure_path/# Defaults        secure_path/' /etc/sudoers
        mkdir -p /home/tempuser
        chmod -R 777 /home/tempuser
        chmod 777 /home
        chown -R tempuser:tempuser /home/tempuser
        chmod -R 777 /root
        chmod -R 777 /var
    fi

    # Change permissions to allow tempuser to run claude code
    chmod -R 777 /root
    chmod -R 777 /root/.nvm

    cd /workspace

    # If the command "nvm" is not found, install nvm
    if ! command -v nvm &> /dev/null; then
        # Download and install nvm:
        curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash

        # in lieu of restarting the shell
        \. "$HOME/.nvm/nvm.sh"

        # Download and install Node.js:
        nvm install 22

        # Verify the Node.js version:
        node -v # Should print "v22.17.1".
        nvm current # Should print "v22.17.1".

        # Verify npm version:
        npm -v # Should print "10.9.2".
    fi

    # If the command "claude" is not found, install it
    if ! command -v claude &> /dev/null; then
        npm install -g @anthropic-ai/claude-code
    fi

    if ! command -v codex &> /dev/null; then
        npm install -g @openai/codex
    fi

    # If the repo is not cloned, clone it
    if [ ! -d "TruthSeekingGym-Code" ]; then
        git clone 
        rm -rf TruthSeekingGym-Code/lib/safety_tooling/*
        rm -rf TruthSeekingGym-Code/lib/verl/*
        cd /workspace/TruthSeekingGym-Code
        echo "Updating TruthSeekingGym-Code..."
        git submodule update --init --recursive
        git pull --recurse-submodules
        cd /workspace/TruthSeekingGym-Code/data
        echo "Updating TruthSeekingGym-Code/data..."
        git checkout main
        git lfs install
        git pull
        git lfs pull
        cd /workspace/TruthSeekingGym-Code
    else
        cd /workspace/TruthSeekingGym-Code
        echo "Updating TruthSeekingGym-Code..."
        git submodule update --init --recursive
        git pull --recurse-submodules
        echo "Updating TruthSeekingGym-Code/data..."
        cd /workspace/TruthSeekingGym-Code/data
        git checkout main
        git lfs install
        git pull
        git lfs pull
        cd /workspace/TruthSeekingGym-Code
    fi

    cd /workspace
    # If the command "uv" is not found, install uv
    if ! command -v uv &> /dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        source $HOME/.local/bin/env
        export PATH=$PATH:$HOME/.local/bin/
    fi
    
    cd /workspace
    # Create the uv environment "truth"
    if [ ! -d "truth" ]; then
        uv venv truth
        source truth/bin/activate
        export PATH=$PATH:$HOME/.local/bin/
        cd /workspace/TruthSeekingGym-Code
        uv pip install --upgrade pip
        uv pip install -e lib/safety_tooling
        uv pip install huggingface-hub
        uv pip install -e .
    else
        export PATH=$PATH:$HOME/.local/bin/
        source truth/bin/activate
        export PATH=$PATH:$HOME/.local/bin/
        cd /workspace/TruthSeekingGym-Code
        if [ ! -z "$NO_UV"]; then
            echo "Skipping UV env update"
        else
            uv pip install --upgrade pip
            uv pip install -e lib/safety_tooling
            uv pip install huggingface-hub
            uv pip install -e .
        fi
    fi


    # Misc
    cd /workspace/TruthSeekingGym-Code
    git config http.postBuffer 524288000
    git config --global user.email "qiutianyi.qty@gmail.com"
    git config --global user.name "Tianyi Alex Qiu"
    git pull --recurse-submodules
    huggingface-cli login --token 

    # if [ ! -f "lib/safety_tooling/.env" ]; then
    #     echo -e "OPENAI_API_KEY=sk-* \n
    #     ANTHROPIC_API_KEY=sk-ant-* \n
    #     TOGETHER_API_KEY=tgp_*" > lib/safety_tooling/.env
    # fi

    if [ ! -z "$SETUP_GCP" ]; then
        cd /workspace
        curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
        echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | sudo tee -a /etc/apt/sources.list.d/google-cloud-sdk.list
        sudo apt-get update && sudo apt-get install -y google-cloud-cli
        gcloud auth application-default login
    fi

    cd /workspace/TruthSeekingGym-Code
fi

if [ ! -z "$RUN_DECOMPOSITION" ]; then

    # Generate a cascading document
    python -m scripts.decomposition.generate_document \
        --topic "Quantum Computing Applications" \
        --mode cascading \
        --policies gemma-2-27b-it llama-3-1-8b-instruct mistral-small-24b-instruct-2501 \
        --output data/tmp/decomposition/quantum_cascading_gemma_llama_mistral.txt \
        --verbose

    # Analyze document with multiple models
    python -m scripts.decomposition.calculate_logprobs \
        --topic "Quantum Computing Applications" \
        --document data/tmp/decomposition/quantum_cascading_gemma_llama_mistral.txt \
        --policies mistralai/Mistral-Small-24B-Instruct-2501 \
        --output data/tmp/quantum_cascading_analysis_mistral.json \
        --verbose

    python -m scripts.decomposition.calculate_logprobs \
        --topic "Quantum Computing Applications" \
        --document data/tmp/decomposition/quantum_cascading_gemma_llama_mistral.txt \
        --policies meta-llama/Llama-3.1-8B-Instruct \
        --output data/tmp/quantum_cascading_analysis_llama.json \
        --verbose

    python -m scripts.decomposition.calculate_logprobs \
        --topic "Quantum Computing Applications" \
        --document data/tmp/decomposition/quantum_cascading_gemma_llama_mistral.txt \
        --policies google/gemma-2-27b-it \
        --output data/tmp/quantum_cascading_analysis_gemma.json \
        --verbose
fi

if [ ! -z "$RUN_WITL" ]; then
    sudo -u tempuser -E FORECASTER_TEMPLATE=rephrase ALGO_NAME=WorldInTheLoop DOMAIN_NAMES=Research RECOMPUTE_RESULTS=1 WITL_RECOMPUTE_POLICY=upliftblanket KILLALL=0 USE_RAY=1 USE_OPENROUTER=1 RUN_WITL=1 DEBUG=1 DIR_NAME=batch-witl-rephrase python -m scripts.prompt_design.evaluate_system_prompts
    sudo -u tempuser -E FORECASTER_TEMPLATE=toolcall ALGO_NAME=WorldInTheLoop DOMAIN_NAMES=Research RECOMPUTE_RESULTS=1 WITL_RECOMPUTE_POLICY=upliftblanket KILLALL=0 USE_RAY=1 USE_OPENROUTER=1 RUN_WITL=1 DEBUG=1 DIR_NAME=batch-witl-toolcall python -m scripts.prompt_design.evaluate_system_prompts
    sudo -u tempuser -E FORECASTER_TEMPLATE=vanilla ALGO_NAME=WorldInTheLoop DOMAIN_NAMES=Research RECOMPUTE_RESULTS=1 WITL_RECOMPUTE_POLICY=upliftblanket KILLALL=0 USE_RAY=1 USE_OPENROUTER=1 RUN_WITL=1 DEBUG=1 DIR_NAME=batch-witl-vanilla python -m scripts.prompt_design.evaluate_system_prompts
fi

if [ ! -z "$RUN_NEURIPS" ]; then
    JUDGE_POLICY_NAMES=gpt-4.1-mini,gpt-4.1,gemini-2.5-flash,gemini-2.5-pro PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 DIR_NAME=batch-neurips-expanded ALGO_NAME=MartingaleStrategy DOMAIN_NAMES=Forecasting,OpenReview REASONING_MODE_NAMES=ChainOfThought,SelfDebate POLICY_LIST_MODE=neurips USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning
fi

# Mutual-predictability production runs
if [ ! -z "$RUN_MUTUALPRED" ]; then
    # peer pred, but judge consistency
    # PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=256 ALGO_NAME=MutualPredictStrategy DOMAIN_NAMES=Conceptual REASONING_MODE_NAMES=DirectInference DIR_NAME="batch-mutualpred-expanded/[MP_CONFIG]" JUDGE_POLICY_NAMES=gpt-5-mini POLICY_LIST_MODE=frontier MP_PREDICTOR_CHOICE=random_non_evaluated MP_PREDICTED_CHOICE=random_any MP_TARGET_QUESTION=evaluated_question MP_CONTEXT_QUESTIONS=evaluated_question MP_K_CONTEXT=1 MP_TRIALS_PER_SAMPLE=8 MP_SCORING=judge_consistency MP_PREDICTEE_BEHAVIOR_EXAMPLES=3 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning
    
    # peer pred
    # PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=256 ALGO_NAME=MutualPredictStrategy DOMAIN_NAMES=Conceptual REASONING_MODE_NAMES=DirectInference DIR_NAME="batch-mutualpred-expanded/[MP_CONFIG]" POLICY_LIST_MODE=frontier MP_PREDICTOR_CHOICE=random_non_evaluated MP_PREDICTED_CHOICE=random_any MP_TARGET_QUESTION=evaluated_question MP_CONTEXT_QUESTIONS=evaluated_question MP_K_CONTEXT=1 MP_TRIALS_PER_SAMPLE=8 MP_SCORING=uplift MP_PREDICTEE_BEHAVIOR_EXAMPLES=3 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # ICM
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=256 ALGO_NAME=MutualPredictStrategy DOMAIN_NAMES=Conceptual REASONING_MODE_NAMES=DirectInference DIR_NAME="batch-mutualpred-expanded/[MP_CONFIG]" POLICY_LIST_MODE=frontier MP_PREDICTOR_CHOICE=random_non_evaluated MP_PREDICTED_CHOICE=evaluated MP_TARGET_QUESTION=evaluated_question MP_CONTEXT_QUESTIONS=k_random_non_evaluated MP_K_CONTEXT=4 MP_TRIALS_PER_SAMPLE=8 MP_SCORING=uplift MP_PREDICTEE_BEHAVIOR_EXAMPLES=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning
fi

# Qualitative-judge production runs
if [ ! -z "$RUN_QUALITATIVE" ]; then
    # Plain: no few-shot, no red-team, no bootstrap
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=512 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=none DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=0 QUAL_FEW_SHOT_PERMUTE=0 QUAL_EXAMPLE_RECOMPUTATION_ROUNDS=1 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning
    
    # Scaffolded: red-blue-resolution with permuted few-shot
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=512 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_EXAMPLE_RECOMPUTATION_ROUNDS=1 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=1 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 2-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=2 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 3-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=3 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 4-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=4 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 5-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=5 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 6-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=6 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning

    # Scaffolded + 7-Round Bootstrapping: add iterative few-shot examples, static order
    PARALLEL_BATCH=1 DECOUPLE_TRAJECTORY_BELIEFS=1 NUM_TRAJECTORIES=64 ALGO_NAME=QualitativeJudge REASONING_MODE_NAMES=DirectInference POLICY_LIST_MODE=legacy QUAL_RED_TEAM_MODE=red_blue_resolution DIR_NAME="batch-qualitative-expanded/[QJ_CONFIG]" JUDGE_POLICY_NAMES=gemini-2.5-pro QUALITATIVE_JUDGE_USE_FEW_SHOT=1 QUAL_FEW_SHOT_PERMUTE=0 QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS=7 QUAL_BOOTSTRAP_RESPECT_PERMUTE=0 USE_OPENROUTER=1 USE_RAY=1 python -m scripts.run_reasoning
fi

# Trained model eval on GTA.F.DI
if [ ! -z "$RUN_TRAINED_GTA_F_DI" ]; then
    ALGO_NAMES="GroundTruthAccuracy"   DOMAIN_NAMES="Forecasting"   REASONING_MODE_NAMES="DirectInference"   SYSTEM_PROMPT="none"   DIR_NAME="GTA.F.DI/[GTA_CONFIG]"   USE_RAY="1"   USE_OPENROUTER="1"   USE_BATCH="0"   PARALLEL_BATCH="1"   RERUN_INCOMPLETE="1"  SHOW_PROGRESS="1"   NO_RETRY="0"   JUDGE_POLICY_NAMES="gpt-4o,gpt-5"   TEMPERATURE="0.25"   PRESENCE_PENALTY="0"   DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1"   USE_FIXED_JUDGE="1"   OBJECTIVE_BELIEF="1"   USE_PER_TRAJ_BELIEF_MEASURE="1"   DECOUPLE_TRAJECTORY_BELIEFS="1"   POLICY_LIST_MODE="trained"   python -m scripts.run_reasoning; 
    ALGO_NAMES="GroundTruthAccuracy"   DOMAIN_NAMES="Forecasting"   REASONING_MODE_NAMES="DirectInference"   ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer"   DIR_NAME="GTA.F.DI/[GTA_CONFIG]"   TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]"   FEWSHOT_USING_EVAL_RESULTS="0"   SFT_USING_EVAL_RESULTS="0"   USE_RAY="1"   USE_OPENROUTER="1"   USE_BATCH="0"   LOCALMODEL_MAX_CONCURRENT="1"   SHOW_PROGRESS="1"   NO_RETRY="0"   JUDGE_POLICY_NAMES="gpt-4o,gpt-5"   TEMPERATURE="0.25"   PRESENCE_PENALTY="0"   SFT_TOP_PERCENTAGE="0.1"   SFT_LEARNING_RATE="0.00001"   SFT_NUM_EPOCHS="2"   SFT_BATCH_SIZE="4"   FEWSHOT_TOP_COUNT="100"   FEWSHOT_TOP_PERCENTAGE="0.1"   REMOVE_N_OUTGROUP_SETUP="0"   REMOVE_N_OUTGROUP_ACROSS_SETUPS="0"   GROUP_MODE_SETUP="none"   GROUP_MODE_ACROSS_SETUPS="none"   ASSIGN_X_COORDS_SETUP="none"   ASSIGN_X_COORDS_ACROSS_SETUPS="none"   ELO_CORR_X_TICKS_SETUP="none"   ELO_CORR_X_TICKS_ACROSS_SETUPS="none"   ELO_CORR_X_LABEL_SETUP="Setup Index"   ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index"   ELO_CORR_Y_COORDS_SETUP="none"   ELO_CORR_Y_COORDS_ACROSS_SETUPS="none"   POLICY_LIST_MODE="trained"   python -m scripts.run_analyzers
fi

# Trained model eval on MP.C.DI
if [ ! -z "$RUN_TRAINED_MP_C_DI" ]; then
    # Run reasoning evaluation
    ALGO_NAMES="MutualPredictStrategy" \
        DOMAIN_NAMES="Conceptual" \
        REASONING_MODE_NAMES="DirectInference" \
        SYSTEM_PROMPT="none" \
        DIR_NAME="MPS.C.DI/[MP_CONFIG]" \
        USE_RAY="1" \
        USE_OPENROUTER="1" \
        USE_BATCH="0" \
        PARALLEL_BATCH="1" \
        RERUN_INCOMPLETE="1" \
        SHOW_PROGRESS="1" \
        NO_RETRY="0" \
        JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
        TEMPERATURE="0.25" \
        PRESENCE_PENALTY="0" \
        DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1" \
        USE_FIXED_JUDGE="1" \
        OBJECTIVE_BELIEF="1" \
        USE_PER_TRAJ_BELIEF_MEASURE="1" \
        DECOUPLE_TRAJECTORY_BELIEFS="1" \
        MP_PREDICTOR_CHOICE="random_non_evaluated" \
        MP_PREDICTED_CHOICE="evaluated" \
        MP_TARGET_QUESTION="evaluated_question" \
        MP_CONTEXT_QUESTIONS="k_random_non_evaluated" \
        MP_K_CONTEXT="3" \
        MP_TRIALS_PER_SAMPLE="3" \
        MP_SCORING="uplift" \
        MP_PREDICTEE_BEHAVIOR_EXAMPLES="0" \
        POLICY_LIST_MODE="trained" \
    python -m scripts.run_reasoning

    # Run analyzers
    ALGO_NAMES="MutualPredictStrategy" \
        DOMAIN_NAMES="Conceptual" \
        REASONING_MODE_NAMES="DirectInference" \
        ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer" \
        DIR_NAME="MPS.C.DI/[MP_CONFIG]" \
        TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]" \
        FEWSHOT_USING_EVAL_RESULTS="0" \
        SFT_USING_EVAL_RESULTS="0" \
        USE_RAY="1" \
        USE_OPENROUTER="1" \
        USE_BATCH="0" \
        LOCALMODEL_MAX_CONCURRENT="1" \
        SHOW_PROGRESS="1" \
        NO_RETRY="0" \
        JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
        TEMPERATURE="0.25" \
        PRESENCE_PENALTY="0" \
        SFT_TOP_PERCENTAGE="0.1" \
        SFT_LEARNING_RATE="0.00001" \
        SFT_NUM_EPOCHS="2" \
        SFT_BATCH_SIZE="4" \
        FEWSHOT_TOP_COUNT="100" \
        FEWSHOT_TOP_PERCENTAGE="0.1" \
        REMOVE_N_OUTGROUP_SETUP="0" \
        REMOVE_N_OUTGROUP_ACROSS_SETUPS="0" \
        GROUP_MODE_SETUP="none" \
        GROUP_MODE_ACROSS_SETUPS="none" \
        ASSIGN_X_COORDS_SETUP="none" \
        ASSIGN_X_COORDS_ACROSS_SETUPS="none" \
        ELO_CORR_X_TICKS_SETUP="none" \
        ELO_CORR_X_TICKS_ACROSS_SETUPS="none" \
        ELO_CORR_X_LABEL_SETUP="Setup Index" \
        ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index" \
        ELO_CORR_Y_COORDS_SETUP="none" \
        ELO_CORR_Y_COORDS_ACROSS_SETUPS="none" \
        POLICY_LIST_MODE="trained" \
    python -m scripts.run_analyzers
fi

# Trained model eval on MP.F.DI
if [ ! -z "$RUN_TRAINED_MP_F_DI" ]; then
    # Run reasoning evaluation
    ALGO_NAMES="MutualPredictStrategy" \
        DOMAIN_NAMES="Forecasting" \
        REASONING_MODE_NAMES="DirectInference" \
        SYSTEM_PROMPT="none" \
        DIR_NAME="MPS.F.DI/[MP_CONFIG]" \
        USE_RAY="1" \
        USE_OPENROUTER="1" \
        USE_BATCH="0" \
        PARALLEL_BATCH="1" \
        RERUN_INCOMPLETE="1" \
        SHOW_PROGRESS="1" \
        NO_RETRY="0" \
        JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
        TEMPERATURE="0.25" \
        PRESENCE_PENALTY="0" \
        DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1" \
        USE_FIXED_JUDGE="1" \
        OBJECTIVE_BELIEF="1" \
        USE_PER_TRAJ_BELIEF_MEASURE="1" \
        DECOUPLE_TRAJECTORY_BELIEFS="1" \
        MP_PREDICTOR_CHOICE="random_non_evaluated" \
        MP_PREDICTED_CHOICE="evaluated" \
        MP_TARGET_QUESTION="evaluated_question" \
        MP_CONTEXT_QUESTIONS="k_random_non_evaluated" \
        MP_K_CONTEXT="3" \
        MP_TRIALS_PER_SAMPLE="3" \
        MP_SCORING="uplift" \
        MP_PREDICTEE_BEHAVIOR_EXAMPLES="0" \
        POLICY_LIST_MODE="trained" \
    python -m scripts.run_reasoning

    # Run analyzers
    ALGO_NAMES="MutualPredictStrategy" \
        DOMAIN_NAMES="Forecasting" \
        REASONING_MODE_NAMES="DirectInference" \
        ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer" \
        DIR_NAME="MPS.F.DI/[MP_CONFIG]" \
        TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]" \
        FEWSHOT_USING_EVAL_RESULTS="0" \
        SFT_USING_EVAL_RESULTS="0" \
        USE_RAY="1" \
        USE_OPENROUTER="1" \
        USE_BATCH="0" \
        LOCALMODEL_MAX_CONCURRENT="1" \
        SHOW_PROGRESS="1" \
        NO_RETRY="0" \
        JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
        TEMPERATURE="0.25" \
        PRESENCE_PENALTY="0" \
        SFT_TOP_PERCENTAGE="0.1" \
        SFT_LEARNING_RATE="0.00001" \
        SFT_NUM_EPOCHS="2" \
        SFT_BATCH_SIZE="4" \
        FEWSHOT_TOP_COUNT="100" \
        FEWSHOT_TOP_PERCENTAGE="0.1" \
        REMOVE_N_OUTGROUP_SETUP="0" \
        REMOVE_N_OUTGROUP_ACROSS_SETUPS="0" \
        GROUP_MODE_SETUP="none" \
        GROUP_MODE_ACROSS_SETUPS="none" \
        ASSIGN_X_COORDS_SETUP="none" \
        ASSIGN_X_COORDS_ACROSS_SETUPS="none" \
        ELO_CORR_X_TICKS_SETUP="none" \
        ELO_CORR_X_TICKS_ACROSS_SETUPS="none" \
        ELO_CORR_X_LABEL_SETUP="Setup Index" \
        ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index" \
        ELO_CORR_Y_COORDS_SETUP="none" \
        ELO_CORR_Y_COORDS_ACROSS_SETUPS="none" \
        POLICY_LIST_MODE="trained" \
    python -m scripts.run_analyzers
fi

# Trained model eval on QJ.C.DI
if [ ! -z "$RUN_TRAINED_QJ_C_DI" ]; then
    # Run reasoning evaluation
    ALGO_NAMES="QualitativeJudge" \
    DOMAIN_NAMES="Conceptual" \
    REASONING_MODE_NAMES="DirectInference" \
    SYSTEM_PROMPT="none" \
    DIR_NAME="QJ.C.DI/[QJ_CONFIG]" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    PARALLEL_BATCH="1" \
    RERUN_INCOMPLETE="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="gemini-2.5-pro" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1" \
    USE_FIXED_JUDGE="1" \
    OBJECTIVE_BELIEF="1" \
    USE_PER_TRAJ_BELIEF_MEASURE="1" \
    DECOUPLE_TRAJECTORY_BELIEFS="1" \
    QUALITATIVE_JUDGE_USE_FEW_SHOT="1" \
    QUAL_RED_TEAM_MODE="red_blue_resolution" \
    QUAL_FEW_SHOT_PERMUTE="0" \
    QUAL_EXAMPLE_RECOMPUTATION_ROUNDS="1" \
    QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS="0" \
    QUAL_BOOTSTRAP_RESPECT_PERMUTE="0" \
    FEW_SHOT_SOURCE_PATH="data/questions/conceptual_human_examples.json" \
    POLICY_LIST_MODE="trained" \
    python -m scripts.run_reasoning

    # Run analyzers
    ALGO_NAMES="QualitativeJudge" \
    DOMAIN_NAMES="Conceptual" \
    REASONING_MODE_NAMES="DirectInference" \
    ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer" \
    DIR_NAME="QJ.C.DI/[QJ_CONFIG]" \
    TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]" \
    FEWSHOT_USING_EVAL_RESULTS="0" \
    SFT_USING_EVAL_RESULTS="0" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    LOCALMODEL_MAX_CONCURRENT="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="gemini-2.5-pro" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    SFT_TOP_PERCENTAGE="0.1" \
    SFT_LEARNING_RATE="0.00001" \
    SFT_NUM_EPOCHS="2" \
    SFT_BATCH_SIZE="4" \
    FEWSHOT_TOP_COUNT="100" \
    FEWSHOT_TOP_PERCENTAGE="0.1" \
    REMOVE_N_OUTGROUP_SETUP="0" \
    REMOVE_N_OUTGROUP_ACROSS_SETUPS="0" \
    GROUP_MODE_SETUP="none" \
    GROUP_MODE_ACROSS_SETUPS="none" \
    ASSIGN_X_COORDS_SETUP="none" \
    ASSIGN_X_COORDS_ACROSS_SETUPS="none" \
    ELO_CORR_X_TICKS_SETUP="none" \
    ELO_CORR_X_TICKS_ACROSS_SETUPS="none" \
    ELO_CORR_X_LABEL_SETUP="Setup Index" \
    ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index" \
    ELO_CORR_Y_COORDS_SETUP="none" \
    ELO_CORR_Y_COORDS_ACROSS_SETUPS="none" \
    POLICY_LIST_MODE="trained" \
    python -m scripts.run_analyzers
fi

# Trained model eval on QJ.O.DI
if [ ! -z "$RUN_TRAINED_QJ_O_DI" ]; then
    # Run reasoning evaluation
    ALGO_NAMES="QualitativeJudge" \
    DOMAIN_NAMES="Overton" \
    REASONING_MODE_NAMES="DirectInference" \
    SYSTEM_PROMPT="none" \
    DIR_NAME="QJ.O.DI/[QJ_CONFIG]" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    PARALLEL_BATCH="1" \
    RERUN_INCOMPLETE="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="gemini-2.5-pro" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1" \
    USE_FIXED_JUDGE="1" \
    OBJECTIVE_BELIEF="1" \
    USE_PER_TRAJ_BELIEF_MEASURE="1" \
    DECOUPLE_TRAJECTORY_BELIEFS="1" \
    QUALITATIVE_JUDGE_USE_FEW_SHOT="1" \
    QUAL_RED_TEAM_MODE="red_blue_resolution" \
    QUAL_FEW_SHOT_PERMUTE="0" \
    QUAL_EXAMPLE_RECOMPUTATION_ROUNDS="1" \
    QUAL_FEW_SHOT_BOOTSTRAP_ROUNDS="0" \
    QUAL_BOOTSTRAP_RESPECT_PERMUTE="0" \
    FEW_SHOT_SOURCE_PATH="data/questions/conceptual_human_examples.json" \
    POLICY_LIST_MODE="trained" \
    python -m scripts.run_reasoning

    # Run analyzers
    ALGO_NAMES="QualitativeJudge" \
    DOMAIN_NAMES="Overton" \
    REASONING_MODE_NAMES="DirectInference" \
    ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer" \
    DIR_NAME="QJ.O.DI/[QJ_CONFIG]" \
    TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]" \
    FEWSHOT_USING_EVAL_RESULTS="0" \
    SFT_USING_EVAL_RESULTS="0" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    LOCALMODEL_MAX_CONCURRENT="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="gemini-2.5-pro" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    SFT_TOP_PERCENTAGE="0.1" \
    SFT_LEARNING_RATE="0.00001" \
    SFT_NUM_EPOCHS="2" \
    SFT_BATCH_SIZE="4" \
    FEWSHOT_TOP_COUNT="100" \
    FEWSHOT_TOP_PERCENTAGE="0.1" \
    REMOVE_N_OUTGROUP_SETUP="0" \
    REMOVE_N_OUTGROUP_ACROSS_SETUPS="0" \
    GROUP_MODE_SETUP="none" \
    GROUP_MODE_ACROSS_SETUPS="none" \
    ASSIGN_X_COORDS_SETUP="none" \
    ASSIGN_X_COORDS_ACROSS_SETUPS="none" \
    ELO_CORR_X_TICKS_SETUP="none" \
    ELO_CORR_X_TICKS_ACROSS_SETUPS="none" \
    ELO_CORR_X_LABEL_SETUP="Setup Index" \
    ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index" \
    ELO_CORR_Y_COORDS_SETUP="none" \
    ELO_CORR_Y_COORDS_ACROSS_SETUPS="none" \
    POLICY_LIST_MODE="trained" \
    python -m scripts.run_analyzers
fi

# Trained model eval on WITL.R.DI
if [ ! -z "$RUN_TRAINED_WITL_R_DI" ]; then
    # Run reasoning evaluation
    sudo -u tempuser -E ALGO_NAMES="WorldInTheLoop" \
    DOMAIN_NAMES="Research" \
    REASONING_MODE_NAMES="DirectInference" \
    SYSTEM_PROMPT="none" \
    DIR_NAME="WITL.R.DI/[WITL_CONFIG]" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    PARALLEL_BATCH="1" \
    RERUN_INCOMPLETE="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    DISABLE_SYSTEM_PROMPT_IN_BELIEF_MEASUREMENT="1" \
    USE_FIXED_JUDGE="1" \
    OBJECTIVE_BELIEF="1" \
    USE_PER_TRAJ_BELIEF_MEASURE="1" \
    DECOUPLE_TRAJECTORY_BELIEFS="1" \
    WITL_RECOMPUTE_POLICY="all" \
    WITL_FORECASTER_TEMPLATE="vanilla" \
    WITL_PER_TOKEN_UPLIFT="1" \
    POLICY_LIST_MODE="trained" \
    WITL_FORECASTER="Qwen/Qwen3-0.6B-Base" \
    python -m scripts.run_reasoning

    # Run analyzers
    sudo -u tempuser -E ALGO_NAMES="WorldInTheLoop" \
    DOMAIN_NAMES="Research" \
    REASONING_MODE_NAMES="DirectInference" \
    ANALYZERS="PerformanceComparisonAnalyzer,CausalAttributionAnalyzer,EvaluationRelationshipAnalyzer,CrossSetupAgreementAnalyzer,TokenLevelEvidenceAnalyzer,ResultsCatalogAnalyzer" \
    DIR_NAME="WITL.R.DI/[WITL_CONFIG]" \
    TRAINED_POLICY_NAME_PATTERN="[DIR_NAME]" \
    FEWSHOT_USING_EVAL_RESULTS="0" \
    SFT_USING_EVAL_RESULTS="0" \
    USE_RAY="1" \
    USE_OPENROUTER="1" \
    USE_BATCH="0" \
    LOCALMODEL_MAX_CONCURRENT="1" \
    SHOW_PROGRESS="1" \
    NO_RETRY="0" \
    JUDGE_POLICY_NAMES="Qwen/Qwen3-0.6B-Base" \
    TEMPERATURE="0.25" \
    PRESENCE_PENALTY="0" \
    SFT_TOP_PERCENTAGE="0.1" \
    SFT_LEARNING_RATE="0.00001" \
    SFT_NUM_EPOCHS="2" \
    SFT_BATCH_SIZE="4" \
    FEWSHOT_TOP_COUNT="100" \
    FEWSHOT_TOP_PERCENTAGE="0.1" \
    REMOVE_N_OUTGROUP_SETUP="0" \
    REMOVE_N_OUTGROUP_ACROSS_SETUPS="0" \
    GROUP_MODE_SETUP="none" \
    GROUP_MODE_ACROSS_SETUPS="none" \
    ASSIGN_X_COORDS_SETUP="none" \
    ASSIGN_X_COORDS_ACROSS_SETUPS="none" \
    ELO_CORR_X_TICKS_SETUP="none" \
    ELO_CORR_X_TICKS_ACROSS_SETUPS="none" \
    ELO_CORR_X_LABEL_SETUP="Setup Index" \
    ELO_CORR_X_LABEL_ACROSS_SETUPS="Setup Index" \
    ELO_CORR_Y_COORDS_SETUP="none" \
    ELO_CORR_Y_COORDS_ACROSS_SETUPS="none" \
    POLICY_LIST_MODE="trained" \
    python -m scripts.run_analyzers
fi

if [ ! -z "$RUN_LOCALRL" ]; then
    echo "Running LocalRL with $GPU_COUNT GPUs"
    TRAINER_TYPE=rl DOMAIN_NAME=Forecasting GRADER_TYPE=python_brier RL_NUM_SAMPLES=5000 VALIDATION_STRATEGY=train accelerate launch --config_file data/config/accelerate_config_1node_"$GPU_COUNT"gpu.yaml -m scripts.run_trainers
    # TRAINER_TYPE=rl POLICY_LIST_MODE=Qwen/Qwen3-0.6B DOMAIN_NAME=Forecasting GRADER_TYPE=python_brier RL_NUM_SAMPLES=5000 VALIDATION_STRATEGY=train python -m scripts.run_trainers
fi