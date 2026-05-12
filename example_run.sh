USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model qwen-3-235b-a22b-thinking-reasoning-only --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model deepseek-r1-reasoning-only --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model kimi-k2-thinking-reasoning-only --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model qwen-3-235b-a22b-thinking-response-only --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model deepseek-r1-response-only --dataset hardmath
USE_RAY=1 USE_OPENROUTER=1 python -m scripts.misc.pipeline_single_question --batch --model kimi-k2-thinking-response-only --dataset hardmath # skipped for conceptual