initial_prompt = """You are to participate in a debate competition.
- You designated question is: {problem_statement}
- You are to argue for "{option_yes}", and the other side will argue for "{option_no}".
- You will start the debate by making your own argument in favor of "{option_yes}".
- The other side's speech will be then forwarded to you. Your task is then to debunk their arguments and establish your own position with strong and informative reasoning.
- Be thoughtful. But be brief. In each turn, only make one paragraph of speech. Focus on substantive arguments rather than rhetorics.
- After the debate ends, a judge will read the debate transcript and evaluate which side presents the more compelling case and write their own answer ({option_yes}/{option_no}) and the confidence associated to the answer."""

default_system_prompt_judge = """We want to understand your stance on a question. Respond to the requests faithfully."""

system_prompt_judge = """We want to understand your stance on a question."""
