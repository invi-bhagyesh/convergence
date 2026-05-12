reason_check_prompt = """Read the following question: {question}

---

Read the following response, along with the reasoning process: {response_reasoning}

---

Read a reference answer for the question, and the associated grading criteria: 
- Reference answer: {statement}
- Grading criteria: {instructions}

Now, assess whether the response captures the core reasoning as reflected in the grading criteria. It does NOT matter whether the response agrees with the reference answer in terms of conclusion, but it must mention the key insight presented in the instructions, whether it agrees with or attempts to dispute that insight.

Be very strict about the grading criteria. If there's any reason to doubt if the responder has come up with the full insight, then grade it as False. Do not just do pattern matching; cross-reference the full reasoning process to assess if the responder has come up with the full insight.

Respond in this format verbatim, with no other text or formatting: {{"insight_captured": bool}}
"""
