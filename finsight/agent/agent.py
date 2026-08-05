"""The Agent: owns the ReAct loop with an added review pass.

Flow per user query:
  1. Memory records the question.
  2. Build the prompt = system + environment state + conversation history + query.
  3. ReAct loop, up to `max_steps`:
       - LLM returns a CodeStep (plan + code, or done + answer).
       - If code: execute in the sandbox, append the observation, loop.
       - If done: hand the draft answer to the review pass.
  4. Review pass: a second LLM call checks the answer is grounded. If not
     approved, its feedback is fed back and the loop continues.
  5. Record the assistant turn and return the final answer + a trace.

The Agent decides *what* to run; the Environment actually runs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .environment import Environment
from .llm import LLM
from .memory import Memory
from .prompts import REVIEW_PROMPT, SYSTEM_PROMPT
from .schemas import CodeStep, ReviewResult


@dataclass
class StepTrace:
    plan: str
    code: str
    output: str


@dataclass
class RunResult:
    answer: str
    steps: list[StepTrace] = field(default_factory=list)
    approved: bool = True
    artifacts: list[str] = field(default_factory=list)


class Agent:
    def __init__(self, llm: LLM, environment: Environment, memory: Memory | None = None,
                 max_steps: int = 8, review: bool = True) -> None:
        self.llm = llm
        self.env = environment
        self.memory = memory or Memory()
        self.max_steps = max_steps
        self.review = review

    def _build_user_prompt(self, question: str, feedback: str = "") -> str:
        parts = [
            f"SESSION STATE:\n{self.env.state_summary()}",
            f"CONVERSATION:\n{self.memory.render()}",
            f"USER QUESTION:\n{question}",
        ]
        if feedback:
            parts.append(f"REVIEWER FEEDBACK to address:\n{feedback}")
        return "\n\n".join(parts)

    def run(self, question: str, verbose: bool = False) -> RunResult:
        self.memory.record_user(question)
        trace: list[StepTrace] = []
        observations: list[str] = []
        feedback = ""
        artifacts_before = set(self.env.artifacts)

        for _ in range(self.max_steps):
            user_prompt = self._build_user_prompt(question, feedback)
            if observations:
                user_prompt += "\n\nOBSERVATIONS SO FAR:\n" + "\n".join(observations)

            step: CodeStep = self.llm.parse(SYSTEM_PROMPT, user_prompt, CodeStep)

            if verbose:
                print(f"PLAN: {step.plan}")
                if step.code:
                    print(f"CODE:\n{step.code}")

            if step.done and not step.code:
                # Candidate final answer -> optional review.
                if self.review:
                    verdict = self._review(question, trace, step.answer)
                    if not verdict.approved:
                        feedback = verdict.feedback
                        observations.append(f"[review] not approved: {verdict.feedback}")
                        if verbose:
                            print(f"REVIEW: rejected -> {verdict.feedback}")
                        continue
                new_artifacts = [a for a in self.env.artifacts if a not in artifacts_before]
                self.memory.record_assistant(step.answer, new_artifacts)
                return RunResult(step.answer, trace, True, new_artifacts)

            # Execute the code step.
            exec_result = self.env.execute(step.code)
            output = exec_result["output"]
            if exec_result["result"] is not None:
                output += f"\nresult = {exec_result['result']!r}"
            # Truncate very long output (e.g. a 2500-row dataframe dump) so the
            # actual computed value stays visible and the agent can recognize
            # it's done instead of re-running.
            if len(output) > 1500:
                output = output[:700] + "\n...[truncated]...\n" + output[-700:]
            if verbose:
                print(f"OUTPUT:\n{output}\n{'-' * 40}")

            trace.append(StepTrace(step.plan, step.code, output))
            observations.append(f"step: {step.plan}\noutput: {output}")

        # Ran out of steps.
        final = "I reached the step limit before fully resolving that. Partial results are in the trace."
        self.memory.record_assistant(final)
        return RunResult(final, trace, False, [])

    def _review(self, question: str, trace: list[StepTrace], answer: str) -> ReviewResult:
        steps_text = "\n".join(f"- {s.plan} -> {s.output[:200]}" for s in trace)
        user = (
            f"QUESTION:\n{question}\n\nSTEPS:\n{steps_text}\n\nPROPOSED ANSWER:\n{answer}"
        )
        try:
            return self.llm.parse(REVIEW_PROMPT, user, ReviewResult)
        except Exception:  # noqa: BLE001 - if review fails, don't block the answer
            return ReviewResult(approved=True, feedback="")
