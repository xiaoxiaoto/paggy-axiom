"""通用 Agent Loop 执行器：组合 pydantic-ai 原生 Tool-Calling Loop 与外层 Reflect/Budget 校验循环。"""

from collections.abc import Callable

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart

from src.contracts.domains.agent_loop import AgentLoopTrace, LoopStepRecord


class AgentLoopRunner:
    """运行带预算检查、工具调用追踪与确定性 Verifier 反射修正的 Agent Loop。"""

    @staticmethod
    def _extract_tool_names(messages: list[ModelMessage], output_tool_prefix: str = "final_result") -> list[str]:
        """从本轮新增消息中提取非最终输出类的工具调用名称。"""
        names: list[str] = []
        for msg in messages:
            if not isinstance(msg, ModelResponse):
                continue
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and not part.tool_name.startswith(output_tool_prefix):
                    names.append(part.tool_name)
        return names

    @classmethod
    def run_reflect_loop[DepsT, OutputT](
        cls,
        *,
        loop_name: str,
        agent: Agent[DepsT, OutputT],
        user_prompt: str,
        deps: DepsT,
        subject_key: str = "",
        max_iterations: int = 3,
        max_requests_per_iteration: int = 8,
        verifier: Callable[[OutputT], tuple[bool, str]] | None = None,
        budget_checker: Callable[[], None] | None = None,
        on_tokens: Callable[[int], None] | None = None,
        fallback_output: OutputT | None = None,
    ) -> tuple[OutputT, AgentLoopTrace]:
        """执行「Act(Tool-Calling) -> Verify -> Reflect」循环，直至校验通过或达到最大轮次。"""
        effective_max_iters = max(1, max_iterations)
        usage_limits = UsageLimits(request_limit=max(1, max_requests_per_iteration))

        steps: list[LoopStepRecord] = []
        total_tokens = 0
        total_tool_calls = 0
        message_history: list[ModelMessage] | None = None
        current_prompt = user_prompt
        last_output: OutputT | None = None
        converged = False
        stop_reason = "max_iterations_reached"

        for iteration in range(1, effective_max_iters + 1):
            if budget_checker is not None:
                budget_checker()

            try:
                result = agent.run_sync(
                    current_prompt,
                    deps=deps,
                    message_history=message_history,
                    usage_limits=usage_limits,
                )
            except UsageLimitExceeded as exc:
                if last_output is None and fallback_output is None:
                    raise
                if last_output is None:
                    last_output = fallback_output
                recorded_tools = getattr(deps, "tool_calls_made", None)
                partial_tools = [str(t) for t in recorded_tools] if isinstance(recorded_tools, list) else []
                new_partial_tools = partial_tools[total_tool_calls:] if len(partial_tools) >= total_tool_calls else []
                total_tool_calls += len(new_partial_tools)
                steps.append(
                    LoopStepRecord(
                        iteration=iteration,
                        phase="act",
                        tool_calls=new_partial_tools,
                        tokens_used=0,
                        verifier_passed=False,
                        feedback=str(exc),
                    )
                )
                stop_reason = "request_limit_reached"
                break
            iter_tokens = result.usage.total_tokens
            total_tokens += iter_tokens
            if on_tokens is not None and iter_tokens > 0:
                on_tokens(iter_tokens)

            tool_names = cls._extract_tool_names(result.new_messages())
            total_tool_calls += len(tool_names)
            last_output = result.output
            message_history = result.all_messages()

            if verifier is None:
                steps.append(
                    LoopStepRecord(
                        iteration=iteration,
                        phase="act",
                        tool_calls=tool_names,
                        tokens_used=iter_tokens,
                        verifier_passed=True,
                    )
                )
                converged = True
                stop_reason = "completed"
                break

            passed, feedback = verifier(last_output)
            steps.append(
                LoopStepRecord(
                    iteration=iteration,
                    phase="act_and_verify",
                    tool_calls=tool_names,
                    tokens_used=iter_tokens,
                    verifier_passed=passed,
                    feedback=feedback,
                )
            )
            if passed:
                converged = True
                stop_reason = "verified"
                break

            current_prompt = feedback

        if last_output is None:
            raise RuntimeError(f"AgentLoopRunner '{loop_name}' 未产出有效结果。")

        trace = AgentLoopTrace(
            loop_name=loop_name,
            subject_key=subject_key,
            iterations=len(steps),
            tool_call_count=total_tool_calls,
            total_tokens=total_tokens,
            converged=converged,
            stop_reason=stop_reason,
            steps=steps,
        )
        return last_output, trace
