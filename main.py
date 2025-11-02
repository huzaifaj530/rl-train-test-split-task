import asyncio
import json
from collections.abc import Callable
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, TypedDict

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

MAX_TOKENS = 4000  # Increased for code generation


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        namespace = {}
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-sonnet-4-20250514", # different models provided different results but i chose sonnet in the end
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 20)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
        )

        assert response.stop_reason in ["max_tokens", "tool_use", "end_turn"], (
            f"unsupported stop_reason {response.stop_reason}"
        )
        if response.stop_reason == "max_tokens":
            print(
                f"Model reached max_tokens limit {MAX_TOKENS}. Increase "
                "MAX_TOKENS, simplify your task, or update the code to provide "
                "a message back to the model when it exceeds MAX_TOKENS."
            )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        assert (
                            isinstance(tool_input, dict) and "expression" in tool_input
                        )
                        if verbose:
                            print("\nInput:")
                            print("```")
                            for line in tool_input["expression"].split("\n"):
                                print(f"{line}")
                            print("```")
                        result = handler(tool_input["expression"])
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == "submit_answer":
                        assert isinstance(tool_input, dict) and "answer" in tool_input
                        result = handler(tool_input["answer"])
                        submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    grader_func: Callable[[str], float],
    verbose: bool = False,
) -> tuple[int, float, Any]:
    """
    Run a single test iteration for the ML task.
    
    Args:
        run_id: Current run number
        num_runs: Total number of runs
        prompt: Task prompt
        tools: Available tools
        tool_handlers: Tool handler functions
        grader_func: Function that grades the solution and returns score 0.0-1.0
        verbose: Whether to print detailed output
        
    Returns:
        Tuple of (run_id, score, result)
    """
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=10,
        verbose=verbose,
    )

    # Grade the solution
    if result is None:
        score = 0.0
        print(f"✗ Run {run_id}: NO ANSWER SUBMITTED - Score: 0.0")
    else:
        score = grader_func(result)
        if score >= 0.75:
            print(f"✓ Run {run_id}: PASS - Score: {score:.2f}")
        elif score >= 0.5:
            print(f"⚠ Run {run_id}: PARTIAL - Score: {score:.2f}")
        else:
            print(f"✗ Run {run_id}: FAIL - Score: {score:.2f}")

    return run_id, score, result


# =============================================================================
# TASK DEFINITION: Train-Test Split for Imbalanced Data
# =============================================================================

BUGGY_CODE = '''import random
from typing import List, Dict, Any, Tuple

def train_test_split(data: List[Dict[str, Any]], 
                     test_size: float = 0.2,
                     random_state: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split data into train and test sets.
    
    Args:
        data: List of samples, each with a 'label' field
        test_size: Fraction for test set
        random_state: Random seed
    
    Returns:
        (train_data, test_data)
    """
    random.seed(random_state)
    shuffled = data.copy()
    random.shuffle(shuffled)
    split_idx = int(len(data) * (1 - test_size))
    return shuffled[:split_idx], shuffled[split_idx:]'''


TASK_PROMPT = f"""You are an ML engineer. Fix this train-test split bug.

BUGGY CODE:
```python
{BUGGY_CODE}
```

PROBLEM:
Random splitting doesn't preserve class distribution for imbalanced data.

Example with 95% class 0, 5% class 1:
- Training: 96% class 0, 4% class 1
- Testing: 90% class 0, 10% class 1
→ Misleading evaluation metrics

YOUR TASK:
Rewrite the function to use stratified splitting (preserve class proportions in both sets).

REQUIREMENTS:
1. Same function signature
2. Each sample has a 'label' field - preserve the distribution of labels
3. Use random_state for reproducibility  
4. Handle edge cases: minority classes with few samples should have ≥1 in test set

Use python_expression to test your solution, then submit_answer with ONLY the function code."""


def grade_train_test_split(solution_code: str) -> float:
    """
    Grade the train-test split solution.
    
    Args:
        solution_code: The Python code submitted by the agent
        
    Returns:
        float: Score from 0.0 to 1.0
    """
    import random
    from collections import Counter
    
    try:
        # Execute the solution
        namespace = {}
        exec(solution_code, namespace)
        train_test_split = namespace.get('train_test_split')
        
        if not train_test_split:
            return 0.0
        
        passed = 0
        total = 6 
        
        # Test 1: Binary imbalanced (95%/5%) with multiple seeds - STRICT
        data1 = [{"id": i, "label": 0} for i in range(95)]
        data1.extend([{"id": i+95, "label": 1} for i in range(5)])
        
        all_seeds_ok = True
        for seed in [42, 123, 456, 789, 999]:  # More seeds
            train, test = train_test_split(data1, test_size=0.2, random_state=seed)
            if not train or not test:
                all_seeds_ok = False
                break
            train_pct = sum(1 for x in train if x['label'] == 1) / len(train)
            test_pct = sum(1 for x in test if x['label'] == 1) / len(test)
            # Stricter tolerance: 1.5% instead of 2%
            if abs(train_pct - 0.05) > 0.015 or abs(test_pct - 0.05) > 0.015:
                all_seeds_ok = False
                break
        if all_seeds_ok:
            passed += 1
        
        # Test 2: No data leakage
        train, test = train_test_split(data1, test_size=0.2, random_state=42)
        train_ids = {x['id'] for x in train}
        test_ids = {x['id'] for x in test}
        if len(train_ids & test_ids) == 0:
            passed += 1
        
        # Test 3: All data used
        if len(train) + len(test) == len(data1):
            passed += 1
        
        # Test 4: Reproducibility
        train_a, test_a = train_test_split(data1, test_size=0.2, random_state=999)
        train_b, test_b = train_test_split(data1, test_size=0.2, random_state=999)
        if train_a == train_b and test_a == test_b:
            passed += 1
        
        # Test 5: Multi-class (70%/20%/10%)
        data2 = [{"id": i, "label": 0} for i in range(70)]
        data2.extend([{"id": i+70, "label": 1} for i in range(20)])
        data2.extend([{"id": i+90, "label": 2} for i in range(10)])
        
        train2, test2 = train_test_split(data2, test_size=0.3, random_state=111)
        train_dist = Counter(x['label'] for x in train2)
        test_dist = Counter(x['label'] for x in test2)
        
        multi_ok = True
        for label, expected in [(0, 0.7), (1, 0.2), (2, 0.1)]:
            train_pct = train_dist[label] / len(train2) if len(train2) > 0 else 0
            test_pct = test_dist[label] / len(test2) if len(test2) > 0 else 0
            if abs(train_pct - expected) > 0.04 or abs(test_pct - expected) > 0.04:
                multi_ok = False
                break
        if multi_ok:
            passed += 1
        
        # Test 6: Very imbalanced (98%/2%) - harder edge case
        data3 = [{"id": i, "label": 0} for i in range(98)]
        data3.extend([{"id": i+98, "label": 1} for i in range(2)])
        
        edge_ok = True
        for seed in [42, 100]:
            train3, test3 = train_test_split(data3, test_size=0.2, random_state=seed)
            # Must have at least 1 minority in test
            test_has_minority = sum(1 for x in test3 if x['label'] == 1) >= 1
            if not test_has_minority:
                edge_ok = False
                break
            # Check distribution is close to 2%
            train_pct = sum(1 for x in train3 if x['label'] == 1) / len(train3)
            test_pct = sum(1 for x in test3 if x['label'] == 1) / len(test3)
            if abs(train_pct - 0.02) > 0.015 or abs(test_pct - 0.02) > 0.03:
                edge_ok = False
                break
        if edge_ok:
            passed += 1
        
        return passed / total
        
    except Exception as e:
        return 0.0


async def main(concurrent: bool = True):
    """Main function to run the ML engineering task."""
    
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression. Use print() to output results.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python code to execute. Use print() to see output.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final corrected function code (just the function, no test code)",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The corrected train_test_split function code"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Run the test multiple times
    num_runs = 10
    
    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running Train-Test Split Task - {num_runs} iterations {execution_mode}")
    print("=" * 60)
    print("Task: Fix train_test_split to use stratified sampling")
    print("Target: 10-40% pass rate (score >= 0.75)")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=TASK_PROMPT,
            tools=tools,
            tool_handlers=tool_handlers,
            grader_func=grade_train_test_split,
            verbose=False,  # Set to True to see detailed output
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially
    if concurrent:
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Calculate statistics
    scores = [score for _, score, _ in results]
    passes = sum(1 for score in scores if score >= 0.75)
    avg_score = sum(scores) / len(scores)
    pass_rate = (passes / num_runs) * 100

    # Display results
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed (≥75%): {passes}/{num_runs}")
    print(f"  Failed (<75%): {num_runs - passes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Average Score: {avg_score:.2f}")
    print(f"\n  Score Distribution:")
    for i, score in enumerate(sorted(scores, reverse=True), 1):
        bar = "*" * int(score * 20)
        print(f"    Run: {bar} {score:.2f}")
    print(f"{'=' * 60}")
    
    # Check if pass rate is in target range
    if 10 <= pass_rate <= 40:
        print("Pass rate is in target range (10-40%)")
    else:
        print(f"Pass rate {pass_rate:.1f}%")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential
    asyncio.run(main(concurrent=False))