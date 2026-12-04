# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A minimal harness: one model, three tools, one loop.

The model gets the task and three tools that act in the task container. Each
tool call runs there and its result goes back to the model, until the model
answers without calling a tool. That answer is the final message.
"""

import asyncio
import json
import os
import re
import time

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# Effort ladder for cut-turn recovery (fix I): after a turn ends cut at the
# output limit, the retry steps one rung down so the same prompt + smaller
# reasoning budget can fit inside the cap. "max" is the top rung.
EFFORT_STEPS = ("low", "medium", "high", "max")


def _step_down_effort(effort):
  """Returns one rung below `effort` on EFFORT_STEPS, or "medium" if unknown.

  Used only for the retry after a cut empty turn (fix I). Never raises.
  """
  try:
    i = EFFORT_STEPS.index(effort)
  except ValueError:
    return "medium"
  return EFFORT_STEPS[max(0, i - 1)]


WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}
DRAFT_FRACTION = 0.5  # ask for a first draft once this share of time is used
DRAFT_STEP = 12  # ask for a first draft once this many agent steps pass
# Re-fire the DRAFT check this many steps after the last check while no
# deliverable exists (E2). The first fire is unchanged (DRAFT_STEP or
# DRAFT_FRACTION); re-fires stop permanently once a deliverable is found.
DRAFT_REFIRE_EVERY = 10
# Seconds a streamed turn may go without a token before it is aborted.
FIRST_TOKEN_TIMEOUT = 600
# Seconds create() may wait for response headers before the turn is
# aborted as StalledTurn (R1): the SDK's own 1800 s timeout hid a 63-minute
# hang in batch C because fix C's 600 s guard only wraps stream.__anext__().
CREATE_TIMEOUT_SEC = 300
# Seconds stream.close() may take before it is abandoned (R3).
CLOSE_TIMEOUT_SEC = 30
# DRAFT is a template: {step} is filled in at the append site in solve()
# with the step the check fired on, so the text stays true whenever the
# check fires (step-triggered or time-triggered). It must never again
# claim a time position (the old wording claimed the run was past its
# midpoint at step 12, which was 1.9% of a 6 h budget, and at step 22,
# 8.6%).
DRAFT = {
    "role": "user",
    "content": (
        "Step {step}: no deliverable file exists yet. Stop reading and"
        " write a complete draft of every deliverable now (including"
        " submission.zip), then keep refining it. A draft on disk is worth"
        " far more than a perfect plan with no output."
    ),
}
# Nudge sent when a text-only turn would otherwise end the run with no
# deliverable on disk (E1). It shares the MAX_NUDGES budget with TURN_EMPTY.
NO_DELIVERABLE = {
    "role": "user",
    "content": (
        "No deliverable exists yet; continue with tool calls and write a"
        " complete draft of every deliverable now (including submission.zip),"
        " then keep refining it."
    ),
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK does no retries (max_retries=0, R2); recover() owns the whole
# retry budget, so every failure surfaces there and is logged. Calls stream,
# so bytes arrive continuously and the egress proxy's 30-minute idle limit is
# never hit; a turn with no bytes for FIRST_TOKEN_TIMEOUT seconds is aborted
# and retried, and a create() with no response headers for
# CREATE_TIMEOUT_SEC seconds is aborted the same way (R1). The 1800 s
# timeout is the outer bound.
client = openai.AsyncOpenAI(max_retries=0, timeout=1800)


def _log(event, **fields):
  """Emits one stdout instrumentation line (fix D part 2).

  Channel is stdout only: session.log() goes over the websocket and is lost
  on kill -9, while `docker logs` captures stdout regardless of kill
  signal. Format: UTC ISO stamp, event name, key=value fields. Never log
  payloads (no message content, no tool arguments beyond a length, no model
  output beyond a length) — counts/sizes/timings only.
  """
  stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  print(stamp, event, " ".join(f"{k}={v}" for k, v in fields.items()),
        flush=True)


def _exc_head(exc):
  """First 120 chars of an exception, flattened to one line for logging."""
  return str(exc)[:120].replace("\n", " ").replace("\r", " ")

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. Read the task and the files it points to before you start. Compute with \
code, not by hand. Batch all reading into one bash command per turn: never spend a turn on a single file or a single \
sed range; combine every file, grep, sed range, and conversion you need into one command and read the combined \
output. Work to a time-boxed plan: write a first complete draft of every deliverable (including submission.zip) \
within the first 60 minutes; this is a hard requirement, not a guideline; then refine it; never spend more than ~40% \
of the remaining time only reading. By step 15 you MUST have at least one deliverable file under output/ (even \
a rough draft); a starter scaffold is in work/draft-scaffold/ — fill it in and copy the finished files to output/. \
Before writing submission.zip, cross-check every label and number in the DXF \
plan against design_record.json and the calculation sheets, and fix any mismatch (zone loads, collector forces, wall \
forces) first. Also verify the deliverables against the task template itself: sheet headers exactly as templated, \
W as total dead load (not tributary weight), per-run and per-line forces kept separately and never collapsed to totals, \
and every capacity or zone check with at least a 5% margin; keep installed cost at least 3% below the cap. Write each \
deliverable exactly where and in the format the task asks, then open \
it again to check it. When you are done, reply without calling a tool: a short summary of each deliverable, where it \
is, and the key results."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


async def run_tool(session, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until, step=0):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the wrap-up deadline). Errors are logged rather than
  added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: List of the remaining intervals in `RETRY_WAITS`, consumed
      from the front (a list, not an iterator, so the RECOVER log line can
      report how many waits are left).
    until: Seconds before the time limit at which the wrap-up starts.
    step: Agent step number, for the RECOVER log lines.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    shortened = await shorten(session, messages)
    if not shortened:
      _log("RECOVER_GIVE_UP", step=step, exc_type=type(exc).__name__,
           exc_first120=_exc_head(exc),
           status=status if status is not None else "none",
           wait="none", waits_left=len(waits))
    return shortened
  wait = waits.pop(0) if waits else None
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    _log("RECOVER_GIVE_UP", step=step, exc_type=type(exc).__name__,
         exc_first120=_exc_head(exc),
         status=status if status is not None else "none",
         wait=wait if wait is not None else "none", waits_left=len(waits))
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  _log("RECOVER", step=step, exc_type=type(exc).__name__,
       exc_first120=_exc_head(exc),
       status=status if status is not None else "none",
       wait=wait, waits_left=len(waits))
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


async def has_deliverable(session, marker, step=0):
  """Returns whether the agent has written a real deliverable (fix F).

  Only a real deliverable counts: a file named `submission.zip`, or any
  file inside a directory named `output`, under the task world's
  `/filesystem` and `/app` trees (same roots, `-maxdepth 6`, and start
  marker rule as before). Scratch files do NOT count: analysis scripts,
  extracted text, or any other file the agent writes while working.

  The old rule (any file newer than the marker) was fooled in the Dec 2
  seismic retry: the agent's pdftotext output (work/txt/*.txt, steps 9-10)
  made the check True at step 12, so the DRAFT nudge never fired, the
  E2 re-fire never happened, and FINAL_GATED never fired — fix E was
  neutralized even though the agent never wrote a deliverable. When
  `marker` is None (the touch failed), the same name/path filter applies
  without the `-newer` clause. A failed check reports False so the draft
  prompt still fires.

  Args:
    session: Active `taskbridge.Session` for the task.
    marker: Path of the start-of-run marker file in the container, or None.
    step: Agent step number, for the DELIVERABLE_CHECK log line.

  Returns:
    True when a real deliverable file was found, else False.
  """
  check_started = time.monotonic()
  # One find, two ways to be a deliverable: the zipped submission itself,
  # or a draft file staged under an output/ directory (pre-zip work).
  # The -o group keeps the -newer clause applying to both branches.
  deliverable_filter = "\\( -name submission.zip -o -path '*/output/*' \\)"
  if marker is not None:
    command = (
        "find /filesystem /app -maxdepth 6 -type f -newer "
        f"{marker} {deliverable_filter} 2>/dev/null | head -1"
    )
  else:
    command = (
        "find /filesystem /app -maxdepth 6 -type f "
        f"{deliverable_filter} 2>/dev/null | head -1"
    )
  try:
    result = await session.exec(command)
  except taskbridge.Cancelled:
    raise
  except Exception:  # pylint: disable=broad-exception-caught
    _log("DELIVERABLE_CHECK", step=step, marker_ok=marker is not None,
         found=False, elapsed=round(time.monotonic() - check_started, 1))
    return False
  found = bool((result.get("output") or "").strip())
  _log("DELIVERABLE_CHECK", step=step, marker_ok=marker is not None,
       found=found, elapsed=round(time.monotonic() - check_started, 1))
  return found


class StalledTurn(Exception):
  """A streamed model turn produced no token within FIRST_TOKEN_TIMEOUT."""


class StreamOptionsRejected(Exception):
  """The endpoint rejected stream_options; retry the turn without it."""


def _step_line(step, wall, started, usage):
  """Formats one step-timing log line for the agent log.

  Args:
    step: The agent step number (one loop iteration each).
    wall: Wall-clock start time of the step (seconds since the epoch).
    started: Monotonic start time of the step.
    usage: The step's model-turn token usage, or None when unreported.

  Returns:
    A one-line summary: step number, start time, duration, tokens.
  """
  took = time.monotonic() - started
  stamp = time.strftime("%H:%M:%S", time.localtime(wall))
  tokens = (
      f"{usage.prompt_tokens} in / {usage.completion_tokens} out tokens"
      if usage is not None
      else "usage not reported"
  )
  return f"step {step}: started {stamp}, took {took:.1f} s, {tokens}"


# Forced tool_choice after an empty turn (fix H). Probe-verified 3 Dec 2026
# against DeepSeek-V4.1-Flash via Hcnsec (streaming): the dict form is
# accepted (HTTP 200, bash tool call emitted); the string "required" HANGS
# (no response headers in 120 s, twice) and must never be used here.
FORCE_TOOL_CHOICE = {"type": "function", "function": {"name": "bash"}}


# DSML-formatted tool calls (fix J). The model sometimes emits a tool call
# as plain text instead of a native tool call — notably in wrap-up, where
# tool_choice is "none" and no native call can arrive. Observed form
# (kit check v10 smoke run, step 3):
#   <|DSML| tool_calls|> <|DSML| invoke name="bash">
#   <|DSML| parameter name="command" string="true">...command...</|DSML|
#   parameter> </|DSML| invoke> </|DSML| tool_calls|>
# Only the three tools the model knows can be invoked, and only with
# their required parameters present; anything else is skipped, never
# executed blind. A parameter value is the raw text between its tags
# (newlines included), never JSON.
_DSML_TOOLS_OPEN = "<|DSML| tool_calls|>"
_DSML_TOOLS_CLOSE = "</|DSML| tool_calls|>"
_DSML_INVOKE_RE = re.compile(
    r'<\|DSML\| invoke name="([^"]+)"[^>]*>(.*?)</\|DSML\| invoke>', re.S)
_DSML_PARAM_RE = re.compile(
    r'<\|DSML\| parameter name="([^"]+)"[^>]*>(.*?)</\|DSML\| parameter>',
    re.S)
_DSML_TOOLS = {"bash": ("command",), "read_file": ("path",),
               "write_file": ("path", "content")}


def _parse_dsml_calls(text):
  """Parses DSML-formatted tool calls out of a text-only turn (fix J).

  Returns a list of (tool name, arguments dict) pairs in the order they
  appear, or [] when the text holds no complete, well-formed DSML call.
  Only the first <|DSML| tool_calls|> block is read; an unclosed block, an
  invoke without a known tool name, or an invoke missing a required
  parameter is skipped. Never raises: malformed DSML falls back to
  ordinary text handling, so a parse failure can never kill the run.

  Args:
    text: The turn's text (head + content, so a call cut across two
      turns still parses once complete).

  Returns:
    The parsed (name, args) pairs, possibly empty.
  """
  try:
    start = text.find(_DSML_TOOLS_OPEN)
    if start < 0:
      return []
    end = text.find(_DSML_TOOLS_CLOSE,
                    start + len(_DSML_TOOLS_OPEN))
    if end < 0:
      return []  # unclosed block: a cut turn, not a call
    block = text[start + len(_DSML_TOOLS_OPEN):end]
    calls = []
    for invoke in _DSML_INVOKE_RE.finditer(block):
      required = _DSML_TOOLS.get(invoke.group(1))
      if required is None:
        continue  # unknown tool: skip, never execute blind
      args = {}
      for param in _DSML_PARAM_RE.finditer(invoke.group(2)):
        args[param.group(1)] = param.group(2)
      if any(p not in args for p in required):
        continue  # missing a required argument: skip
      calls.append((invoke.group(1), args))
    return calls
  except Exception:  # pylint: disable=broad-exception-caught
    return []  # never let a parse failure kill the run


async def call_model(session, messages, wrap_up, use_usage, step=0,
                     force_tool=False, effort=None):
  """Streams one model turn and returns (turn, cut, usage).

  `turn` is the assistant message as a dict in the shape the non-streaming
  call returned (role, content, reasoning_content when present, tool_calls),
  so the caller appends it to the conversation unchanged. `cut` is True when
  the reply stopped at the output limit. `usage` is the final chunk's token
  usage when the endpoint reports it, else None.

  Chunks keep the egress connection alive: a turn with no chunk for
  FIRST_TOKEN_TIMEOUT seconds is aborted as StalledTurn so the caller retries
  it through recover(). Reasoning deltas are accumulated separately; they are
  not output text.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation to send, already cache-marked.
    wrap_up: Whether the wrap-up deadline applies (forces tool_choice none).
    force_tool: Whether the previous turn was empty (fix H): force a tool
      call on this turn instead of "auto".
    effort: Reasoning effort for this call (fix I): the stepped-down rung
      after a cut empty turn, or None for the configured EFFORT.
    use_usage: Whether to ask for usage in the final chunk.
    step: Agent step number, for the CALL_* log lines.

  Returns:
    (turn, cut, usage, finish_reason, chunks): the turn, cut flag and usage
    as described above, plus the raw finish_reason (or None) and the chunk
    count, for the TURN_EMPTY log line in solve().

  Raises:
    StalledTurn: No chunk arrived within FIRST_TOKEN_TIMEOUT, or no
      response headers arrived within CREATE_TIMEOUT_SEC.
    StreamOptionsRejected: The endpoint rejected stream_options.
    openai.APIError: Any other endpoint error, for the caller to recover().
  """
  started = time.monotonic()
  wall_start = time.time()
  kwargs = {
      "model": MODEL,
      "messages": messages,
      "tools": TOOLS,
      "tool_choice": "none" if wrap_up else (
          FORCE_TOOL_CHOICE if force_tool else "auto"),
      "reasoning_effort": effort if effort is not None else EFFORT,
      "max_completion_tokens": MAX_OUTPUT_TOKENS,
      "stream": True,
  }
  if use_usage:
    kwargs["stream_options"] = {"include_usage": True}
  prompt_chars = 0
  for m in messages:
    content_m = m.get("content")
    if isinstance(content_m, str):
      prompt_chars += len(content_m)
    elif isinstance(content_m, list):
      for block in content_m:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
          prompt_chars += len(block["text"])
  _log("CALL_START", step=step, wrap_up=wrap_up, use_usage=use_usage,
       force_tool=force_tool, effort=effort if effort is not None else EFFORT,
       prompt_chars=prompt_chars, prompt_msgs=len(messages))
  try:
    stream = await asyncio.wait_for(
        client.chat.completions.create(**kwargs), CREATE_TIMEOUT_SEC
    )
  except asyncio.TimeoutError:
    raise StalledTurn(
        f"no response headers for {CREATE_TIMEOUT_SEC} s"
    )
  except openai.APIError as exc:
    if (
        use_usage
        and getattr(exc, "status_code", None) == 400
        and "stream_options" in str(exc).lower()
    ):
      raise StreamOptionsRejected(str(exc))
    raise
  _log("CALL_HEADERS", step=step,
       elapsed=round(time.monotonic() - started, 1))
  content, reasoning = "", ""
  tool_calls = {}
  finish_reason = None
  usage = None
  first_token = None
  chunks = 0
  last_chunk_log = None  # monotonic time of the last CALL_CHUNK line
  try:
    while True:
      try:
        chunk = await asyncio.wait_for(
            stream.__anext__(), FIRST_TOKEN_TIMEOUT
        )
      except StopAsyncIteration:
        break
      except asyncio.TimeoutError:
        _log("CALL_STALL", step=step, no_chunk_for=FIRST_TOKEN_TIMEOUT,
             chunks=chunks, content_chars=len(content))
        raise StalledTurn(
            f"no model tokens for {FIRST_TOKEN_TIMEOUT} s; aborting the turn"
        )
      chunks += 1
      if first_token is None:
        first_token = time.monotonic() - started
      if chunk.usage is not None:
        usage = chunk.usage
      if not chunk.choices:
        continue
      if chunk.choices[0].finish_reason is not None:
        finish_reason = chunk.choices[0].finish_reason
      delta = chunk.choices[0].delta
      if delta is None:
        continue
      if delta.content:
        content += delta.content
      reasoning_delta = getattr(delta, "reasoning_content", None)
      if reasoning_delta:
        reasoning += reasoning_delta
      for call in delta.tool_calls or []:
        part = tool_calls.setdefault(
            call.index,
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if call.id:
          part["id"] = call.id
        if call.function:
          if call.function.name:
            part["function"]["name"] = call.function.name
          if call.function.arguments:
            part["function"]["arguments"] += call.function.arguments
      now = time.monotonic()
      if chunks % 50 == 0 and (
          last_chunk_log is None or now - last_chunk_log >= 60
      ):
        last_chunk_log = now
        _log("CALL_CHUNK", step=step, chunks=chunks,
             content_chars=len(content), tool_calls=len(tool_calls),
             elapsed=round(now - started, 1))
  finally:
    _log("CALL_CLOSE_START", step=step)
    close_started = time.monotonic()
    try:
      await asyncio.wait_for(stream.close(), CLOSE_TIMEOUT_SEC)
    except asyncio.TimeoutError:
      _log("CALL_CLOSE_TIMEOUT", step=step,
           elapsed=round(time.monotonic() - close_started, 1))
    else:
      _log("CALL_CLOSE_END", step=step,
           elapsed=round(time.monotonic() - close_started, 1))
  total = time.monotonic() - started
  _log("CALL_END", step=step, chunks=chunks, content_chars=len(content),
       finish_reason=finish_reason, tool_calls=len(tool_calls),
       usage=(f"{usage.prompt_tokens}/{usage.completion_tokens}"
              if usage is not None else "none"),
       elapsed=round(total, 1))
  await session.log(
      "model turn: started "
      + time.strftime("%H:%M:%S", time.localtime(wall_start))
      + (
          f", first token {first_token:.1f} s"
          if first_token is not None
          else ", no tokens"
      )
      + f", total {total:.1f} s, {chunks} chunks, {len(content)} chars"
      + (
          f", {usage.prompt_tokens} in / {usage.completion_tokens} out tokens"
          if usage is not None
          else ", usage not reported"
      )
  )
  turn = {"role": "assistant"}
  if content:
    turn["content"] = content
  if reasoning:
    turn["reasoning_content"] = reasoning
  if tool_calls:
    turn["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
  return turn, finish_reason == "length", usage, finish_reason, chunks


async def solve(session):
  """Runs the minimal tool-calling loop on `session` until completion.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the model.
  """
  _log("START", model=MODEL, effort=EFFORT, max_retries=0, timeout=1800,
       max_output_tokens=MAX_OUTPUT_TOKENS, wrap_up_sec=WRAP_UP_SEC,
       draft_step=DRAFT_STEP, first_token_timeout=FIRST_TOKEN_TIMEOUT,
       create_timeout=CREATE_TIMEOUT_SEC)
  messages = [
      {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
      {"role": "user", "content": session.instruction},
  ]
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", list(RETRY_WAITS)
  force_tool = False  # fix H: force a tool call on the next call after an empty turn
  retry_effort = None  # fix I: stepped-down effort for the retry after a cut empty turn; None = configured EFFORT
  use_usage = True  # ask for usage in the final stream chunk; cleared if rejected
  step = 0  # agent steps so far (one loop iteration each)
  step_started = step_wall = step_usage = None
  total = session.time_left()  # the full budget; None when there is no limit
  marker = "/tmp/.plebench-start-marker"
  try:
    await session.exec(f"touch {marker}")
  except taskbridge.Cancelled:
    raise
  except Exception:  # pylint: disable=broad-exception-caught
    marker = None
  # Fix I (complement): a starter scaffold lowers the activation energy of
  # the first write. It lives under work/draft-scaffold/ so has_deliverable()
  # stays honest — only files under output/ (or submission.zip) count.
  try:
    await session.write_file(
        "work/draft-scaffold/README.md",
        "Draft scaffold: create your deliverable files under output/ now —"
        " a rough draft on disk beats a perfect plan with no output. Take"
        " the deliverables list from the task instruction.")
  except Exception:  # pylint: disable=broad-exception-caught
    pass  # scaffold is best-effort; a failure here must never kill the run
  draft_sent = False  # the DRAFT check has fired at least once
  draft_last_step = 0  # step of the last DRAFT check; 0 = never fired (E2)
  draft_done = False  # True once a deliverable exists: stop checking (E2)
  while True:
    if step_started is not None:  # log the step that just finished
      await session.log(
          _step_line(step, step_wall, step_started, step_usage)
      )
    step += 1
    step_started = time.monotonic()
    step_wall = time.time()
    step_usage = None
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < WRAP_UP_SEC
    _log("STEP_START", step=step, time_left=left, wrap_up=wrap_up,
         draft_sent=draft_sent, msgs=len(messages))
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    # DRAFT check (E2): first fire as in v4 (step >= DRAFT_STEP or half the
    # time used), then re-fire every DRAFT_REFIRE_EVERY steps while no
    # deliverable exists. Stops permanently once a deliverable is found.
    if not draft_done and (
        (draft_last_step == 0 and (
            (
                total is not None
                and left is not None
                and left < total * (1 - DRAFT_FRACTION)
            )
            or step >= DRAFT_STEP
        ))
        or (draft_last_step > 0
            and step - draft_last_step >= DRAFT_REFIRE_EVERY)
    ):
      draft_sent = True
      draft_last_step = step
      deliverable = await has_deliverable(session, marker, step=step)
      _log("DRAFT_CHECK", step=step, time_left=left,
           has_deliverable=deliverable, fired=not deliverable)
      if deliverable:
        draft_done = True
      else:
        draft_msg = dict(DRAFT)
        draft_msg["content"] = draft_msg["content"].format(step=step)
        messages.append(draft_msg)
    try:  # a call still running when the wrap-up starts is stopped
      turn, cut, usage, finish_reason, chunks = await asyncio.wait_for(
          call_model(session, marked(messages), wrap_up, use_usage, step=step,
                     force_tool=force_tool, effort=retry_effort),
          None if left is None or wrap_up else left - WRAP_UP_SEC,
      )
    except StalledTurn as exc:
      if await recover(session, messages, exc, waits, WRAP_UP_SEC, step=step):
        continue
      raise
    except StreamOptionsRejected as exc:
      await session.log(
          f"stream_options rejected ({str(exc)[:200]}); retrying without usage"
      )
      _log("CALL_NO_USAGE", step=step)
      use_usage = False
      continue
    except asyncio.TimeoutError:
      _log("SOLVE_TIMEOUT", step=step, left=left)
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, WRAP_UP_SEC, step=step):
        continue
      raise
    waits = list(RETRY_WAITS)
    step_usage = usage
    if usage is not None:
      details = getattr(usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          usage.prompt_tokens,
          usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    text = head + (turn.get("content") or "")
    if text:
      # what taskbridge sends if the time runs out first
      session.final_message = text
    # Send the message back as the endpoint returned it: Gemini refuses a tool
    # call that comes back without its thought signature, which is one of the
    # endpoint's own fields.
    if wrap_up or not turn.get("tool_calls"):
      # Fix J (J1): the model sometimes emits its tool call as
      # DSML-formatted plain text instead of a native tool call — notably
      # in wrap-up, where tool_choice is "none" and no native call can
      # arrive (the v10 smoke run died exactly this way: a DSML printf
      # that would have written /app/hello.txt was accepted as the final
      # message). Parse it and run it as a tool turn; never return it as
      # the final message. Checked before any return below.
      dsml_calls = [
          {
              "id": "dsml-%d-%d" % (step, i),
              "type": "function",
              "function": {
                  "name": name,
                  "arguments": json.dumps(args, allow_nan=False),
              },
          }
          for i, (name, args) in enumerate(_parse_dsml_calls(text))
      ]
      if dsml_calls:
        _log("DSML_CALLS", step=step, calls=len(dsml_calls),
             tools=",".join(c["function"]["name"] for c in dsml_calls),
             content_chars=len(text))
        nudges, head = 0, ""
        force_tool = False  # a tool turn succeeded, back to "auto"
        retry_effort = None  # back to the configured effort
        synth = {"role": "assistant", "tool_calls": dsml_calls}
        if turn.get("content"):
          synth["content"] = turn["content"]
        if turn.get("reasoning_content"):
          synth["reasoning_content"] = turn["reasoning_content"]
        messages.append(synth)
        for call in dsml_calls:
          await session.log(
              f"{call['function']['name']} "
              f"{call['function']['arguments'][:200]}"
          )
          _log("TOOL_REQ", step=step, tool=call["function"]["name"],
               args_len=len(call["function"]["arguments"]))
          tool_started = time.monotonic()
          content = await run_tool(session, call["function"])
          _log("TOOL_RES", step=step, tool=call["function"]["name"],
               out_chars=len(content),
               elapsed=round(time.monotonic() - tool_started, 1))
          messages.append(
              {"role": "tool", "tool_call_id": call["id"],
               "content": content}
          )
        if left is not None:
          messages[-1][
              "content"
          ] += f"\n[{int(session.time_left() // 60)} minutes left]"
        continue
      if "<|DSML|" in text:
        # DSML-shaped text that did not parse into a call (unclosed
        # block, unknown tool, missing argument): fall back to ordinary
        # text handling, but leave a trace for diagnosis.
        _log("DSML_IGNORED", step=step, content_chars=len(text))
      if turn.get("content") and not cut:
        # A text-only turn that looks like a final answer (E1 + J2):
        # accept it only when a deliverable exists on disk, or when the
        # shared nudge budget is spent. Without either, log the gate and
        # nudge the model back to tool calls — in wrap-up too (J2): the
        # old wrap-up bypass ended runs with no deliverable, which is
        # exactly what the v10 smoke run did. The budget still bounds
        # the nudges, so the run cannot loop here forever.
        if nudges >= MAX_NUDGES:
          await session.log(
              _step_line(step, step_wall, step_started, step_usage)
          )
          return session.final_message
        deliverable = await has_deliverable(session, marker, step=step)
        if deliverable:
          await session.log(
              _step_line(step, step_wall, step_started, step_usage)
          )
          return session.final_message
        _log("FINAL_GATED", step=step, nudges=nudges,
             content_chars=len(turn.get("content") or ""))
        nudges += 1
        messages.append(turn)
        messages.append(dict(NO_DELIVERABLE))
        continue
      # Empty or cut turn: wrap-up, or the shared nudge budget spent,
      # returns whatever the model just said (documented fallback). A cut
      # empty turn in wrap-up returns at once with no step-down (fix I
      # i5) — the E1 gate above never runs for it.
      if wrap_up or nudges == MAX_NUDGES:
        await session.log(
            _step_line(step, step_wall, step_started, step_usage)
        )
        return session.final_message
      _log("TURN_EMPTY", step=step, finish_reason=finish_reason,
           chunks=chunks, content_chars=len(turn.get("content") or ""),
           tool_calls=len(turn.get("tool_calls") or []), nudges=nudges)
      if cut:
        # Fix I: the identical retry would die identically — shrink the
        # prompt and step the reasoning effort down so the forced tool call
        # has budget left to be emitted.
        msgs_before = len(messages)
        await shorten(session, messages)
        retry_effort = _step_down_effort(retry_effort or EFFORT)
        _log("CUT_RECOVER", step=step, msgs_before=msgs_before,
             msgs_after=len(messages), effort=retry_effort)
      nudges, head = nudges + 1, text
      force_tool = True  # fix H: the next call must force a tool call
      if turn.get("content"):  # cut off at the output limit
        messages.append(turn)
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue the task, and finish with your summary."
          ),
      })
      continue
    nudges, head = 0, ""
    force_tool = False  # fix H: a tool turn succeeded, back to "auto"
    retry_effort = None  # fix I: back to the configured effort
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      _log("TOOL_REQ", step=step, tool=call["function"]["name"],
           args_len=len(call["function"]["arguments"]))
      tool_started = time.monotonic()
      content = await run_tool(session, call["function"])
      _log("TOOL_RES", step=step, tool=call["function"]["name"],
           out_chars=len(content),
           elapsed=round(time.monotonic() - tool_started, 1))
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"


if __name__ == "__main__":
  taskbridge.run(solve)
