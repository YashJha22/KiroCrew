"""``POST /v1/responses``: a turn's tool calls and approvals in its output, as JSON and
as a stream, read back, and in its conversation's items.

The turn is a stand-in for ``_run_chat`` that feeds the turn's live record
(``crew_api_chat_stream``) at the seams the real turn feeds it, and writes the same
reply text as ``chunk`` rows, as the real turn does. The route harness is
``test_crew_api_grant_turn``'s, so the owner and an app credential both run turns.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest
from test_crew_api_grant_turn import (  # noqa: F401 -- the autouse fixture registers by import
    AS_OWNER,
    ASK,
    CHAT,
    _as_grant,
    _hermetic_home,
)
from test_crew_api_grant_turn import client as _grant_turn_client
from test_crew_api_grant_turn import grants as _grants_fixture
from test_crew_api_responses import _valid

from kiro_crew.atomic_write import rename_with_retry
from kiro_crew.dashboard import crew_api_chat_stream as live
from kiro_crew.dashboard.crew_api_response_records import STORE_KEY

client = _grant_turn_client
grants = _grants_fixture

PATH = "/v1/responses"
#: What an app is given as the name of a tool the engine did not name.
INTERNAL_TOOL = "internal tool"
APPROVAL = "apr_" + "a" * 32
APP = _as_grant(scopes=f"{CHAT} conversations:read")
CALL = {
    "tool_call_id": "call-1",
    "mcp_server": "",
    "tool_name": "fs_read",
    "tool": "Reading notes.md",
    "input_preview": '{"path": "notes.md"}',
}


#: The permission row's meta an approval card drew, unless a test gives its own.
_CARD = {"tool_title": "Write notes.md", "tool_input": '{"path": "notes.md"}'}
_REAL_META = live._permission_meta


class _ToolTurn:
    """Stands in for ``_run_chat``: one reply around one tool call, then an approval."""

    def __init__(self, *, approval: bool = False, result: bool = True) -> None:
        self.approval = approval
        self.result = result

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        if live._permission_meta is _REAL_META:
            # No card row in a stub turn: the meta a card would have drawn.
            live._permission_meta = lambda _slot, _request: dict(_CARD)
            try:
                return await self._run(state, slot)
            finally:
                live._permission_meta = _REAL_META
        return await self._run(state, slot)

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "Let me look. ")
        live.note_tool_call(state, slot.key, {**CALL, "slot": slot.key})
        if self.result:
            live.note_tool_result(
                state, slot.key, {"tool_call_id": "call-1", "final": True, "output": "the notes"}
            )
        if self.approval:
            record = live.running(state, slot.key)

            async def _lookup() -> list[tuple[dict[str, Any], Any]]:
                return [({"request_id": "req-1", "id": APPROVAL}, None)]

            live.note_approval(state, slot, "req-1", _lookup, now=True)
            ask = next(payload for kind, payload in record.parts if kind == live._ASK)
            # The turn waits on the owner's answer: the reader reads the id meanwhile.
            await ask.task
        self._say(state, slot, "Found it.")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")

    @staticmethod
    def _say(state: Any, slot: Any, text: str) -> None:
        live.note_text(state, slot.key, text)
        slot.append("chunk", text, "chunk")


def _events(raw: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data: ") :]) for line in raw.splitlines() if line.startswith("data: ")
    ]


async def _turn(client, monkeypatch, headers: dict[str, str], body: dict[str, Any], **kw: Any):
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _ToolTurn(**kw))
    return await client.post(PATH, json=body, headers=headers)


@pytest.mark.asyncio
async def test_the_owner_gets_the_reply_split_around_the_tool_call(client, monkeypatch) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, ASK)
    body = await response.json()
    assert response.status == 200, body
    _valid("Response", body)
    first, call, last = body["output"]
    assert (first["type"], first["content"][0]["text"]) == ("message", "Let me look. ")
    assert call == {
        "type": "mcp_call",
        "id": call["id"],
        "status": "completed",
        "server_label": "builtin",
        "name": "fs_read",
        "arguments": '{"path": "notes.md"}',
        "output": "the notes",
        "error": None,
    }
    assert (last["type"], last["content"][0]["text"]) == ("message", "Found it.")
    assert len({first["id"], call["id"], last["id"]}) == 3


@pytest.mark.asyncio
async def test_an_app_gets_the_engines_tool_name_and_no_arguments_or_output(
    client, monkeypatch
) -> None:
    response = await _turn(client, monkeypatch, APP, ASK)
    body = await response.json()
    assert response.status == 200, body
    call = body["output"][1]
    assert (call["name"], call["arguments"], call["output"]) == ("fs_read", "", None)
    assert "Reading notes.md" not in json.dumps(body)
    assert "the notes" not in json.dumps(body)


@pytest.mark.asyncio
async def test_an_app_gets_internal_tool_for_a_call_the_engine_did_not_name(
    client, monkeypatch
) -> None:
    monkeypatch.setitem(CALL, "tool_name", "")
    response = await _turn(client, monkeypatch, APP, ASK)
    body = await response.json()
    assert body["output"][1]["name"] == INTERNAL_TOOL
    assert "Reading notes.md" not in json.dumps(body)


@pytest.mark.asyncio
async def test_the_stream_sends_the_call_between_two_message_items(client, monkeypatch) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, {**ASK, "stream": True})
    assert response.status == 200
    events = _events(await response.text())
    for event in events:
        _valid("ResponseStreamEvent", event)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    shape = [
        (e["type"], e.get("output_index"))
        for e in events
        if e["type"] not in ("response.output_text.delta",)
    ]
    assert shape == [
        ("response.created", None),
        ("response.in_progress", None),
        ("response.output_item.added", 0),
        ("response.content_part.added", 0),
        ("response.output_text.done", 0),
        ("response.content_part.done", 0),
        ("response.output_item.done", 0),
        ("response.output_item.added", 1),
        ("response.mcp_call.in_progress", 1),
        ("response.mcp_call.completed", 1),
        ("response.output_item.done", 1),
        ("response.output_item.added", 2),
        ("response.content_part.added", 2),
        ("response.output_text.done", 2),
        ("response.content_part.done", 2),
        ("response.output_item.done", 2),
        ("response.completed", None),
    ]
    added = next(
        e["item"]
        for e in events
        if e["type"] == "response.output_item.added" and e["output_index"] == 1
    )
    assert (added["type"], added["status"], added["output"]) == ("mcp_call", "in_progress", None)
    final = events[-1]["response"]
    assert [item["type"] for item in final["output"]] == ["message", "mcp_call", "message"]


@pytest.mark.asyncio
async def test_a_call_with_no_result_ends_incomplete_with_the_turn(client, monkeypatch) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, {**ASK, "stream": True}, result=False)
    events = _events(await response.text())
    types = [e["type"] for e in events]
    assert "response.mcp_call.completed" not in types
    done = [e for e in events if e["type"] == "response.output_item.done"]
    assert [d["item"]["status"] for d in done if d["item"]["type"] == "mcp_call"] == ["incomplete"]
    assert events[-1]["response"]["output"][1]["status"] == "incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AS_OWNER, APP], ids=["owner", "app"])
async def test_an_approval_is_its_own_item_with_its_id(client, monkeypatch, headers) -> None:
    response = await _turn(client, monkeypatch, headers, ASK, approval=True)
    body = await response.json()
    kinds = [item["type"] for item in body["output"]]
    assert kinds == ["message", "mcp_call", "mcp_approval_request", "message"]
    ask = body["output"][2]
    if headers is AS_OWNER:
        assert ask == {
            "type": "mcp_approval_request",
            "id": APPROVAL,
            "server_label": "builtin",
            "name": "Write notes.md",
            "arguments": '{"path": "notes.md"}',
        }
    else:
        assert (ask["id"], ask["name"], ask["arguments"]) == (APPROVAL, INTERNAL_TOOL, "")


@pytest.mark.asyncio
async def test_an_app_gets_the_engines_name_of_the_tool_an_approval_asks_for(
    client, monkeypatch
) -> None:
    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: {"tool_name": "fs_write"})
    response = await _turn(client, monkeypatch, APP, ASK, approval=True)
    body = await response.json()
    assert body["output"][2]["name"] == "fs_write"


@pytest.mark.asyncio
async def test_an_app_keeps_the_tool_name_after_the_approvals_row_is_gone(
    client, monkeypatch
) -> None:
    # The card's row is read once, at registration; it can be gone by the time the
    # answer is built (the owner answered the approval first).
    rows = iter([{"tool_name": "fs_write"}])
    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: next(rows, None))
    response = await _turn(client, monkeypatch, APP, ASK, approval=True)
    body = await response.json()
    assert body["output"][2]["name"] == "fs_write"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_a_kept_turn_reads_back_with_its_calls_and_the_same_events(
    client, monkeypatch, stream
) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, {**ASK, "stream": stream}, approval=True)
    raw = await response.text()
    sent = _events(raw) if stream else None
    answered = sent[-1]["response"] if sent else json.loads(raw)
    read = await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)
    assert await read.json() == answered
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    replayed = _events(await replay.text())
    assert replayed[-1]["response"] == answered
    if sent is not None:
        assert replayed == sent


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AS_OWNER, APP], ids=["owner", "app"])
async def test_the_conversation_lists_the_turns_calls_in_order(
    client, monkeypatch, headers
) -> None:
    response = await _turn(client, monkeypatch, headers, ASK, approval=True)
    body = await response.json()
    conversation = body["conversation"]["id"]
    listed = await client.get(f"/v1/conversations/{conversation}/items?order=asc", headers=headers)
    page = await listed.json()
    assert listed.status == 200, page
    assert [item["type"] for item in page["data"]] == [
        "message",
        "message",
        "mcp_call",
        "mcp_approval_request",
        "message",
    ]
    assert page["data"][1:] == body["output"]


@pytest.mark.asyncio
async def test_the_next_turn_is_given_the_reply_and_not_the_tool_output(
    client, monkeypatch
) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, ASK)
    first = await response.json()
    seen: list[str] = []

    async def _next(state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        seen.append(message)
        slot.append("chunk", "ok", "chunk")
        slot.append("done", "", "done")

    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _next)
    again = await client.post(
        PATH, json={**ASK, "previous_response_id": first["id"]}, headers=AS_OWNER
    )
    assert again.status == 200, await again.text()
    (prompt,) = seen
    assert "Let me look." in prompt and "Found it." in prompt
    assert "the notes" not in prompt


@pytest.mark.asyncio
async def test_a_turn_with_no_record_is_read_from_its_rows_as_before(client) -> None:
    response = await client.post(PATH, json=ASK, headers=AS_OWNER)
    body = await response.json()
    (item,) = body["output"]
    assert item["content"][0]["text"] == "Done."


@pytest.mark.asyncio
async def test_a_record_with_no_marks_still_reads(client) -> None:
    response = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    answered = _events(await response.text())[-1]["response"]
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    assert _events(await replay.text())[-1]["response"] == answered


class _ScriptTurn:
    """Stands in for ``_run_chat``: feeds the live record one step at a time.

    A step is ``("text", str)``, ``("back", str)``, ``("cut",)``, ``("drop",)`` or
    ``("call", output)``."""

    def __init__(self, *steps: tuple[Any, ...]) -> None:
        self.steps = steps

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        live.open_turn(state, slot, 1)
        for n, step in enumerate(self.steps):
            if step[0] == "text":
                _ToolTurn._say(state, slot, step[1])
            elif step[0] == "cut":
                live.cut(state, slot.key)
            elif step[0] == "drop":
                live.drop(state, slot.key)
            elif step[0] == "back":
                live.note_given_back(state, slot.key, step[1])
            else:
                call = {**CALL, "tool_call_id": f"call-{n}", "slot": slot.key}
                live.note_tool_call(state, slot.key, call)
                live.note_tool_result(
                    state, slot.key, {"tool_call_id": f"call-{n}", "final": True, "output": step[1]}
                )
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


def _texts(output: list[dict[str, Any]]) -> list[str]:
    return [i["content"][0]["text"] for i in output if i["type"] == "message"]


async def _scripted(client, monkeypatch, *steps: tuple[Any, ...], stream: bool = False):
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _ScriptTurn(*steps))
    response = await client.post(PATH, json={**ASK, "stream": stream}, headers=AS_OWNER)
    if stream:
        return _events(await response.text())
    return await response.json()


@pytest.mark.asyncio
async def test_text_the_engine_withdrew_is_not_in_the_answer(client, monkeypatch) -> None:
    steps = (("text", "I cannot help."), ("drop",), ("text", "Here it is."))
    body = await _scripted(client, monkeypatch, *steps)
    assert _texts(body["output"]) == ["Here it is."]
    events = await _scripted(client, monkeypatch, *steps, stream=True)
    final = events[-1]["response"]
    assert _texts(final["output"]) == ["Here it is."]
    withdrawn = [
        e["item"]
        for e in events
        if e["type"] == "response.output_item.done" and e["item"]["type"] == "message"
    ][0]
    assert withdrawn["status"] == "incomplete"
    assert withdrawn["id"] not in {i["id"] for i in final["output"]}
    replay = await client.get(f"{PATH}/{final['id']}?stream=true", headers=AS_OWNER)
    assert _events(await replay.text()) == events


@pytest.mark.asyncio
async def test_a_cut_starts_a_new_message_item(client, monkeypatch) -> None:
    steps = (("text", "One."), ("cut",), ("text", "Two."))
    body = await _scripted(client, monkeypatch, *steps)
    assert _texts(body["output"]) == ["One.", "Two."]
    events = await _scripted(client, monkeypatch, *steps, stream=True)
    assert _texts(events[-1]["response"]["output"]) == ["One.", "Two."]


@pytest.mark.asyncio
async def test_call_texts_past_the_turns_budget_are_cut(client, monkeypatch) -> None:
    from kiro_crew.dashboard import crew_api_response_feed as feed

    monkeypatch.setattr(feed, "TOOL_TEXT_MAX", 40)
    body = await _scripted(client, monkeypatch, ("call", "z" * 100), ("text", "done"))
    call = body["output"][0]
    assert call["output"].endswith(feed.CUT_MARK)
    # Charged as the side file spells them: each quote of the arguments is 2 bytes.
    spent = feed.side_bytes(call["arguments"]) + len(call["output"]) - len(feed.CUT_MARK)
    assert spent == 40
    # The reply survives, and the turn says its call texts were cut.
    assert _texts(body["output"]) == ["done"]
    assert (body["status"], body["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )
    assert "omitted_tool_items" not in body["crew"]
    read = await client.get(f"{PATH}/{body['id']}", headers=AS_OWNER)
    assert (await read.json())["output"] == body["output"]


@pytest.mark.asyncio
async def test_a_turn_with_no_call_keeps_the_record_shape_an_older_build_reads(
    client,
) -> None:
    response = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    answered = _events(await response.text())[-1]["response"]
    path = client.app[STORE_KEY].directory / f"{answered['id']}.json"
    stream = json.loads(path.read_text(encoding="utf-8"))["stream"]
    assert set(stream) == {"deltas", "item_id", "error"}


async def _both_and_replay(client, monkeypatch, *steps: tuple[Any, ...]):
    """The JSON answer's output, and the stream's final output after checking that the
    stream read back is the stream sent."""
    body = await _scripted(client, monkeypatch, *steps)
    events = await _scripted(client, monkeypatch, *steps, stream=True)
    replay = await client.get(
        f"{PATH}/{events[-1]['response']['id']}?stream=true", headers=AS_OWNER
    )
    assert _events(await replay.text()) == events
    return body["output"], events[-1]["response"]["output"]


@pytest.mark.asyncio
async def test_a_withdrawn_segment_takes_its_text_before_a_call_with_it(
    client, monkeypatch
) -> None:
    steps = (("text", "a"), ("call", "out"), ("text", "b"), ("drop",), ("text", "c"))
    for output in await _both_and_replay(client, monkeypatch, *steps):
        assert [i["type"] for i in output] == ["mcp_call", "message"]
        assert _texts(output) == ["c"]


@pytest.mark.asyncio
async def test_text_given_back_after_a_cut_stays_with_its_segment(client, monkeypatch) -> None:
    steps = (("text", "a"), ("cut",), ("back", "b"), ("text", "c"), ("drop",), ("text", "d"))
    for output in await _both_and_replay(client, monkeypatch, *steps):
        assert _texts(output) == ["ab", "d"]


@pytest.mark.asyncio
async def test_a_reply_that_ends_on_a_cut_keeps_the_old_record_shape(client, monkeypatch) -> None:
    events = await _scripted(client, monkeypatch, ("text", "Done."), ("cut",), stream=True)
    answered = events[-1]["response"]
    path = client.app[STORE_KEY].directory / f"{answered['id']}.json"
    stream = json.loads(path.read_text(encoding="utf-8"))["stream"]
    assert set(stream) == {"deltas", "item_id", "error"}
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    assert _events(await replay.text()) == events


class _TwoTurns:
    """Stands in for ``_run_chat``: a turn with a call, then a second turn of the same
    cycle (a sub-agent's synthesis) with a call of the same engine id, then ``done``."""

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        for turn, words in ((1, "first"), (2, "second")):
            live.open_turn(state, slot, turn)
            live.note_tool_call(state, slot.key, {**CALL, "slot": slot.key})
            live.note_tool_result(
                state, slot.key, {"tool_call_id": "call-1", "final": True, "output": words}
            )
            _ToolTurn._say(state, slot, words)
            live.close_turn(state, slot.key, turn, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_a_later_turn_of_the_same_cycle_is_in_the_answer(client, monkeypatch, stream) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _TwoTurns())
    response = await client.post(PATH, json={**ASK, "stream": stream}, headers=AS_OWNER)
    raw = await response.text()
    output = _events(raw)[-1]["response"]["output"] if stream else json.loads(raw)["output"]
    assert [i["type"] for i in output] == ["mcp_call", "message", "mcp_call", "message"]
    assert _texts(output) == ["first", "second"]
    assert [i["output"] for i in output if i["type"] == "mcp_call"] == ["first", "second"]


def test_no_two_places_of_a_turn_share_an_item_id() -> None:
    from kiro_crew.dashboard.crew_api_response_stream import item_id

    first = "msg_" + "a" * 24 + "00000001"
    ids = [item_id(first, i) for i in range(64)] + [item_id(first, i, "mcp_") for i in range(64)]
    assert ids[0] == first
    assert len(set(ids)) == len(ids)
    assert all(len(i) == 36 for i in ids)


class _FastAnswer:
    """Stands in for ``_run_chat``: the turn ends while its approval's id is still read."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        live.open_turn(state, slot, 1)
        release = self.release

        async def _lookup() -> list[tuple[dict[str, Any], Any]]:
            await release.wait()
            return [({"request_id": "req-1", "id": APPROVAL}, None)]

        record = live.watched(state, slot.key)[0]
        ask = live._Ask(
            record=record,
            request_id="req-1",
            server_label="builtin",
            name="Write",
            arguments="",
            lookup=_lookup,
        )
        live._add(state, slot.key, live._ASK, payload=ask, size=1)
        ask.start()
        _ToolTurn._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")
        # After the route's loop has read the record: the id comes only from the wait
        # past the loop, which lasts up to the route's wake.
        later = 0.05  # flake-ok: the order under test; the route waits for the read
        asyncio.get_running_loop().call_later(later, release.set)


@pytest.mark.asyncio
async def test_an_approval_whose_id_is_read_after_the_turn_ended_keeps_its_item(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _FastAnswer())
    body = await (await client.post(PATH, json=ASK, headers=AS_OWNER)).json()
    assert [i["type"] for i in body["output"]] == ["mcp_approval_request", "message"]
    assert body["output"][0]["id"] == APPROVAL


class _SlowLookup:
    """Stands in for ``_run_chat``: the turn ends while its approval's id is still read,
    and the read outlasts the route's wait."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        live.open_turn(state, slot, 1)
        release = self.release

        async def _lookup() -> list[tuple[dict[str, Any], Any]]:
            await release.wait()
            return [({"request_id": "req-1", "id": APPROVAL}, None)]

        record = live.watched(state, slot.key)[0]
        ask = live._Ask(
            record=record,
            request_id="req-1",
            server_label="builtin",
            name="Write",
            arguments="",
            lookup=_lookup,
        )
        live._add(state, slot.key, live._ASK, payload=ask, size=1)
        ask.start()
        _ToolTurn._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_an_approval_whose_id_is_still_read_at_the_end_is_counted(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    turn = _SlowLookup()
    # The read never ends before the release below, so the wait always times out.
    monkeypatch.setattr(responses, "WAKE_SECS", 0.01)  # flake-ok: the timeout is the case
    monkeypatch.setattr(responses, "_run_chat", turn)
    try:
        body = await (await client.post(PATH, json=ASK, headers=AS_OWNER)).json()
    finally:
        turn.release.set()
    # The reply survives; the approval is left out, counted, and the turn says so.
    assert [i["type"] for i in body["output"]] == ["message"]
    assert _texts(body["output"]) == ["done"]
    assert (body["status"], body["incomplete_details"]) == (
        "incomplete",
        {"reason": "tool_call_limit"},
    )
    assert body["crew"]["omitted_tool_items"] == 1


class _CallPastBound:
    """Stands in for ``_run_chat``: reply text, a large call, then a second call past the
    text bound, then more reply text. It notes how many parts the record held after
    each step."""

    def __init__(self) -> None:
        self.parts: list[int] = []

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        live.open_turn(state, slot, 1)
        record = live.watched(state, slot.key)[0]
        _ToolTurn._say(state, slot, "Let me look. ")
        for call, text in (("call-1", "x" * 500), ("call-2", "y" * 500)):
            live.note_tool_call(
                state,
                slot.key,
                {**CALL, "slot": slot.key, "tool_call_id": call, "input_preview": text},
            )
            live.note_tool_result(
                state, slot.key, {"tool_call_id": call, "final": True, "output": "ok"}
            )
            self.parts.append(len(record.parts))
        _ToolTurn._say(state, slot, "after")
        self.parts.append(len(record.parts))
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


async def _bounded_both_ways(
    client, monkeypatch, turn: Any, reason: str, omitted: int | None
) -> list[dict[str, Any]]:
    """A turn made by *turn* answered as JSON and as a stream: each ends ``incomplete``
    with *reason* and *omitted* tool items left out, reads back the same, and keeps a
    record file a build without tool items reads. The JSON answer's output."""
    from kiro_crew.dashboard import crew_api_responses as responses

    outputs = []
    for stream in (False, True):
        monkeypatch.setattr(responses, "_run_chat", turn())
        response = await client.post(PATH, json={**ASK, "stream": stream}, headers=AS_OWNER)
        raw = await response.text()
        answered = _events(raw)[-1]["response"] if stream else json.loads(raw)
        _valid("Response", answered)
        assert (answered["status"], answered["incomplete_details"]) == (
            "incomplete",
            {"reason": reason},
        )
        assert answered["crew"].get("omitted_tool_items") == omitted
        read = await (await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)).json()
        assert {**read, "conversation": None} == {**answered, "conversation": None}
        path = client.app[STORE_KEY].directory / f"{answered['id']}.json"
        plain = json.loads(path.read_text(encoding="utf-8"))
        assert _base_build_reads(plain)
        assert plain["response"]["incomplete_details"] is None
        assert plain["response"]["crew"] == {"ignored_parameters": []}
        if stream:
            assert _events(raw)[-1]["type"] == "response.incomplete"
            replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
            assert _events(await replay.text()) == _events(raw)
        outputs.append(answered["output"])

    def same(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Two turns, so two ids.
        return [{**i, "id": None} for i in output]

    assert same(outputs[0]) == same(outputs[1])
    return outputs[0]


@pytest.mark.asyncio
async def test_a_turn_past_its_text_bound_keeps_its_reply_and_parts_and_ends_incomplete(
    client, monkeypatch
) -> None:
    monkeypatch.setattr(live, "MAX_TEXT_CHARS", 600)
    turns: list[_CallPastBound] = []

    def made() -> _CallPastBound:
        turns.append(_CallPastBound())
        return turns[-1]

    output = await _bounded_both_ways(client, monkeypatch, made, "turn_token_limit", None)
    # The second call passed the bound: the record kept all it held, kept the call and
    # its result with their long texts cut, and took no more reply text.
    assert [turn.parts for turn in turns] == [[3, 5, 5], [3, 5, 5]]
    assert [(i["type"], i.get("status")) for i in output] == [
        ("message", "completed"),
        ("mcp_call", "completed"),
        ("mcp_call", "completed"),
    ]
    assert _texts(output) == ["Let me look. "]
    assert (output[1]["arguments"], output[1]["output"]) == ("x" * 500, "ok")
    assert (output[2]["name"], output[2]["arguments"], output[2]["output"]) == (
        "fs_read",
        "[cut]",
        "[cut]",
    )


class _FilledThenWithdrawn(_ToolTurn):
    """Stands in for ``_run_chat``: segment 1 fills the record with a large call, the
    segment ends, and the engine withdraws segment 2."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "Let me look. ")
        live.note_tool_call(state, slot.key, {**CALL, "slot": slot.key, "input_preview": "x" * 700})
        live.note_tool_result(
            state, slot.key, {"tool_call_id": "call-1", "final": True, "output": "ok"}
        )
        live.cut(state, slot.key)
        self._say(state, slot, "Sorry, I can't.")
        live.drop(state, slot.key)
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_a_drop_after_the_record_filled_keeps_the_segment_that_ended(
    client, monkeypatch
) -> None:
    monkeypatch.setattr(live, "MAX_TEXT_CHARS", 600)
    output = await _bounded_both_ways(
        client, monkeypatch, _FilledThenWithdrawn, "turn_token_limit", None
    )
    # Segment 1 stays in the JSON answer, the stream and the kept record: the cut that
    # ended it is kept, so the drop withdraws only text recorded after it.
    assert [i["type"] for i in output] == ["message", "mcp_call"]
    assert _texts(output) == ["Let me look. "]


class _Asks(_ToolTurn):
    """Stands in for ``_run_chat``: reply text, two calls, an approval, then reply text."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "Let me look. ")
        for call in ("call-1", "call-2"):
            live.note_tool_call(state, slot.key, {**CALL, "slot": slot.key, "tool_call_id": call})
            live.note_tool_result(
                state, slot.key, {"tool_call_id": call, "final": True, "output": call}
            )

        async def _lookup() -> list[tuple[dict[str, Any], Any]]:
            return [({"request_id": "req-1", "id": APPROVAL}, None)]

        live.note_approval(state, slot, "req-1", _lookup, now=True)
        self._say(state, slot, "Found it.")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_a_turn_past_its_part_bound_keeps_its_reply_and_parts_and_counts_the_rest(
    client, monkeypatch
) -> None:
    monkeypatch.setattr(live, "MAX_PARTS", 1)
    output = await _bounded_both_ways(client, monkeypatch, _Asks, "tool_call_limit", 2)
    # The first call is kept with its result; the second call and the approval are not.
    assert [(i["type"], i.get("output")) for i in output] == [
        ("message", None),
        ("mcp_call", "call-1"),
        ("message", None),
    ]
    assert _texts(output) == ["Let me look. ", "Found it."]


def _base_build_reads(raw: dict[str, Any]) -> bool:
    """The shape a build without tool items accepts: at most one output item, a
    ``message``, and no stream or one without marks."""
    output = raw["response"]["output"]
    stream = raw["stream"]
    return (
        len(output) <= 1
        and all(i["type"] == "message" for i in output)
        and (stream is None or set(stream) == {"deltas", "item_id", "error"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_a_tool_turns_record_file_is_one_an_older_build_reads(
    client, monkeypatch, stream
) -> None:
    store = client.app[STORE_KEY]
    response = await _turn(client, monkeypatch, AS_OWNER, {**ASK, "stream": stream})
    raw = await response.text()
    answered = _events(raw)[-1]["response"] if stream else json.loads(raw)
    path = store.directory / f"{answered['id']}.json"
    assert _base_build_reads(json.loads(path.read_text(encoding="utf-8")))
    side = store.directory / f"{answered['id']}.tools"
    # An older build never opens the side file: without it the turn reads its reply.
    hidden = side.with_name("hidden")
    rename_with_retry(side, hidden)
    plain = await (await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)).json()
    assert [i["type"] for i in plain["output"]] == ["message"]
    assert _texts(plain["output"]) == ["Let me look. Found it."]
    # Back again (the next upgrade), the turn reads whole, with its stream.
    rename_with_retry(hidden, side)
    whole = await (await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)).json()
    assert whole["output"] == answered["output"]
    if stream:
        replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
        assert _events(await replay.text()) == _events(raw)


@pytest.mark.asyncio
async def test_a_damaged_side_file_is_set_aside_and_the_reply_still_reads(
    client, monkeypatch
) -> None:
    store = client.app[STORE_KEY]
    body = await (await _turn(client, monkeypatch, AS_OWNER, ASK)).json()
    side = store.directory / f"{body['id']}.tools"
    side.write_text('{"output": [], "stream": null}\n', encoding="utf-8")
    read = await client.get(f"{PATH}/{body['id']}", headers=AS_OWNER)
    assert read.status == 200
    kept = await read.json()
    _valid("Response", kept)
    assert _texts(kept["output"]) == ["".join(_texts(body["output"]))]
    # Its tool items are gone, and the read says so: the record file holds no count.
    assert (kept["status"], kept["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )
    assert "omitted_tool_items" not in kept["crew"]
    assert not side.exists()
    assert list(store.directory.glob(f"{body['id']}.tools.damaged-*"))
    # The record file says so too: a later read answers the same.
    again = await (await client.get(f"{PATH}/{body['id']}", headers=AS_OWNER)).json()
    assert again == kept


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
async def test_a_reply_cut_in_two_keeps_a_record_file_an_older_build_reads(
    client, monkeypatch, stream
) -> None:
    store = client.app[STORE_KEY]
    steps = (("text", "One."), ("cut",), ("text", "Two."))
    if stream:
        answered = (await _scripted(client, monkeypatch, *steps, stream=True))[-1]["response"]
    else:
        answered = await _scripted(client, monkeypatch, *steps)
    path = store.directory / f"{answered['id']}.json"
    assert _base_build_reads(json.loads(path.read_text(encoding="utf-8")))
    read = await (await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)).json()
    assert _texts(read["output"]) == ["One.", "Two."]


class _QuickAnswer:
    """Stands in for ``_run_chat``: the owner answers the approval in the step after
    its card registered, before the route's reader reaches it, and no chat event
    stream read the request meanwhile."""

    async def __call__(self, state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        live.open_turn(state, slot, 1)
        waiting = [True]

        async def _lookup() -> list[tuple[dict[str, Any], Any]]:
            # Only a request still waiting is listed.
            return [({"request_id": "req-1", "id": APPROVAL}, None)] if waiting[0] else []

        live.note_approval(state, slot, "req-1", _lookup)
        await asyncio.sleep(0)
        waiting[0] = False
        _ToolTurn._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_an_approval_the_owner_answers_at_once_keeps_its_item(client, monkeypatch) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: dict(_CARD))
    monkeypatch.setattr(responses, "_run_chat", _QuickAnswer())
    body = await (await client.post(PATH, json=ASK, headers=AS_OWNER)).json()
    assert [i["type"] for i in body["output"]] == ["mcp_approval_request", "message"]
    assert body["output"][0]["id"] == APPROVAL


@pytest.mark.asyncio
async def test_a_tools_name_title_and_server_are_bounded(client, monkeypatch) -> None:
    long = {"mcp_server": "s" * 5000, "tool_name": "", "tool": "t" * 5000}
    for key, value in long.items():
        monkeypatch.setitem(CALL, key, value)
    meta = {"mcp_server": "s" * 5000, "tool_title": "w" * 5000, "tool_input": "{}"}
    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: meta)
    body = await (await _turn(client, monkeypatch, AS_OWNER, ASK, approval=True)).json()
    tools = [i for i in body["output"] if i["type"] != "message"]
    assert [i["type"] for i in tools] == ["mcp_call", "mcp_approval_request"]
    for item in tools:
        for field in ("server_label", "name"):
            assert len(item[field]) == 256
            assert item[field].endswith("[cut]")
    # A label is cut in place: the reply and every part are kept, nothing is left out,
    # and the turn says it was cut.
    assert _texts(body["output"]) == ["Let me look. ", "Found it."]
    assert (body["status"], body["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )
    assert "omitted_tool_items" not in body["crew"]


@pytest.mark.asyncio
async def test_a_long_title_the_answer_does_not_show_leaves_the_turn_completed(
    client, monkeypatch
) -> None:
    # A shell call's title is its whole command; the item's name is its tool name.
    monkeypatch.setitem(CALL, "tool", "t" * 300)
    meta = {"tool_name": "execute_bash", "tool_title": "w" * 300, "tool_input": "{}"}
    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: meta)
    body = await (await _turn(client, monkeypatch, AS_OWNER, ASK, approval=True)).json()
    assert body["status"] == "completed", body
    assert body["incomplete_details"] is None
    tools = [i for i in body["output"] if i["type"] != "message"]
    assert [i["name"] for i in tools] == ["fs_read", "execute_bash"]


@pytest.mark.asyncio
async def test_an_approval_input_past_the_pending_bound_is_cut_with_a_mark(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard.crew_api_approvals import PENDING_ARGUMENTS_MAX
    from kiro_crew.dashboard.crew_api_response_feed import TOOL_TEXT_MAX

    long = "x" * (max(PENDING_ARGUMENTS_MAX, TOOL_TEXT_MAX) + 1)
    meta = {"tool_name": "fs_write", "tool_title": "Write", "tool_input": long}
    monkeypatch.setattr(live, "_permission_meta", lambda _slot, _request: meta)
    body = await (await _turn(client, monkeypatch, AS_OWNER, ASK, approval=True)).json()
    ask = next(i for i in body["output"] if i["type"] == "mcp_approval_request")
    assert ask["arguments"].endswith(" [cut]")
    assert (body["status"], body["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )


@pytest.mark.asyncio
async def test_a_turn_whose_side_file_passes_the_file_bound_keeps_its_reply_incomplete(
    client, monkeypatch, caplog
) -> None:
    from kiro_crew.dashboard import crew_api_response_records as records

    monkeypatch.setattr(records, "MAX_FILE_BYTES", 4000)
    monkeypatch.setitem(CALL, "input_preview", "x" * 5000)
    caplog.set_level(logging.WARNING, logger=records.__name__)
    response = await _turn(client, monkeypatch, AS_OWNER, {**ASK, "stream": True})
    answered = _events(await response.text())[-1]["response"]
    # The answer is whole: the bound is the record's.
    assert [i["type"] for i in answered["output"]] == ["message", "mcp_call", "message"]
    assert answered["output"][1]["arguments"] == "x" * 5000
    read = await client.get(f"{PATH}/{answered['id']}", headers=AS_OWNER)
    assert read.status == 200, await read.text()
    kept = await read.json()
    _valid("Response", kept)
    # Kept without its tool items, never with a stream made again from them.
    assert (kept["status"], kept["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )
    # The one call item it dropped is counted.
    assert kept["crew"]["omitted_tool_items"] == 1
    assert _texts(kept["output"]) == ["Let me look. Found it."]
    assert not (client.app[STORE_KEY].directory / f"{answered['id']}.tools").exists()
    assert "kept incomplete without its tool items" in caplog.text
    # No stream was kept: the replay is the kept reply's, never the sent one renumbered.
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    events = _events(await replay.text())
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"] == kept
    assert not any(e.get("item", {}).get("type") == "mcp_call" for e in events)


class _FailedTurn(_ToolTurn):
    """Stands in for ``_run_chat``: a call, then the turn ends on its error row."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "Let me look. ")
        live.note_tool_call(state, slot.key, {**CALL, "slot": slot.key})
        live.note_tool_result(
            state, slot.key, {"tool_call_id": "call-1", "final": True, "output": "the notes"}
        )
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("error", "the model is unavailable", "error")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_a_failed_turn_gives_its_calls_as_json_as_its_stream_does(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _FailedTurn())
    body = await (await client.post(PATH, json=ASK, headers=AS_OWNER)).json()
    streamed = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    final = _events(await streamed.text())[-1]["response"]
    assert (body["status"], final["status"]) == ("failed", "failed")

    def calls(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Two turns, so two ids.
        return [{**i, "id": None} for i in output if i["type"] == "mcp_call"]

    assert calls(body["output"]) == calls(final["output"])
    assert len(calls(body["output"])) == 1
    # Its reply text stays out of the JSON answer, as before.
    assert _texts(body["output"]) == []
    read = await client.get(f"{PATH}/{body['id']}", headers=AS_OWNER)
    assert (await read.json())["output"] == body["output"]


@pytest.mark.asyncio
async def test_the_next_turn_is_given_a_split_reply_as_one_reply(client, monkeypatch) -> None:
    response = await _turn(client, monkeypatch, AS_OWNER, ASK)
    first = await response.json()
    seen: list[str] = []

    async def _next(state: Any, slot: Any, message: str, **kwargs: Any) -> None:
        seen.append(message)
        slot.append("chunk", "ok", "chunk")
        slot.append("done", "", "done")

    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _next)
    again = await client.post(
        PATH, json={**ASK, "previous_response_id": first["id"]}, headers=AS_OWNER
    )
    assert again.status == 200, await again.text()
    (prompt,) = seen
    assert prompt.count("[Previous assistant response]") == 1
    assert "Let me look. Found it." in prompt


class _Refined(_ToolTurn):
    """Stands in for ``_run_chat``: a call, a refining frame with a new title and the
    same arguments, then a second call."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        frame = {**CALL, "slot": slot.key, "tool_name": "", "input_preview": "a" * 30}
        live.note_tool_call(state, slot.key, frame)
        live.note_tool_call(state, slot.key, {**frame, "tool": "Read notes.md"})
        live.note_tool_call(
            state, slot.key, {**frame, "tool_call_id": "call-2", "input_preview": "b" * 10}
        )
        self._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_a_refined_call_is_charged_once_against_the_turns_budget(client, monkeypatch) -> None:
    from kiro_crew.dashboard import crew_api_response_feed as feed
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(feed, "TOOL_TEXT_MAX", 45)
    monkeypatch.setattr(responses, "_run_chat", _Refined())
    body = await (await client.post(PATH, json=ASK, headers=AS_OWNER)).json()
    calls = [i for i in body["output"] if i["type"] == "mcp_call"]
    assert [(c["name"], c["arguments"]) for c in calls] == [
        ("Read notes.md", "a" * 30),
        ("Reading notes.md", "b" * 10),
    ]


class _CutThenRaise(_ToolTurn):
    """Stands in for ``_run_chat``: two text segments split by a cut, then it raises."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "One.")
        live.cut(state, slot.key)
        self._say(state, slot, "Two.")
        await asyncio.sleep(0)
        raise RuntimeError("the runner broke")


@pytest.mark.asyncio
async def test_a_stream_that_ends_on_an_error_replays_its_events_number_for_number(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _CutThenRaise())
    streamed = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    sent = _events(await streamed.text())
    assert sent[-1]["type"] == "error"
    first = next(e for e in sent if e["type"] == "response.created")["response"]["id"]
    replay = await client.get(f"{PATH}/{first}?stream=true", headers=AS_OWNER)
    assert _events(await replay.text()) == sent


class _Retitled(_ToolTurn):
    """Stands in for ``_run_chat``: a call with long arguments, retitled three times."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        frame = {**CALL, "slot": slot.key, "tool_name": "", "input_preview": "a" * 1000}
        for title in ("one", "two", "three", "four"):
            live.note_tool_call(state, slot.key, {**frame, "tool": title})
        live.note_tool_result(state, slot.key, {"tool_call_id": "call-1", "final": True})
        self._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_a_retitled_calls_arguments_are_kept_once_in_its_stream(client, monkeypatch) -> None:
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(responses, "_run_chat", _Retitled())
    streamed = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    sent = _events(await streamed.text())
    answered = sent[-1]["response"]
    assert answered["output"][0]["name"] == "four"
    side = client.app[STORE_KEY].directory / f"{answered['id']}.tools"
    assert side.read_text(encoding="utf-8").count("a" * 1000) == 2  # the item and its opening
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    assert replay.status == 200, await replay.text()
    assert _events(await replay.text()) == sent


class _Reargued(_ToolTurn):
    """Stands in for ``_run_chat``: a call whose refining frame names new arguments."""

    async def _run(self, state: Any, slot: Any) -> None:
        live.open_turn(state, slot, 1)
        self._say(state, slot, "Let me look. ")
        frame = {**CALL, "slot": slot.key, "input_preview": "a" * 30}
        live.note_tool_call(state, slot.key, frame)
        # A control character is 6 bytes as the side file spells it.
        live.note_tool_call(state, slot.key, {**frame, "input_preview": "\x01" * 30})
        live.note_tool_result(state, slot.key, {"tool_call_id": "call-1", "final": True})
        self._say(state, slot, "done")
        live.close_turn(state, slot.key, 1, "completed")
        slot.append("done", "", "done")


@pytest.mark.asyncio
async def test_new_arguments_of_a_refined_call_are_charged_against_the_turns_budget(
    client, monkeypatch
) -> None:
    from kiro_crew.dashboard import crew_api_response_feed as feed
    from kiro_crew.dashboard import crew_api_responses as responses

    monkeypatch.setattr(feed, "TOOL_TEXT_MAX", 40)
    monkeypatch.setattr(responses, "_run_chat", _Reargued())
    streamed = await client.post(PATH, json={**ASK, "stream": True}, headers=AS_OWNER)
    sent = _events(await streamed.text())
    answered = sent[-1]["response"]
    # The stream gave both values, so both are charged: the second is cut in place, its
    # control characters charged 6 bytes each.
    (call,) = [i for i in answered["output"] if i["type"] == "mcp_call"]
    assert call["arguments"] == "\x01" + feed.CUT_MARK
    assert _texts(answered["output"]) == ["Let me look. ", "done"]
    assert (answered["status"], answered["incomplete_details"]) == (
        "incomplete",
        {"reason": "turn_token_limit"},
    )
    assert "omitted_tool_items" not in answered["crew"]
    side = client.app[STORE_KEY].directory / f"{answered['id']}.tools"
    assert side.read_text(encoding="utf-8").count("a") >= 30
    replay = await client.get(f"{PATH}/{answered['id']}?stream=true", headers=AS_OWNER)
    assert _events(await replay.text()) == sent
