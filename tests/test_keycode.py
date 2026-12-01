"""The PIN calls, run through the installed yalexs-ble's lease on a fake link."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from yalexs_ble import Commands, OperationError, PushLock, YaleXSBLEError
from yalexs_ble.session import Session
from yalexs_ble.util import _simple_checksum

from yalexs_ble_credentials import (
    KeycodeError,
    clear_keycode,
    get_keycode,
    set_keycode,
    set_keycode_schedule,
)

# What the lock sends back for one frame written, built from that frame.
Answer = Callable[[bytes], Sequence[bytes]]
Call = Callable[..., Coroutine[Any, Any, object]]

_CALLS = [
    pytest.param(get_keycode, (1,), id="get_keycode"),
    pytest.param(set_keycode, (1, "1234"), id="set_keycode"),
    pytest.param(clear_keycode, (1,), id="clear_keycode"),
    pytest.param(set_keycode_schedule, (1,), id="set_keycode_schedule"),
]


def _frame(hex_str: str) -> bytes:
    """Build a frame from hex with a valid simple checksum in byte 3."""
    frame = bytearray.fromhex(hex_str)
    frame[0x03] = 0
    frame[0x03] = _simple_checksum(frame)
    return bytes(frame)


# A captured UnityGetKeyCode reply for slot 200 holding 135790.
GET_200_PIN = bytes.fromhex("bb39004ec800135790ffffffff0000000000")


def _reply(frame: bytes, error: int | None = None) -> bytes:
    """The reply to frame, holding its bytes 4 to 15; a given error replaces byte 15."""
    reply = bytearray(18)
    reply[0x00] = 0xBB
    reply[0x01] = frame[0x01]
    reply[0x04:0x10] = frame[0x04:0x10]
    if error is not None:
        reply[0x0F] = error
    return _frame(reply.hex())


def _answer(
    error: int | None = None, *, offset: int = 0x04, data: bytes = b""
) -> Answer:
    """Answer with _reply(frame, error), with data written at offset."""

    def answer(frame: bytes) -> list[bytes]:
        reply = bytearray(_reply(frame, error))
        reply[offset : offset + len(data)] = data
        return [_frame(reply.hex())]

    return answer


def _changed(offset: int) -> Answer:
    """Answer with _reply(frame), the low bit of byte offset flipped."""

    def answer(frame: bytes) -> list[bytes]:
        reply = bytearray(_reply(frame))
        reply[offset] ^= 0x01
        return [_frame(reply.hex())]

    return answer


def _frames(*frames: bytes) -> Answer:
    """Answer with frames, whatever was written."""
    return lambda _frame: frames


_unanswered = _frames()


@contextmanager
def _lock_answering(
    *answers: Answer,
) -> Iterator[tuple[PushLock, Session, MagicMock]]:
    """A running PushLock on a real Lock and Session whose nth write gets answers[n].

    The client is a mock, the frames are not encrypted, and the wait for a reply
    lasts 0.05 s.
    """
    push_lock = PushLock(
        address="aa:bb:cc:dd:ee:30",
        key="0800200c9a66",
        key_index=1,
        always_connected=False,
    )
    push_lock._name = "Test Lock"
    push_lock._running = True
    push_lock._ble_device = MagicMock(address=push_lock.address)
    lock = push_lock._get_lock_instance()
    client = MagicMock(
        is_connected=True, disconnect=AsyncMock(), write_gatt_char=AsyncMock()
    )
    session = Session(
        client,
        push_lock.name,
        lock._lock,
        lock._disconnected_futures,
        lock._failed_write_disconnects,
        lock._internal_state_callback,
    )
    session.cipher_encrypt = MagicMock(update=bytes)
    lock.client = client
    lock.session = session
    lock.secure_session = MagicMock()
    push_lock._client = lock
    pending = iter(answers)

    def write(_char: object, frame: bytes, _response: bool) -> None:
        for reply in next(pending)(frame):
            session._notify(0, bytearray(reply))

    client.write_gatt_char.side_effect = write
    with (
        patch.object(push_lock, "_ensure_connected", AsyncMock(return_value=lock)),
        patch("yalexs_ble.util.asyncio_timeout", lambda _: asyncio.timeout(0.05)),
    ):
        yield push_lock, session, client


def _written(client: MagicMock) -> list[bytes]:
    """The frames written to the lock, in order."""
    return [bytes(c.args[1]) for c in client.write_gatt_char.await_args_list]


def _assert_nothing_sent(push_lock: PushLock, client: MagicMock) -> None:
    """Assert that push_lock neither connected nor wrote a frame."""
    push_lock._ensure_connected.assert_not_awaited()  # type: ignore[attr-defined]
    client.write_gatt_char.assert_not_awaited()


def _failure_lines(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    """The level and message of each record at WARNING or above or naming a failure."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.levelno >= logging.WARNING or " failed: " in r.getMessage()
    ]


def _refused_lines(caplog: pytest.LogCaptureFixture) -> int:
    """The number of frames the session logged as not the awaited reply."""
    return sum(
        r.getMessage() == "Test Lock: Response is not the awaited frame, waiting "
        "for next one"
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# The lease key
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("call", "args"), _CALLS)
@pytest.mark.parametrize("slot", [1, -1], ids=["slot-in-range", "slot-out-of-range"])
async def test_a_push_lock_whose_options_lack_the_lease_key_is_refused(
    call: Call, args: tuple[Any, ...], slot: int
) -> None:
    with _lock_answering() as (push_lock, _session, client):
        with (
            patch.object(push_lock, "supported_options", return_value={"status"}),
            pytest.raises(
                NotImplementedError,
                match=rf"^{call.__name__} needs the lease key in "
                r"PushLock\.supported_options\(\), which this yalexs-ble lacks$",
            ),
        ):
            await call(push_lock, slot, *args[1:])

        _assert_nothing_sent(push_lock, client)


# ---------------------------------------------------------------------------
# The checks before the lease
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("call", "args"), _CALLS)
@pytest.mark.parametrize("slot", [-1, 0x10000])
async def test_a_slot_out_of_range_is_refused_before_connecting(
    call: Call, args: tuple[Any, ...], slot: int, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG), _lock_answering() as (push_lock, _, client):
        with pytest.raises(
            ValueError,
            match=rf"^Keycode slot out of range \(0 to 0xFFFF\): {slot}$",
        ):
            await call(push_lock, slot, *args[1:])

        _assert_nothing_sent(push_lock, client)
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", ["", "12a4", "123456789012345", "12 4", "١٢٣٤"])
@pytest.mark.parametrize("call", [set_keycode, clear_keycode])
async def test_a_pin_that_is_not_1_to_14_digits_is_refused_before_connecting(
    call: Call, pin: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG), _lock_answering() as (push_lock, _, client):
        with pytest.raises(ValueError) as raised:
            await call(push_lock, 1, pin)

        _assert_nothing_sent(push_lock, client)
    assert str(raised.value) == f"PIN must be 1-14 digits (0-9): {pin!r}"
    assert not caplog.records


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_type", [-1, 0x100])
async def test_a_credential_type_out_of_range_is_refused_before_connecting(
    credential_type: int, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG), _lock_answering() as (push_lock, _, client):
        with pytest.raises(
            ValueError,
            match=r"^Credential type is not an unsigned one-byte value \(0 to 0xFF\): "
            f"{credential_type}$",
        ):
            await set_keycode_schedule(push_lock, 1, credential_type)

        _assert_nothing_sent(push_lock, client)
    assert not caplog.records


# ---------------------------------------------------------------------------
# The frames
# ---------------------------------------------------------------------------


# The Access frame set_keycode writes, whatever its slot and PIN.
_SET_ACCESS = "ee2b0000 0000000000000000 80 00 0000 0200"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "args", "frames"),
    [
        pytest.param(
            get_keycode, (200,), ["ee390000 c800 00000000000000000000 0200"], id="get"
        ),
        pytest.param(
            get_keycode, (0,), ["ee390000 0000 00000000000000000000 0200"], id="get-0"
        ),
        pytest.param(
            get_keycode,
            (0xFFFF,),
            ["ee390000 ffff 00000000000000000000 0200"],
            id="get-0xffff",
        ),
        pytest.param(
            clear_keycode,
            (0x01C8,),
            ["ee280000 ffffffffffffff c8 00 01 0000 0200"],
            id="clear-no-pin",
        ),
        pytest.param(
            clear_keycode,
            (0x01C8, "135790"),
            ["ee280000 135790ffffffff c8 00 01 0000 0200"],
            id="clear-pin",
        ),
        pytest.param(
            clear_keycode,
            (0,),
            ["ee280000 ffffffffffffff 00 00 00 0000 0200"],
            id="clear-0",
        ),
        pytest.param(
            clear_keycode,
            (0x8001,),
            ["ee280000 ffffffffffffff 01 00 80 0000 0200"],
            id="clear-0x8001",
        ),
        pytest.param(
            set_keycode,
            (200, "135790"),
            [
                "ee270000 135790ffffffff 00 00 000000 0200",
                _SET_ACCESS,
                "ee2c0000 135790ffffffff c8 00 00 0000 0200",
            ],
            id="set",
        ),
        pytest.param(
            set_keycode,
            (0x0102, "12345"),
            [
                "ee270000 12345fffffffff 00 00 000000 0200",
                _SET_ACCESS,
                "ee2c0000 12345fffffffff 02 00 01 0000 0200",
            ],
            id="set-odd-length-pin",
        ),
        pytest.param(
            set_keycode,
            (200, "0" * 14),
            [
                "ee270000 00000000000000 00 00 000000 0200",
                _SET_ACCESS,
                "ee2c0000 00000000000000 c8 00 00 0000 0200",
            ],
            id="set-14-zeros",
        ),
        pytest.param(
            set_keycode,
            (0, "1234"),
            [
                "ee270000 1234ffffffffff 00 00 000000 0200",
                _SET_ACCESS,
                "ee2c0000 1234ffffffffff 00 00 00 0000 0200",
            ],
            id="set-0",
        ),
        pytest.param(
            set_keycode,
            (0x8001, "1234"),
            [
                "ee270000 1234ffffffffff 00 00 000000 0200",
                _SET_ACCESS,
                "ee2c0000 1234ffffffffff 01 00 80 0000 0200",
            ],
            id="set-0x8001",
        ),
        pytest.param(
            set_keycode_schedule,
            (12,),
            ["ee2b0000 0000000000000000 80 ff 0c00 0200"],
            id="schedule-all",
        ),
        pytest.param(
            partial(set_keycode_schedule, credential_type=0x00),
            (12,),
            ["ee2b0000 0000000000000000 80 00 0c00 0200"],
            id="schedule-pin",
        ),
        pytest.param(
            set_keycode_schedule,
            (0x01C8,),
            ["ee2b0000 0000000000000000 80 ff c801 0200"],
            id="schedule-0x01c8",
        ),
        pytest.param(
            set_keycode_schedule,
            (0,),
            ["ee2b0000 0000000000000000 80 ff 0000 0200"],
            id="schedule-0",
        ),
        pytest.param(
            set_keycode_schedule,
            (0x8001,),
            ["ee2b0000 0000000000000000 80 ff 0180 0200"],
            id="schedule-0x8001",
        ),
    ],
)
async def test_a_call_writes_its_frames(
    call: Call, args: tuple[Any, ...], frames: list[str]
) -> None:
    with _lock_answering(*[_answer()] * len(frames)) as (push_lock, _session, client):
        await call(push_lock, *args)

    assert _written(client) == [_frame(frame) for frame in frames]


# ---------------------------------------------------------------------------
# The PIN in a Get reply
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "pin"),
    [
        ("135790ffffffff", "135790"),
        ("12345fffffffff", "12345"),
        ("ffffffffffffff", None),
        ("00000000000000", "0" * 14),
    ],
)
async def test_get_keycode_returns_the_pin_digits_before_the_padding(
    field: str, pin: str | None
) -> None:
    answer = _answer(offset=0x06, data=bytes.fromhex(field))
    with _lock_answering(answer) as (push_lock, _session, _client):
        assert await get_keycode(push_lock, 200) == pin


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["1a23ffffffffff", "12f4ffffffffff", "aaaaaaaaaaaaaa", "135790eeeeeeee"]
)
async def test_a_malformed_pin_field_raises_with_one_debug_line(
    field: str, caplog: pytest.LogCaptureFixture
) -> None:
    answer = _answer(offset=0x06, data=bytes.fromhex(field))
    with (
        caplog.at_level(logging.DEBUG),
        _lock_answering(answer) as (push_lock, _session, _client),
        pytest.raises(ValueError, match=r"^Malformed PIN field$"),
    ):
        await get_keycode(push_lock, 200)

    assert _failure_lines(caplog) == [
        (
            logging.DEBUG,
            "Test Lock: get_keycode failed: ValueError: Malformed PIN field",
        )
    ]


# ---------------------------------------------------------------------------
# The result byte
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "args", "answers", "command"),
    [
        pytest.param(
            get_keycode, (1,), [_answer(0x01)], Commands.KEYCODE_GET, id="get"
        ),
        pytest.param(
            clear_keycode, (1,), [_answer(0x01)], Commands.KEYCODE_CLEAR, id="clear"
        ),
        pytest.param(
            set_keycode,
            (1, "1234"),
            [_answer(), _answer(), _answer(0x01)],
            Commands.KEYCODE_COMMIT,
            id="commit",
        ),
    ],
)
async def test_result_0x01_raises_keycode_error(
    call: Call, args: tuple[Any, ...], answers: list[Answer], command: Commands
) -> None:
    with (
        _lock_answering(*answers) as (push_lock, _session, _client),
        pytest.raises(KeycodeError) as raised,
    ):
        await call(push_lock, *args)

    assert raised.value.command is command
    assert raised.value.error is OperationError.PARAM_NOT_PAIRED


@pytest.mark.asyncio
async def test_clear_keycode_keeps_an_unknown_error_as_an_int() -> None:
    with (
        _lock_answering(_answer(0x7F)) as (push_lock, _session, _client),
        pytest.raises(KeycodeError) as raised,
    ):
        await clear_keycode(push_lock, 5)

    assert raised.value.command is Commands.KEYCODE_CLEAR
    assert raised.value.error == 0x7F
    assert not isinstance(raised.value.error, OperationError)


@pytest.mark.asyncio
async def test_set_keycode_reads_no_result_from_the_set_and_access_replies() -> None:
    with _lock_answering(_answer(0x07), _answer(0x07), _answer()) as (
        push_lock,
        _session,
        client,
    ):
        await set_keycode(push_lock, 200, "135790")

    assert [frame[0x01] for frame in _written(client)] == [0x27, 0x2B, 0x2C]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        pytest.param(
            0x06, "KEYCODE_COMMIT failed: KEYCODE_EXISTING_KEY (0x06)", id="known"
        ),
        pytest.param(0x5A, "KEYCODE_COMMIT failed: unknown error (0x5A)", id="raw"),
    ],
)
async def test_a_keycode_error_names_the_command_and_the_error(
    error: int, message: str
) -> None:
    with (
        _lock_answering(_answer(), _answer(), _answer(error)) as (
            push_lock,
            _session,
            _client,
        ),
        pytest.raises(KeycodeError) as raised,
    ):
        await set_keycode(push_lock, 8, "135790")

    assert isinstance(raised.value, YaleXSBLEError)
    assert str(raised.value) == message


# ---------------------------------------------------------------------------
# The replies each matcher takes
# ---------------------------------------------------------------------------

# Each frame under test: the call that writes it, its arguments, its place among the
# call's frames, the number of those frames, and its opcode's name.
_STEPS: dict[str, tuple[Call, tuple[Any, ...], int, int, str]] = {
    "Set": (set_keycode, (200, "135790"), 0, 3, "KEYCODE_SET"),
    "Set-14-digits": (set_keycode, (200, "12345678901234"), 0, 3, "KEYCODE_SET"),
    "Access": (set_keycode, (200, "135790"), 1, 3, "KEYCODE_ACCESS"),
    "Commit": (set_keycode, (200, "135790"), 2, 3, "KEYCODE_COMMIT"),
    "Get": (get_keycode, (200,), 0, 1, "KEYCODE_GET"),
    "Clear": (clear_keycode, (200, "135790"), 0, 1, "KEYCODE_CLEAR"),
    "Schedule": (set_keycode_schedule, (0x0102,), 0, 1, "KEYCODE_ACCESS"),
}


async def _run_step(step: str, answer: Answer) -> None:
    """Run step's call; answer answers step's frame and _answer() the others."""
    call, args, index, count, _opcode = _STEPS[step]
    answers = [_answer()] * count
    answers[index] = answer
    with _lock_answering(*answers) as (push_lock, _session, _client):
        await call(push_lock, *args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "offset"),
    [
        ("Set", 0x04),
        ("Set", 0x06),
        ("Set-14-digits", 0x0A),
        ("Access", 0x04),
        ("Access", 0x0C),
        ("Commit", 0x0B),
        ("Commit", 0x0C),
        ("Commit", 0x0D),
        ("Get", 0x04),
        ("Get", 0x05),
        ("Schedule", 0x04),
        ("Schedule", 0x0C),
        ("Schedule", 0x0E),
        ("Schedule", 0x0F),
    ],
)
async def test_a_reply_differing_in_a_compared_field_is_refused(
    step: str, offset: int
) -> None:
    call, _args, _index, _count, opcode = _STEPS[step]
    with pytest.raises(
        TimeoutError,
        match=rf"^Test Lock: lock did not answer {call.__name__}: "
        rf"no matching {opcode} reply$",
    ):
        await _run_step(step, _changed(offset))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "offset"),
    [
        ("Set", 0x0A),
        ("Set", 0x0B),
        ("Set", 0x0C),
        ("Set", 0x0D),
        ("Access", 0x0D),
        ("Access", 0x0E),
        ("Commit", 0x04),
        ("Get", 0x06),
        ("Clear", 0x04),
        ("Clear", 0x0B),
        ("Clear", 0x0D),
        ("Schedule", 0x0D),
    ],
)
async def test_a_reply_differing_outside_the_compared_fields_is_taken(
    step: str, offset: int
) -> None:
    await _run_step(step, _changed(offset))


@pytest.mark.asyncio
@pytest.mark.parametrize("step", list(_STEPS))
@pytest.mark.parametrize("offset", [0x00, 0x01], ids=["acknowledgment", "other-opcode"])
async def test_an_acknowledgment_or_a_reply_to_another_opcode_is_refused(
    step: str, offset: int
) -> None:
    other = Commands.KEYCODE_SET if step == "Clear" else Commands.KEYCODE_CLEAR
    answer = _answer(offset=offset, data=bytes([0xAA if offset == 0x00 else other]))
    with pytest.raises(TimeoutError, match=rf"no matching {_STEPS[step][4]} reply$"):
        await _run_step(step, answer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "taken"),
    [
        pytest.param("135790f0000000", True, id="same-digits-other-padding"),
        pytest.param("135790a5ffffff", True, id="digits-end-at-0xA"),
        pytest.param("135791ffffffff", False, id="other-pin"),
        pytest.param("1357901fffffff", False, id="longer-pin"),
        pytest.param("13579fffffffff", False, id="shorter-pin"),
        pytest.param("f135790fffffff", False, id="no-digits"),
    ],
)
async def test_the_set_reply_is_compared_on_the_pin_digits(
    key: str, taken: bool
) -> None:
    answer = _answer(data=bytes.fromhex(key))
    if taken:
        await _run_step("Set", answer)
    else:
        with pytest.raises(TimeoutError, match=r"no matching KEYCODE_SET reply$"):
            await _run_step("Set", answer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "frames"),
    [
        # The acknowledgment, the reply for slot 201, then the reply for slot 200.
        pytest.param(
            "Get",
            [
                _frame("aa390000c800000000000000000000000000"),
                _frame("bb390000c900000000000000000000000000"),
                GET_200_PIN,
            ],
            id="Get-ack-and-slot",
        ),
        # Replies with 246801 and with 135790.
        pytest.param(
            "Set",
            [
                _frame("bb270000246801ffffffff00000000000000"),
                _frame("bb270000135790ffffffff00000000070000"),
            ],
            id="Set-pin",
        ),
        # Replies with access type 0x01 and 0x80.
        pytest.param(
            "Access",
            [
                _frame("bb2b00000000000000000000010000000000"),
                _frame("bb2b00000000000000000000800000070000"),
            ],
            id="Access-schedule",
        ),
        # Replies for slot 199 and slot 200.
        pytest.param(
            "Commit",
            [
                _frame("bb2c0000135790ffffffffc7000000000000"),
                _frame("bb2c000000000000000000c8000000000000"),
            ],
            id="Commit-slot",
        ),
    ],
)
async def test_a_reply_with_other_fields_leaves_the_wait_for_the_next_frame(
    step: str, frames: list[bytes], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        await _run_step(step, _frames(*frames))

    assert _refused_lines(caplog) == len(frames) - 1


# ---------------------------------------------------------------------------
# A wait with no reply
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unanswered_frame_raises_timeout_and_keeps_the_link(
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = (
        "Test Lock: lock did not answer set_keycode: no matching KEYCODE_SET reply"
    )
    with (
        caplog.at_level(logging.DEBUG),
        _lock_answering(_unanswered) as (push_lock, _session, client),
        pytest.raises(TimeoutError) as raised,
    ):
        await set_keycode(push_lock, 1, "135790")

    assert str(raised.value) == message
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert isinstance(raised.value.__cause__.__cause__, TimeoutError)
    assert len(_written(client)) == 1
    client.disconnect.assert_not_awaited()
    assert _failure_lines(caplog) == [
        (logging.DEBUG, f"Test Lock: set_keycode failed: TimeoutError: {message}")
    ]


@pytest.mark.asyncio
async def test_a_write_that_hangs_ends_the_link() -> None:
    async def never_returns(*_args: object) -> None:
        await asyncio.Event().wait()

    with _lock_answering() as (push_lock, _session, client):
        client.write_gatt_char.side_effect = never_returns
        with pytest.raises(
            TimeoutError,
            match=r"did not answer get_keycode: no matching KEYCODE_GET reply$",
        ):
            await get_keycode(push_lock, 200)
        await asyncio.sleep(0)

    assert len(_written(client)) == 1
    client.disconnect.assert_awaited_once()


# A Clear reply for slot 7 with KEYCODE_EXISTING_KEY.
_LATE_CLEAR_REPLY = _frame("bb280000ffffffffffffff07000000060000")


@pytest.mark.asyncio
async def test_a_late_clear_reply_is_taken_by_a_later_clear() -> None:
    """Known limit: a Clear's reply is matched by opcode alone."""
    answers = [_unanswered, _frames(_LATE_CLEAR_REPLY)]
    with _lock_answering(*answers) as (push_lock, _session, client):
        with pytest.raises(TimeoutError, match="did not answer clear_keycode"):
            await clear_keycode(push_lock, 7)
        with pytest.raises(KeycodeError, match="KEYCODE_EXISTING_KEY"):
            await clear_keycode(push_lock, 9)

    assert len(_written(client)) == 2
