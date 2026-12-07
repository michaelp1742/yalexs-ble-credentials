"""PIN calls for Yale and August locks over yalexs-ble."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from enum import IntEnum
from itertools import takewhile
from typing import TypeVar

from bleak.exc import BleakDBusError
from bleak_retry_connector import BLEAK_RETRY_EXCEPTIONS
from yalexs_ble import (
    DisconnectedError,
    LeasedLock,
    Magic,
    NotRunningError,
    OperationError,
    PushLock,
    ResponseError,
    ResultUnknownError,
    YaleXSBLEError,
    response_matcher,
)

_LOGGER = logging.getLogger(__name__)

_T = TypeVar("_T")

__version__ = "0.2.0"

__all__ = [
    "KEYCODE_CREDENTIAL_ALL",
    "KEYCODE_CREDENTIAL_INSIDE_DOOR_PIN",
    "KEYCODE_CREDENTIAL_PIN",
    "KeycodeCommand",
    "KeycodeError",
    "clear_all_keycodes",
    "clear_keycode",
    "get_keycode",
    "set_keycode",
    "set_keycode_schedule",
]

_KEYCODE_ACCESS_ALWAYS = 0x80
KEYCODE_CREDENTIAL_PIN = 0x00
KEYCODE_CREDENTIAL_INSIDE_DOOR_PIN = 0x05
# Every credential type, and the type set_keycode_schedule sends by default.
KEYCODE_CREDENTIAL_ALL = 0xFF
_KEYCODE_MAX_SLOT = 0xFFFF
_KEYCODE_PIN_BYTES = 7
_KEYCODE_MAX_DIGITS = _KEYCODE_PIN_BYTES * 2
# The offset of the byte that holds a keycode reply's result.
_RESULT_BYTE = 0x0F


class KeycodeCommand(IntEnum):
    """The opcodes of the keycode commands this package sends, at byte 1 of a frame.

    Each member equals the yalexs-ble Commands member of its name, where one exists.
    """

    KEYCODE_SET = 0x27
    KEYCODE_CLEAR = 0x28
    KEYCODE_CLEAR_ALL = 0x29
    KEYCODE_ACCESS = 0x2B
    KEYCODE_COMMIT = 0x2C
    KEYCODE_GET = 0x39


# The fields of a keycode reply that must equal the command's, by opcode.
_KEYCODE_REPLY_FIELDS: dict[int, tuple[slice, ...]] = {
    KeycodeCommand.KEYCODE_SET: (slice(0x04, 0x0B),),
    KeycodeCommand.KEYCODE_ACCESS: (slice(0x04, 0x0D),),
    KeycodeCommand.KEYCODE_COMMIT: (slice(0x0B, 0x0E),),
    KeycodeCommand.KEYCODE_GET: (slice(0x04, 0x06),),
    KeycodeCommand.KEYCODE_CLEAR: (),
    KeycodeCommand.KEYCODE_CLEAR_ALL: (),
}
# The keycode replies that hold a result at byte 15.
_KEYCODE_RESULT_OPCODES = frozenset(
    {
        KeycodeCommand.KEYCODE_CLEAR,
        KeycodeCommand.KEYCODE_CLEAR_ALL,
        KeycodeCommand.KEYCODE_COMMIT,
        KeycodeCommand.KEYCODE_GET,
    }
)
# set_keycode_schedule's reply must also return the slot at bytes 14 and 15; neither
# of the vendor's apps compares the credential type at byte 13.
_KEYCODE_SCHEDULE_REPLY_FIELDS = (slice(0x04, 0x0D), slice(0x0E, 0x10))
_OPERATION_ERRORS = {error.value: error for error in OperationError}

# How many times a PIN call runs again, each time on a new lease, after a lost link.
_LOST_LINK_RERUNS = 1
# yalexs-ble's RETRYABLE_EXCEPTIONS, the errors its commands retry.
_RERUN_EXCEPTIONS = (DisconnectedError, ResponseError, *BLEAK_RETRY_EXCEPTIONS)
# yalexs-ble's RETRY_BACKOFF_EXCEPTIONS, after which its commands pause 0.25 s.
_RERUN_BACKOFF_EXCEPTIONS = (BleakDBusError, DisconnectedError)


class KeycodeError(YaleXSBLEError):
    """The lock reported a non-zero result for a keycode command."""

    def __init__(self, command: KeycodeCommand, error: OperationError | int) -> None:
        self.command = command
        self.error = error
        name = error.name if isinstance(error, OperationError) else "unknown error"
        super().__init__(f"{command.name} failed: {name} (0x{error:02X})")


def _validate_int(value: int, name: str) -> None:
    """Raise TypeError for a bool or a value that is not an int."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _validate_keycode_slot(slot: int) -> None:
    """Raise ValueError for a slot that does not fit in two bytes (0 to 0xFFFF).

    A bool or a value that is not an int raises TypeError.
    """
    _validate_int(slot, "Keycode slot")
    if not 0 <= slot <= _KEYCODE_MAX_SLOT:
        raise ValueError(
            f"Keycode slot out of range (0 to 0x{_KEYCODE_MAX_SLOT:X}): {slot}"
        )


def _validate_credential_type(credential_type: int) -> None:
    """Raise ValueError for a credential type that does not fit one unsigned byte.

    A bool or a value that is not an int raises TypeError.
    """
    _validate_int(credential_type, "Credential type")
    if not 0 <= credential_type <= 0xFF:
        raise ValueError(
            "Credential type is not an unsigned one-byte value (0 to 0xFF): "
            f"{credential_type}"
        )


def _validate_uint(value: int, max_value: int, name: str) -> None:
    """Raise TypeError as _validate_int does, and ValueError outside 0 to max_value."""
    _validate_int(value, name)
    if not 0 <= value <= max_value:
        raise ValueError(f"{name} out of range (0-{max_value}): {value}")


def _validate_keycode_access(access_type: int, start_time: int, end_time: int) -> None:
    """Check only that each schedule value fits its field.

    What a value means is between the consumer and its lock.
    """
    _validate_uint(access_type, 0xFF, "access_type")
    _validate_uint(start_time, 0xFFFFFFFF, "start_time")
    _validate_uint(end_time, 0xFFFFFFFF, "end_time")


def _encode_keycode_pin(pin: str) -> bytes:
    """Pack a keypad PIN as BCD, first digit in the high nibble, padded with 0xF."""
    if not re.fullmatch(f"[0-9]{{1,{_KEYCODE_MAX_DIGITS}}}", pin):
        raise ValueError(f"PIN must be 1-{_KEYCODE_MAX_DIGITS} digits (0-9): {pin!r}")
    return bytes.fromhex(pin.ljust(_KEYCODE_MAX_DIGITS, "f"))


def _decode_keycode_pin(data: bytes) -> str | None:
    """Unpack a BCD keypad PIN padded with 0xF; None for a field of padding only.

    Raises ValueError for a field that is not digits followed by padding.
    """
    pin = data.hex().rstrip("f")
    if pin and not pin.isdigit():
        raise ValueError("Malformed PIN field")
    return pin or None


def _keycode_digits(encoded: bytes | bytearray) -> str:
    """Return a PIN field's digits, its nibbles before the first one above 9."""
    return "".join(takewhile(str.isdigit, encoded.hex()))


def _require_lease(push_lock: PushLock, name: str) -> None:
    """Raise NotImplementedError when push_lock's options lack the lease key."""
    if "lease" not in push_lock.supported_options():
        raise NotImplementedError(
            f"{name} needs the lease key in PushLock.supported_options(), "
            "which this yalexs-ble lacks"
        )


def _command(opcode: KeycodeCommand) -> bytearray:
    """Return the 18-byte frame of opcode, laid out as Session.build_command does."""
    command = bytearray(18)
    command[0x00] = Magic.COMMAND
    command[0x01] = opcode
    command[0x10] = 0x02
    return command


def _keycode_slot_command(
    opcode: KeycodeCommand, encoded: bytes, slot: int, credential_type: int
) -> bytearray:
    """Build the CLEAR or COMMIT frame: PIN field, slot and credential type."""
    command = _command(opcode)
    command[0x04:0x0B] = encoded
    command[0x0B] = slot & 0xFF
    command[0x0C] = credential_type
    command[0x0D] = slot >> 8
    return command


def _keycode_access_command(
    credential_type: int, access_type: int, start_time: int, end_time: int
) -> bytearray:
    """Build a KEYCODE_ACCESS frame: the schedule and the credential type."""
    command = _command(KeycodeCommand.KEYCODE_ACCESS)
    command[0x04:0x08] = start_time.to_bytes(4, "little")
    command[0x08:0x0C] = end_time.to_bytes(4, "little")
    command[0x0C] = access_type
    command[0x0D] = credential_type
    return command


def _keycode_reply_matcher(
    command: bytearray, fields: tuple[slice, ...] | None = None
) -> Callable[[bytes], bool]:
    """Match a keycode command's reply on the fields in _KEYCODE_REPLY_FIELDS.

    fields replaces the opcode's entry.
    """
    matches_reply = response_matcher(command[0x01])
    if fields is None:
        fields = _KEYCODE_REPLY_FIELDS[command[0x01]]
    value: Callable[[bytes | bytearray], object] = (
        _keycode_digits if command[0x01] == KeycodeCommand.KEYCODE_SET else bytes
    )

    def matches(data: bytes) -> bool:
        return matches_reply(data) and all(
            value(data[field]) == value(command[field]) for field in fields
        )

    return matches


async def _send_keycode(
    leased: LeasedLock, command: bytearray, fields: tuple[slice, ...] | None = None
) -> bytes:
    """Send a keycode command and return the reply its matcher takes.

    Raises KeycodeError when a reply that holds a result reports a failure.
    """
    opcode = KeycodeCommand(command[0x01])
    matches = _keycode_reply_matcher(command, fields)
    has_opcode = response_matcher(command[0x01])
    other_fields = False

    def matcher(data: bytes) -> bool:
        nonlocal other_fields
        if matches(data):
            return True
        if has_opcode(data):
            other_fields = True
        return False

    try:
        reply, _ = await leased.exchange(bytes(command), reply=matcher)
    except TimeoutError as err:
        if other_fields:
            raise TimeoutError(f"no matching {opcode.name} reply") from err
        raise TimeoutError(f"no {opcode.name} reply") from err
    if (
        opcode in _KEYCODE_RESULT_OPCODES
        and (result := reply[_RESULT_BYTE]) != OperationError.COMM_SUCCESS
    ):
        raise KeycodeError(opcode, _OPERATION_ERRORS.get(result, result))
    return reply


async def _lease_with_reruns(
    push_lock: PushLock, name: str, operation: Callable[[LeasedLock], Awaitable[_T]]
) -> _T:
    """Return what operation returns in a lease named name.

    A run that called operation and raised an error of _RERUN_EXCEPTIONS other than
    TimeoutError is followed by a run on a new lease, at most _LOST_LINK_RERUNS times.
    """
    called = False

    async def run(leased: LeasedLock) -> _T:
        nonlocal called
        called = True
        return await operation(leased)

    reruns = 0
    while True:
        try:
            return await push_lock.lease_lock(name, run)
        except NotRunningError as err:
            if not reruns:
                raise
            raise ResultUnknownError(
                f"{push_lock.name}: stopped during {name}; its result is unknown"
            ) from err
        # A TimeoutError is outside the re-run set, as yalexs-ble's commands do not
        # send a command again after one.
        except TimeoutError:
            raise
        except _RERUN_EXCEPTIONS as err:
            if not called or reruns == _LOST_LINK_RERUNS:
                raise
            _LOGGER.debug(
                "%s: running %s again after %s",
                push_lock.name,
                name,
                type(err).__name__,
            )
            if isinstance(err, _RERUN_BACKOFF_EXCEPTIONS):
                await asyncio.sleep(0.25)
        called = False
        reruns += 1


async def _send_in_lease(
    push_lock: PushLock,
    name: str,
    commands: Sequence[bytearray],
    fields: tuple[slice, ...] | None = None,
) -> None:
    """Send commands in order in each lease named name that _lease_with_reruns takes."""

    async def operation(leased: LeasedLock) -> None:
        for command in commands:
            await _send_keycode(leased, command, fields)

    await _lease_with_reruns(push_lock, name, operation)


async def get_keycode(push_lock: PushLock, slot: int) -> str | None:
    """Read the PIN in a keypad slot; None for a PIN field of seven 0xFF."""
    _require_lease(push_lock, "get_keycode")
    _validate_keycode_slot(slot)
    command = _command(KeycodeCommand.KEYCODE_GET)
    command[0x04:0x06] = slot.to_bytes(2, "little")

    async def operation(leased: LeasedLock) -> str | None:
        reply = await _send_keycode(leased, command)
        return _decode_keycode_pin(reply[0x06:0x0D])

    return await _lease_with_reruns(push_lock, "get_keycode", operation)


async def clear_keycode(
    push_lock: PushLock,
    slot: int,
    pin: str | None = None,
    *,
    credential_type: int = KEYCODE_CREDENTIAL_PIN,
) -> None:
    """Clear a keypad slot; the PIN field is pin, or seven 0xFF when pin is None."""
    _require_lease(push_lock, "clear_keycode")
    _validate_keycode_slot(slot)
    encoded = b"\xff" * _KEYCODE_PIN_BYTES if pin is None else _encode_keycode_pin(pin)
    _validate_credential_type(credential_type)
    command = _keycode_slot_command(
        KeycodeCommand.KEYCODE_CLEAR, encoded, slot, credential_type
    )
    await _send_in_lease(push_lock, "clear_keycode", [command])


async def clear_all_keycodes(push_lock: PushLock) -> None:
    """Clear the lock's keypad PINs with KeyCode_ClearAll."""
    _require_lease(push_lock, "clear_all_keycodes")
    command = _command(KeycodeCommand.KEYCODE_CLEAR_ALL)
    await _send_in_lease(push_lock, "clear_all_keycodes", [command])


async def set_keycode(
    push_lock: PushLock,
    slot: int,
    pin: str,
    *,
    credential_type: int = KEYCODE_CREDENTIAL_PIN,
    access_type: int = _KEYCODE_ACCESS_ALWAYS,
    start_time: int = 0,
    end_time: int = 0,
) -> None:
    """Program a PIN into a keypad slot.

    Sends KeyCode_Set, KeyCode_Access and KeyCode_Commit; the slot is not cleared first.
    credential_type goes into all three frames.
    """
    _require_lease(push_lock, "set_keycode")
    _validate_keycode_slot(slot)
    encoded = _encode_keycode_pin(pin)
    _validate_credential_type(credential_type)
    _validate_keycode_access(access_type, start_time, end_time)
    set_command = _command(KeycodeCommand.KEYCODE_SET)
    set_command[0x04:0x0B] = encoded
    set_command[0x0C] = credential_type
    access = _keycode_access_command(credential_type, access_type, start_time, end_time)
    commit = _keycode_slot_command(
        KeycodeCommand.KEYCODE_COMMIT, encoded, slot, credential_type
    )
    await _send_in_lease(push_lock, "set_keycode", [set_command, access, commit])


async def set_keycode_schedule(
    push_lock: PushLock,
    slot: int,
    credential_type: int = KEYCODE_CREDENTIAL_ALL,
    *,
    access_type: int = _KEYCODE_ACCESS_ALWAYS,
    start_time: int = 0,
    end_time: int = 0,
) -> None:
    """Send a KeyCode_Access with the schedule, the credential type and the slot.

    The reply holds no result byte, so the call does not raise a KeycodeError.
    """
    _require_lease(push_lock, "set_keycode_schedule")
    _validate_keycode_slot(slot)
    _validate_credential_type(credential_type)
    _validate_keycode_access(access_type, start_time, end_time)
    command = _keycode_access_command(
        credential_type, access_type, start_time, end_time
    )
    command[0x0E:0x10] = slot.to_bytes(2, "little")
    await _send_in_lease(
        push_lock, "set_keycode_schedule", [command], _KEYCODE_SCHEDULE_REPLY_FIELDS
    )
