"""Tests for keypad access-code management over Bluetooth LE."""

from typing import Any
from unittest import mock
from uuid import UUID

import cbor2
import pytest

from pyschlage.ble import backend, uweave
from pyschlage.exceptions import InvalidCodeError, UWeaveError

from .test_session import CAT, USER_ID, FakeLock, opened, sat

CODE_ID = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
LOCK_STATE = {uweave.REPORT_LOCK_STATE: 1}


def add_done_envelope() -> dict[int, Any]:
    """The reply that a Sense BE479 sent after a successful add."""
    return {1: 8, 2: 3, 17: {4: 0, 17: LOCK_STATE}}


class TestSessionAccessCodes:
    async def test_get_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(4)
        assert await sess.get_access_code_length() == 4
        assert cbor2.loads(lock.plaintexts[1]) == {1: 8, 2: 2, 16: {0: 5, 1: 15}}

    async def test_get_length_rejects_a_non_integer(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with("4")
        with pytest.raises(UWeaveError, match="expected an integer"):
            await sess.get_access_code_length()

    async def test_set_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        await sess.set_access_code_length(6)
        assert cbor2.loads(lock.plaintexts[1]) == {
            1: 8,
            2: 2,
            16: {0: 5, 1: 14, 2: {0: 6}},
        }

    async def test_add_reads_the_length_then_sends_the_verified_record(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with_envelope(
            {1: 8, 2: 2, 17: {17: 4}},
            add_done_envelope(),
        )
        with mock.patch("pyschlage.ble.uweave.uuid4", return_value=CODE_ID):
            access_code_id = await sess.add_access_code("Guest", "1234")
        assert access_code_id == str(CODE_ID)
        assert cbor2.loads(lock.plaintexts[1]) == {1: 8, 2: 2, 16: {0: 5, 1: 15}}
        assert cbor2.loads(lock.plaintexts[2]) == {
            1: 8,
            2: 3,
            16: {0: 4, 1: 0, 2: {0: CODE_ID.bytes, 1: "Guest", 2: 1234, 5: 0}},
        }

    async def test_add_accepts_the_nested_trait_reply(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(4, LOCK_STATE)
        with mock.patch("pyschlage.ble.uweave.uuid4", return_value=CODE_ID):
            assert await sess.add_access_code("Guest", "1234") == str(CODE_ID)

    async def test_add_refuses_a_code_of_the_wrong_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(4)
        with pytest.raises(InvalidCodeError, match="4 digits"):
            await sess.add_access_code("Guest", "12345")
        assert len(lock.plaintexts) == 2

    async def test_add_refuses_when_the_lock_has_no_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(0)
        with pytest.raises(InvalidCodeError, match="no access-code length"):
            await sess.add_access_code("Guest", "1234")
        assert len(lock.plaintexts) == 2

    async def test_add_does_not_talk_to_the_lock_for_a_bad_code(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        with pytest.raises(InvalidCodeError):
            await sess.add_access_code("Guest", "12")
        assert len(lock.plaintexts) == 1

    async def test_add_surfaces_a_failed_command(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with_envelope(
            {1: 8, 2: 2, 17: {17: 4}},
            {1: 8, 2: 3, 17: {4: 2, 18: {4: 5}}},
        )
        with pytest.raises(UWeaveError, match="command error 5"):
            await sess.add_access_code("Guest", "1234")

    async def test_delete_one(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        await sess.delete_access_code("0123")
        assert cbor2.loads(lock.plaintexts[1]) == {
            1: 8,
            2: 2,
            16: {0: 4, 1: 1, 2: {2: 123}},
        }

    async def test_delete_all_requires_confirm(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        with pytest.raises(ValueError, match="confirm=True"):
            await sess.delete_all_access_codes()
        assert len(lock.plaintexts) == 1

    async def test_delete_all_rewrites_the_current_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(4)
        await sess.delete_all_access_codes(confirm=True)
        assert cbor2.loads(lock.plaintexts[1]) == {1: 8, 2: 2, 16: {0: 5, 1: 15}}
        assert cbor2.loads(lock.plaintexts[2]) == {
            1: 8,
            2: 2,
            16: {0: 5, 1: 14, 2: {0: 4}},
        }

    async def test_delete_all_refuses_when_the_lock_has_no_length(self) -> None:
        lock = FakeLock()
        sess = await opened(lock)
        lock.replies_with(0)
        with pytest.raises(InvalidCodeError, match="Access code length"):
            await sess.delete_all_access_codes(confirm=True)
        assert len(lock.plaintexts) == 2


class TestBackendAccessCodes:
    async def opened(self) -> tuple[backend.BleBackend, FakeLock]:
        lock = FakeLock()
        from pyschlage.ble.session import Session

        session = Session(lock)
        await session.open(sat(), CAT)
        return backend.BleBackend(session, USER_ID), lock

    async def test_wrappers_use_the_session(self) -> None:
        ble, lock = await self.opened()
        lock.replies_with(4)
        assert await ble.get_access_code_length() == 4
        await ble.set_access_code_length(4)
        lock.replies_with_envelope(
            {1: 8, 2: 2, 17: {17: 4}},
            add_done_envelope(),
        )
        with mock.patch("pyschlage.ble.uweave.uuid4", return_value=CODE_ID):
            assert await ble.add_access_code("Guest", "1234") == str(CODE_ID)
        await ble.delete_access_code("1234")
        lock.replies_with(4)
        await ble.delete_all_access_codes(confirm=True)
        records = [cbor2.loads(record) for record in lock.plaintexts[1:]]
        assert [record[2] for record in records] == [
            uweave.METHOD_2,
            uweave.METHOD_2,
            uweave.METHOD_2,
            uweave.METHOD_3,
            uweave.METHOD_2,
            uweave.METHOD_2,
            uweave.METHOD_2,
        ]
        assert records[-1][16] == {0: 5, 1: 14, 2: {0: 4}}
        assert uweave.METHOD_5 not in [record[2] for record in records]
