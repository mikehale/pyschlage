"""The uWeave session handshake.

The handshake has four steps. After it, all records are encrypted:

1. The app writes a connection request that is not encrypted. The request
   holds the random nonce of the app. The lock replies with its own nonce.
2. The app extends the SAT macaroon of the lock into a session token and
   writes it. The lock must reply with a tag that the app can also calculate.
   This proves that the lock has the same secret.
3. Both sides derive the session key and id from the two nonces.
4. The app authorizes the session with a Cloud Access Token. This is the
   first encrypted record.

The body of step 1 holds a version range, a packet size, a security mode and
the nonce. The app has a "connection request byte". This byte is the framing
header, which :meth:`pyschlage.ble.framing.Packetizer.connection_request`
adds. Thus, no other code adds a second one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from hmac import compare_digest
import secrets
import struct
from typing import Any, Protocol

from ..exceptions import BleSessionError, UWeaveError
from . import crypto, framing, uweave

CatMinter = Callable[[str], Awaitable[str | bytes]]
"""Gets a new Cloud Access Token for the hex value that the lock sent.

:meth:`pyschlage.aio.Schlage.mint_cat` does this, if you bind the lock to it
(for example, with :func:`functools.partial`). It returns the token as hex.
Bytes are also accepted.
"""

# The app writes these values before its nonce: the oldest and newest
# protocol versions that it supports and the largest packet that it accepts,
# as big-endian 16-bit integers. Then one byte gives the security mode.
# Commissioning sends the same record with a newest version of 1, the
# unsecured mode, and no nonce.
#
# The bytes are the same as the bytes that the app sends. Their meaning comes
# from schlage-uweave (https://github.com/huguesb/schlage-uweave), which
# follows libuweave.
_VERSION_1 = 1
_VERSION_2 = 2
_SECURITY_MODE_TOKEN = 2

_CONNECTION_REQUEST_PREAMBLE = struct.pack(
    ">HHHB", _VERSION_1, _VERSION_2, framing.PACKET_SIZE, _SECURITY_MODE_TOKEN
)

# The reply from the lock starts with the version that it chose and its
# packet size. In version 2, a flag comes next and then the nonce. In version
# 1, the nonce comes immediately after the packet size. A BE489WB and a
# BE499WB2 chose version 2. schlage-uweave uses version 1 with a BE459. We did
# not see version 1.
#
# If the flag is not zero, the app must get a new CAT for that value. The app
# only compares the flag with zero and copies it unchanged into the request
# for the new CAT. We only saw zero. We cannot cause a different value,
# because the lock sets the byte before the app sends more than this record.
_RESPONSE_HEADER = struct.Struct(">HH")


class RecordChannel(Protocol):
    """Sends complete uWeave records to a lock and receives them from it.

    An implementation handles the framing and the GATT characteristics. Its
    callers only see complete records.
    """

    async def write_connection_request(self, body: bytes) -> None:
        """Writes an app-initiated connection request. This request has its
        own framing and is always one packet.

        :param body: The request body.
        :type body: bytes
        """
        ...  # pragma: no cover

    async def write(self, record: bytes) -> None:
        """Writes a record.

        :param record: The record. If the session is open, the record is
            already encrypted.
        :type record: bytes
        """
        ...  # pragma: no cover

    async def read(self) -> bytes:
        """Reads the next record the lock sends.

        :rtype: bytes
        """
        ...  # pragma: no cover


def parse_connection_response(response: bytes) -> tuple[int, bytes]:
    """Splits the lock's reply to a connection request.

    :param response: The reply.
    :type response: bytes
    :return: The flag that tells if a new CAT is necessary, and the random
        nonce of the lock. Protocol version 1 has no flag, so the flag is 0.
    :rtype: tuple[int, bytes]
    :raise pyschlage.exceptions.BleSessionError: When the reply is too short to
        hold a nonce, the nonce has the wrong length, or the protocol version
        is not supported.
    """
    too_short = BleSessionError(
        f"connection response is {len(response)} bytes, too short to hold a nonce"
    )
    if len(response) < _RESPONSE_HEADER.size:
        raise too_short
    version, _packet_size = _RESPONSE_HEADER.unpack_from(response)
    body = response[_RESPONSE_HEADER.size :]
    if version == _VERSION_1:
        flag, nonce = 0, body
    elif version == _VERSION_2:
        flag, nonce = (body[0] if body else 0), body[1:]
    else:
        raise BleSessionError(f"the lock chose unknown protocol version {version}")
    if len(nonce) < crypto.RANDOM_LEN:
        raise too_short
    if len(nonce) > crypto.RANDOM_LEN:
        raise BleSessionError(
            f"the lock's nonce is {len(nonce)} bytes, expected {crypto.RANDOM_LEN}"
        )
    return flag, nonce


class Session:
    """A uWeave session with a lock.

    You can make calls at the same time, but they run one after the other. A
    lock replies in order, and a reply does not identify its request.

    If a call is cancelled, times out, or cannot be decrypted, the session
    closes. The reply possibly has not arrived yet, and the next call would
    read it as its own reply. To continue, make a new connection and a new
    session. If the lock reports a failure, the session stays open.
    """

    def __init__(
        self, channel: RecordChannel, mint_cat: CatMinter | None = None
    ) -> None:
        """Initializes a Session.

        :param channel: Sends records to the lock and receives them from it.
        :type channel: pyschlage.ble.session.RecordChannel
        :param mint_cat: Gets a new Cloud Access Token. Necessary only if the
            lock asks for one. The lock asks by setting a flag in its reply to
            the connection request.
        :type mint_cat: collections.abc.Callable or None
        """
        self._channel = channel
        self._mint_cat = mint_cat
        self._cipher: crypto.RecordCipher | None = None
        self._turn = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        """Whether the session has been established."""
        return self._cipher is not None

    async def open(
        self,
        sat: str | bytes,
        cat: str | bytes,
        *,
        auth_mode: uweave.AuthMode = uweave.AuthMode.TOKEN,
    ) -> None:
        """Runs the handshake.

        :param sat: The SAT from local pairing or the cloud service, as a hex
            string or decoded bytes.
        :type sat: str or bytes
        :param cat: The Cloud Access Token of the lock, in the same form. Not
            used if the lock asks for a new one.
        :type cat: str or bytes
        :param auth_mode: Where the tokens came from.
        :type auth_mode: pyschlage.ble.AuthMode
        :raise pyschlage.exceptions.BleSessionError: When the reply from the
            lock does not verify, a token is not valid, or the lock asks for a
            new CAT and there is no way to get one.
        :raise pyschlage.exceptions.UWeaveError: When the lock rejects the
            authorization.
        """
        async with self._turn:
            self._cipher = None
            cipher = await self._handshake(sat, cat, auth_mode)
            # Set the cipher only after the handshake succeeds. Then a session
            # that the lock did not authorize never looks open.
            self._cipher = cipher

    async def _handshake(
        self, sat: str | bytes, cat: str | bytes, auth_mode: uweave.AuthMode
    ) -> crypto.RecordCipher:
        """Runs the handshake and returns the cipher of the session it opened."""
        sat_bytes = crypto.decode_token(sat)
        cat_bytes = crypto.decode_token(cat)
        # Decode the SAT here only to find a missing or bad SAT before we
        # send anything to the lock.
        crypto.Macaroon.decode(sat_bytes)

        client_random = secrets.token_bytes(crypto.RANDOM_LEN)
        await self._channel.write_connection_request(
            _CONNECTION_REQUEST_PREAMBLE + client_random
        )
        flag, server_random = parse_connection_response(await self._channel.read())

        record, sat_tag = crypto.extend_sat(sat_bytes, client_random, server_random)
        await self._channel.write(record)
        reply = await self._channel.read()
        expected = crypto.session_tag(sat_tag, 2, client_random, server_random)
        if not compare_digest(reply, expected):
            # The lock did not send the correct tag, so it does not have the
            # secret for this SAT. Stop.
            raise BleSessionError("the lock's handshake reply did not verify")

        if flag:
            if self._mint_cat is None:
                raise BleSessionError(
                    "the lock asked for a freshly minted CAT, but no minter "
                    "was supplied"
                )
            cat_bytes = crypto.decode_token(
                await self._mint_cat((bytes([flag]) + server_random).hex())
            )

        session_key, session_id = crypto.derive_session(
            client_random, server_random, sat_tag
        )
        cipher = crypto.RecordCipher(session_key, session_id)
        uweave.decode_response(
            await self._round_trip(cipher, uweave.authorize_cat(cat_bytes, auth_mode))
        )
        return cipher

    async def call(self, record: bytes, *, request_id: int | None = None) -> Any:
        """Sends a trait or ownership call and returns the payload of the lock's reply.

        All trait replies, for writes and for reads, put the payload one level
        down in the result of the envelope. This method gets the payload from
        that level. It also makes sure that the command succeeded.

        To find the payload, this method looks for key 17. This test is not
        always correct: :data:`pyschlage.ble.uweave.RESULT` and
        :data:`pyschlage.ble.uweave.REPORT_OPERATING_MODE` are both ``17``.
        Thus, a lock-state report with an operating mode would look like an
        envelope. Here the test is safe, because no trait reply is a lock-state
        report. The lock-state read has a different reply, so it uses
        :meth:`read_lock_state`.

        :param record: The plaintext CBOR record to send.
        :type record: bytes
        :param request_id: The ID to check in an ownership reply.
        :type request_id: int or None
        :rtype: Any
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return uweave.command_result(
            await self._exchange(record, request_id=request_id)
        )

    async def _exchange(self, record: bytes, *, request_id: int | None = None) -> Any:
        """Sends a record and returns the result of the reply's envelope.

        This is :meth:`call` without the step that gets the payload. It is for
        the one reply that does not put its payload under a second
        :data:`pyschlage.ble.uweave.RESULT`.
        """
        async with self._turn:
            if self._cipher is None:
                raise BleSessionError("the session is not open")
            try:
                reply = await self._round_trip(self._cipher, record)
            except BaseException:
                # This includes cancellation. The counters possibly do not
                # agree, or a reply has not arrived yet. We cannot know which.
                self._cipher = None
                raise
        return uweave.decode_response(reply, request_id=request_id)

    async def _round_trip(self, cipher: crypto.RecordCipher, record: bytes) -> bytes:
        """Encrypts and sends a record, and returns the decrypted reply.

        The caller must hold ``self._turn``.
        """
        await self._channel.write(cipher.encrypt(record))
        return cipher.decrypt(await self._channel.read())

    async def read_lock_state(self) -> Any:
        """Reads the lock's current state.

        :return: The lock-state report, keyed by the ``REPORT_*`` constants in
            :mod:`pyschlage.ble.uweave`.
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure, or when its reply is not shaped like a lock-state reply.
        """
        return uweave.lock_state_report(await self._exchange(uweave.read_lock_state()))

    async def set_locked(self, locked: bool, user_id: str) -> Any:
        """Locks or unlocks the lock.

        :param locked: True to lock, False to unlock.
        :type locked: bool
        :param user_id: The account making the change, which the lock records.
        :type user_id: str
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return await self.call(uweave.set_locked(locked, user_id))

    async def write_trait(
        self, trait: int, attribute: int, value: Any, user_id: str
    ) -> Any:
        """Writes one attribute of a trait.

        :param trait: The trait to write, e.g.
            :data:`pyschlage.ble.uweave.TRAIT_LOCK_CONFIG`.
        :type trait: int
        :param attribute: The attribute of that trait.
        :type attribute: int
        :param value: The value to write.
        :param user_id: The account making the change, which the lock records.
        :type user_id: str
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return await self.call(uweave.write_trait(trait, attribute, value, user_id))

    async def read_trait(
        self, trait: int, attribute: int, method_id: int = uweave.METHOD_GET
    ) -> Any:
        """Reads one attribute of a trait.

        :param trait: The trait to read, e.g.
            :data:`pyschlage.ble.uweave.TRAIT_LOCK_DATA`.
        :type trait: int
        :param attribute: The attribute of that trait.
        :type attribute: int
        :param method_id: The method to call. Use the default for a trait
            read. For single-value reads of the lock config group, use
            :data:`pyschlage.ble.uweave.METHOD_2`.
        :type method_id: int
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return await self.call(uweave.read_trait(trait, attribute, method_id))

    async def get_access_code_length(self) -> int:
        """Reads the number of digits in the lock's access codes.

        A value of ``0`` means that the lock has no length set. The app does
        not read access codes in that case. This read was verified on a
        Sense BE479 with firmware ``004.031.000``: the lock returned ``4``.
        A reported length of ``0`` was not tested on hardware.

        :rtype: int
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure, or when its reply is not an integer.
        """
        value = await self.call(uweave.read_access_code_length())
        if type(value) is not int:
            raise UWeaveError(
                f"lock reported access-code length {value!r}, expected an integer"
            )
        return value

    async def set_access_code_length(self, length: int) -> Any:
        """Sets the number of digits in the lock's access codes.

        .. danger::

           On a Sense BE479, this write **deletes every keypad access code**.
           That happens even when the new length is the same as the current
           length. Add the codes again after you change the length.

        This write was verified on a Sense BE479 with firmware
        ``004.031.000`` for lengths ``4`` and ``6``. Each write returned
        ``COMMAND_DONE``, a later read returned the length that was set,
        and every stored code was wiped. Lengths ``5``, ``7`` and ``8``
        were not tested on hardware.

        :param length: The number of digits, from 4 to 8.
        :type length: int
        :raise pyschlage.exceptions.InvalidCodeError: When the length is not
            4 to 8.
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return await self.call(uweave.set_access_code_length(length))

    async def add_access_code(self, name: str, code: str) -> str:
        """Adds a keypad access code to the lock.

        The code must be a string of digits. Include leading zeros. The lock
        stores the PIN as an integer, and reconstructs leading zeros from its
        access-code length. This method reads that length first and refuses
        the add if the lengths do not match.

        Adding a code was verified on a Sense BE479 with firmware
        ``004.031.000``. This branch's method returned a UUID, and the code
        appeared in the lock's stored list. A leading-zero code was stored.
        Keypad entry of a leading-zero code was not tested. This branch's
        length-mismatch refusal was not tested against a real lock.

        This method does not support Sense Pro packed-hex PINs.

        :param name: The name of the code.
        :type name: str
        :param code: The access code's digits, including leading zeros.
        :type code: str
        :return: The UUID of the new code.
        :rtype: str
        :raise pyschlage.exceptions.InvalidCodeError: When the name or the
            code is not valid, or when the code length does not match the
            lock.
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        record, access_code_id = uweave.add_access_code(name, code)
        uweave.check_code_matches_length(code, await self.get_access_code_length())
        await self.call(record)
        return access_code_id

    async def delete_access_code(self, code: str) -> Any:
        """Deletes the keypad access code that has this value.

        The lock identifies the code by its integer value, not by its UUID.
        Deleting one code was verified on a Sense BE479 with firmware
        ``004.031.000``. This branch's method removed a stored code,
        including a code with a leading zero. Keypad entry of a
        leading-zero code was not tested.

        The code must be 4 to 8 digits. This method does not require the
        current lock length. On a Sense BE479, a length write deletes every
        code, so a leftover code of another length is not expected there.

        :param code: The access code's digits, including leading zeros.
        :type code: str
        :raise pyschlage.exceptions.InvalidCodeError: When the code is not
            4 to 8 ASCII digits.
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        return await self.call(uweave.delete_access_code(code))

    async def delete_all_access_codes(self, *, confirm: bool = False) -> Any:
        """Deletes every keypad access code on the lock.

        .. danger::

           You cannot undo this. Pass ``confirm=True`` to run it.

        On a Sense BE479 with firmware ``004.031.000``, this method reads
        the current access-code length and writes that same length again.
        That path was verified with this branch's method: it read ``4``
        and wrote ``4``, and the stored list was empty afterwards.

        The Android app's trait 4 delete-all envelope
        ``{1: 8, 2: 5, 16: {0: 4, 1: 2}}`` is not used here. That lock
        rejected it with error ``5``. The envelope was sent once. The
        meaning of error ``5`` is not documented. The public API does not
        send that envelope.

        :param confirm: Must be True. This is a guard against an accidental
            call.
        :type confirm: bool
        :raise ValueError: When ``confirm`` is not True.
        :raise pyschlage.exceptions.InvalidCodeError: When the lock has no
            valid access-code length to write back.
        :raise pyschlage.exceptions.BleSessionError: When the session is not
            open, or fails.
        :raise pyschlage.exceptions.UWeaveError: When the lock reports a
            failure.
        """
        if confirm is not True:
            raise ValueError(
                "delete_all_access_codes requires confirm=True; "
                "this deletes every keypad code on the lock"
            )
        length = await self.get_access_code_length()
        # Writing the current length again is how a BE479 clears its codes.
        return await self.set_access_code_length(length)
