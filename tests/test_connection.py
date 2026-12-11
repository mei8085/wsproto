from __future__ import annotations

import pytest

from wsproto.connection import CLIENT, SERVER, Connection, ConnectionState
from wsproto.events import (
    BytesMessage,
    CloseConnection,
    Ping,
    Pong,
    Request,
    TextMessage,
)
from wsproto.frame_protocol import CloseReason
from wsproto.utilities import LocalProtocolError


@pytest.mark.parametrize("client_sends", [True, False])
@pytest.mark.parametrize("final", [True, False])
def test_send_message(client_sends: bool, final: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    data = b"x" * 23
    remote.receive_data(local.send(BytesMessage(data=data, message_finished=final)))
    event = next(remote.events())
    assert isinstance(event, BytesMessage)
    assert event.data == data
    assert event.message_finished is final


@pytest.mark.parametrize("client_sends", [True, False])
@pytest.mark.parametrize(
    "code, reason",
    [(CloseReason.NORMAL_CLOSURE, "bye"), (CloseReason.GOING_AWAY, "👋👋")],
)
def test_closure(client_sends: bool, code: CloseReason, reason: str) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    remote.receive_data(local.send(CloseConnection(code=code, reason=reason)))
    event = next(remote.events())
    assert isinstance(event, CloseConnection)
    assert event.code is code
    assert event.reason == reason

    assert remote.state is ConnectionState.REMOTE_CLOSING
    assert local.state is ConnectionState.LOCAL_CLOSING

    local.receive_data(remote.send(event.response()))
    event = next(local.events())
    assert isinstance(event, CloseConnection)
    assert event.code is code
    assert event.reason == reason

    assert remote.state is ConnectionState.CLOSED  # type: ignore[comparison-overlap]
    assert local.state is ConnectionState.CLOSED

    with pytest.raises(LocalProtocolError):
        local.receive_data(b"foobar")


def test_abnormal_closure() -> None:
    client = Connection(CLIENT)
    client.receive_data(None)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code is CloseReason.ABNORMAL_CLOSURE
    assert client.state is ConnectionState.CLOSED


def test_close_whilst_closing() -> None:
    client = Connection(CLIENT)
    client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
    with pytest.raises(LocalProtocolError):
        client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))


def test_send_after_close() -> None:
    client = Connection(CLIENT)
    client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
    with pytest.raises(LocalProtocolError):
        client.send(TextMessage(data="", message_finished=True))


@pytest.mark.parametrize("client_sends", [True, False])
def test_ping_pong(client_sends: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    if client_sends:
        local = client
        remote = server
    else:
        local = server
        remote = client

    payload = b"x" * 23
    remote.receive_data(local.send(Ping(payload=payload)))
    event = next(remote.events())
    assert isinstance(event, Ping)
    assert event.payload == payload

    local.receive_data(remote.send(event.response()))
    event = next(local.events())
    assert isinstance(event, Pong)
    assert event.payload == payload


def test_unsolicited_pong() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    payload = b"x" * 23
    server.receive_data(client.send(Pong(payload=payload)))
    event = next(server.events())
    assert isinstance(event, Pong)
    assert event.payload == payload


@pytest.mark.parametrize("split_message", [True, False])
def test_data(split_message: bool) -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    data = "ƒñö®∂😎"
    server.receive_data(
        client.send(TextMessage(data=data, message_finished=not split_message)),
    )
    event = next(server.events())
    assert isinstance(event, TextMessage)
    assert event.message_finished is not split_message


def test_frame_protocol_gets_fed_garbage() -> None:
    client = Connection(CLIENT)

    payload = b"x" * 23
    frame = b"\x09" + bytearray([len(payload)]) + payload

    client.receive_data(frame)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code == CloseReason.PROTOCOL_ERROR


def test_protocol_error_closes_connection() -> None:
    client = Connection(CLIENT)

    payload = b"x" * 23
    frame = b"\x09" + bytearray([len(payload)]) + payload

    client.receive_data(frame)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code == CloseReason.PROTOCOL_ERROR

    # The parse failure moves the connection out of OPEN, so that only the
    # close response may still be sent.
    assert client.state is ConnectionState.REMOTE_CLOSING
    for sendable in (
        TextMessage(data="hello", message_finished=True),
        BytesMessage(data=b"hello", message_finished=True),
        Ping(payload=b"ping"),
        Pong(payload=b"pong"),
    ):
        with pytest.raises(LocalProtocolError):
            client.send(sendable)

    # The failure is reported exactly once, and no further inbound data is
    # delivered to the application.
    assert list(client.events()) == []
    client.receive_data(b"\x81\x01x")
    assert list(client.events()) == []

    # The close response may still be sent, which completes the handshake.
    response = client.send(event.response())
    assert response
    assert client.state is ConnectionState.CLOSED

    with pytest.raises(LocalProtocolError):
        client.send(TextMessage(data="hello", message_finished=True))

    # Losing the underlying connection afterwards does not report the close
    # a second time.
    client.receive_data(None)
    assert client.state is ConnectionState.CLOSED
    assert list(client.events()) == []


def test_protocol_error_after_local_close() -> None:
    client = Connection(CLIENT)

    client.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE))
    assert client.state is ConnectionState.LOCAL_CLOSING

    payload = b"x" * 23
    frame = b"\x09" + bytearray([len(payload)]) + payload

    client.receive_data(frame)
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code == CloseReason.PROTOCOL_ERROR

    # Our close frame was already sent, so there is nothing left to do.
    assert client.state is ConnectionState.CLOSED
    with pytest.raises(LocalProtocolError):
        client.send(event.response())


def test_abnormal_closure_after_remote_close() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    client.receive_data(
        server.send(CloseConnection(code=CloseReason.NORMAL_CLOSURE, reason="bye")),
    )
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert client.state is ConnectionState.REMOTE_CLOSING

    # If the transport goes away before we reply, the close has already been
    # reported and must not be reported again.
    client.receive_data(None)
    assert client.state is ConnectionState.CLOSED
    assert list(client.events()) == []


def test_protocol_error_not_reported_after_transport_loss() -> None:
    client = Connection(CLIENT)

    # Unparsed data is buffered, then the transport is lost before events()
    # is consumed: only the abnormal closure is reported.
    client.receive_data(b"\x09\x01x")
    client.receive_data(None)
    assert client.state is ConnectionState.CLOSED

    events = list(client.events())
    assert [event.code for event in events if isinstance(event, CloseConnection)] == [
        CloseReason.ABNORMAL_CLOSURE,
    ]


def test_protocol_error_reported_once_with_buffered_data() -> None:
    client = Connection(CLIENT)

    client.receive_data(b"\x09\x01x\x81\x00")
    event = next(client.events())
    assert isinstance(event, CloseConnection)
    assert event.code is CloseReason.PROTOCOL_ERROR
    assert client.state is ConnectionState.REMOTE_CLOSING

    # The second, valid frame in the same buffer must not be delivered.
    assert list(client.events()) == []


def test_send_invalid_event() -> None:
    client = Connection(CLIENT)
    with pytest.raises(LocalProtocolError):
        client.send(Request(target="/", host="wsproto"))


def test_receive_data_when_closed() -> None:
    client = Connection(CLIENT)
    client._state = ConnectionState.CLOSED
    with pytest.raises(LocalProtocolError):
        client.receive_data(b"something")
