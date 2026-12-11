from __future__ import annotations

import pytest

from wsproto import WSConnection
from wsproto.connection import CLIENT, SERVER, Connection, ConnectionState
from wsproto.events import (
    AcceptConnection,
    BytesMessage,
    CloseConnection,
    Ping,
    Pong,
    Request,
    TextMessage,
)
from wsproto.frame_protocol import CloseReason, Opcode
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


def test_send_invalid_event() -> None:
    client = Connection(CLIENT)
    with pytest.raises(LocalProtocolError):
        client.send(Request(target="/", host="wsproto"))


def test_receive_data_when_closed() -> None:
    client = Connection(CLIENT)
    client._state = ConnectionState.CLOSED
    with pytest.raises(LocalProtocolError):
        client.receive_data(b"something")


@pytest.mark.parametrize("client_sends", [True, False])
def test_whole_message_text_delivered_once(client_sends: bool) -> None:
    if client_sends:
        sender = Connection(CLIENT)
        receiver = Connection(SERVER, max_message_size=1024)
    else:
        sender = Connection(SERVER)
        receiver = Connection(CLIENT, max_message_size=1024)

    data = "ƒñö®∂😎" * 4
    receiver.receive_data(sender.send(TextMessage(data=data, message_finished=False)))
    receiver.receive_data(sender.send(TextMessage(data=data, message_finished=True)))

    events = list(receiver.events())
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, TextMessage)
    assert event.data == data + data
    assert event.frame_finished is True
    assert event.message_finished is True


def test_whole_message_binary_delivered_once() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER, max_message_size=1024)

    server.receive_data(client.send(BytesMessage(data=b"abc", message_finished=False)))
    assert list(server.events()) == []
    server.receive_data(client.send(BytesMessage(data=b"def", message_finished=True)))

    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], BytesMessage)
    assert events[0].data == b"abcdef"
    assert events[0].message_finished is True


def test_whole_message_bad_utf8_closes_without_leaking() -> None:
    server = Connection(SERVER, max_message_size=1024)

    first = TextMessage(data="hello ", message_finished=False)
    # A final frame carrying invalid UTF-8. TextMessage would reject it on
    # send, so hand-craft a masked wire frame for the final fragment.
    bad_payload = b"\xed\xa0\x80"
    masking_key = b"key!"
    masked = bytes(b ^ masking_key[i % 4] for i, b in enumerate(bad_payload))
    final_bytes = (
        bytes([int(Opcode.CONTINUATION) | 0x80, 0x80 | len(bad_payload)])
        + masking_key
        + masked
    )

    server.receive_data(Connection(CLIENT).send(first))
    assert list(server.events()) == []
    server.receive_data(final_bytes)

    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], CloseConnection)
    assert events[0].code is CloseReason.INVALID_FRAME_PAYLOAD_DATA


def test_whole_message_too_big_closes_1009() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER, max_message_size=8)

    server.receive_data(client.send(BytesMessage(data=b"x" * 5, message_finished=False)))
    assert list(server.events()) == []
    server.receive_data(client.send(BytesMessage(data=b"y" * 5, message_finished=True)))

    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], CloseConnection)
    assert events[0].code is CloseReason.MESSAGE_TOO_BIG


def test_whole_message_control_frame_arrives_early() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER, max_message_size=1024)

    server.receive_data(client.send(BytesMessage(data=b"part1", message_finished=False)))
    server.receive_data(client.send(Ping(payload=b"knock")))

    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], Ping)
    assert events[0].payload == b"knock"

    server.receive_data(client.send(BytesMessage(data=b"part2", message_finished=True)))
    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], BytesMessage)
    assert events[0].data == b"part1part2"


def test_default_mode_keeps_fragmented_delivery() -> None:
    client = Connection(CLIENT)
    server = Connection(SERVER)

    server.receive_data(client.send(TextMessage(data="a", message_finished=False)))
    server.receive_data(client.send(TextMessage(data="b", message_finished=True)))

    events = list(server.events())
    assert len(events) == 2
    assert all(isinstance(event, TextMessage) for event in events)
    assert events[0].data == "a"
    assert events[0].message_finished is False
    assert events[1].data == "b"
    assert events[1].message_finished is True


def test_negative_max_message_size() -> None:
    with pytest.raises(ValueError, match="max_message_size"):
        Connection(CLIENT, max_message_size=-1)


def _establish_ws_connections(
    server_limit: int | None = None,
) -> tuple[WSConnection, WSConnection]:
    client = WSConnection(CLIENT)
    server = WSConnection(SERVER, max_message_size=server_limit)

    server.receive_data(client.send(Request(host="localhost", target="/")))
    request = next(server.events())
    assert isinstance(request, Request)
    client.receive_data(server.send(AcceptConnection()))
    assert isinstance(next(client.events()), AcceptConnection)
    return client, server


def test_wsconnection_whole_message_plumbing() -> None:
    client, server = _establish_ws_connections(server_limit=1024)

    server.receive_data(
        client.send(TextMessage(data="frag-1", message_finished=False)),
    )
    assert list(server.events()) == []
    server.receive_data(
        client.send(TextMessage(data="frag-2", message_finished=True)),
    )

    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], TextMessage)
    assert events[0].data == "frag-1frag-2"
    assert events[0].message_finished is True


def test_wsconnection_whole_message_too_big_plumbing() -> None:
    client, server = _establish_ws_connections(server_limit=4)

    server.receive_data(
        client.send(BytesMessage(data=b"xxxxx", message_finished=True)),
    )
    events = list(server.events())
    assert len(events) == 1
    assert isinstance(events[0], CloseConnection)
    assert events[0].code is CloseReason.MESSAGE_TOO_BIG
