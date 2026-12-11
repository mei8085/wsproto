"""
wsproto/connection
~~~~~~~~~~~~~~~~~~

An implementation of a WebSocket connection.
"""
from __future__ import annotations

from collections import deque
from enum import Enum
from typing import TYPE_CHECKING

from .events import (
    BytesMessage,
    CloseConnection,
    Event,
    Message,
    Ping,
    Pong,
    TextMessage,
)
from .frame_protocol import CloseReason, Frame, FrameProtocol, Opcode, ParseFailed
from .utilities import LocalProtocolError

if TYPE_CHECKING:
    from collections.abc import Generator

    from .extensions import Extension


class ConnectionState(Enum):
    """
    RFC 6455, Section 4 - Opening Handshake
    """

    #: The opening handshake is in progress.
    CONNECTING = 0
    #: The opening handshake is complete.
    OPEN = 1
    #: The remote WebSocket has initiated a connection close.
    REMOTE_CLOSING = 2
    #: The local WebSocket (i.e. this instance) has initiated a connection close.
    LOCAL_CLOSING = 3
    #: The closing handshake has completed.
    CLOSED = 4
    #: The connection was rejected during the opening handshake.
    REJECTING = 5


class ConnectionType(Enum):
    """An enumeration of connection types."""

    #: This connection will act as client and talk to a remote server
    CLIENT = 1

    #: This connection will as as server and waits for client connections
    SERVER = 2


CLIENT = ConnectionType.CLIENT
SERVER = ConnectionType.SERVER


class Connection:
    """
    A low-level WebSocket connection object.

    This wraps two other protocol objects, an HTTP/1.1 protocol object used
    to do the initial HTTP upgrade handshake and a WebSocket frame protocol
    object used to exchange messages and other control frames.
    """

    def __init__(
        self,
        connection_type: ConnectionType,
        extensions: list[Extension] | None = None,
        trailing_data: bytes = b"",
    ) -> None:
        """
        Constructor

        :param wsproto.connection.ConnectionType connection_type: Whether this
            object is on the client- or server-side of a connection.
            To initialise as a client pass ``CLIENT`` otherwise pass ``SERVER``.
        :param list extensions: The proposed extensions.
        :param bytes trailing_data: Data that has been received, but not yet
            processed.
        """
        self.client = connection_type is ConnectionType.CLIENT
        self._events: deque[Event] = deque()
        self._proto = FrameProtocol(self.client, extensions or [])
        self._state = ConnectionState.OPEN
        self.receive_data(trailing_data)

    @property
    def state(self) -> ConnectionState:
        return self._state

    def send(self, event: Event) -> bytes:
        data = b""
        if isinstance(event, Message) and self.state == ConnectionState.OPEN:
            data += self._proto.send_data(event.data, event.message_finished)
        elif isinstance(event, Ping) and self.state == ConnectionState.OPEN:
            data += self._proto.ping(event.payload)
        elif isinstance(event, Pong) and self.state == ConnectionState.OPEN:
            data += self._proto.pong(event.payload)
        elif isinstance(event, CloseConnection) and self.state in {
            ConnectionState.OPEN,
            ConnectionState.REMOTE_CLOSING,
        }:
            data += self._proto.close(event.code, event.reason)
            if self.state == ConnectionState.REMOTE_CLOSING:
                self._state = ConnectionState.CLOSED
            else:
                self._state = ConnectionState.LOCAL_CLOSING
        else:
            msg = f"Event {event} cannot be sent in state {self.state}."
            raise LocalProtocolError(
                msg,
            )
        return data

    def receive_data(self, data: bytes | None) -> None:
        """
        Pass some received data to the connection for handling.

        A list of events that the remote peer triggered by sending this data can
        be retrieved with :meth:`~wsproto.connection.Connection.events`.
        Passing bytes here does not itself apply every state transition caused
        by those events. For example, a remote close frame changes the
        connection state when its corresponding
        :class:`~wsproto.events.CloseConnection` event is yielded from
        :meth:`~wsproto.connection.Connection.events`.

        :param data: The data received from the remote peer on the network.
        :type data: ``bytes``
        """
        if data is None:
            # "If _The WebSocket Connection is Closed_ and no Close control
            # frame was received by the endpoint (such as could occur if the
            # underlying transport connection is lost), _The WebSocket
            # Connection Close Code_ is considered to be 1006."
            #
            # Only report the abnormal closure if the application has not
            # already been told why the connection is closing. In
            # particular, after a protocol error the application has already
            # received a CloseConnection event, and the connection is in
            # REMOTE_CLOSING (awaiting its close response) or CLOSED.
            if self.state in (
                ConnectionState.OPEN,
                ConnectionState.LOCAL_CLOSING,
            ):
                self._events.append(CloseConnection(code=CloseReason.ABNORMAL_CLOSURE))
            self._state = ConnectionState.CLOSED
            return

        if self.state in (ConnectionState.OPEN, ConnectionState.LOCAL_CLOSING):
            self._proto.receive_bytes(data)
        elif self.state is ConnectionState.CLOSED:
            msg = "Connection already closed."
            raise LocalProtocolError(msg)
        else:
            # REMOTE_CLOSING: the remote peer is closing (or its data failed
            # to parse). Either way no further inbound data is consumed;
            # only the close response may still be sent.
            pass

    def events(self) -> Generator[Event, None, None]:
        """
        Return a generator that provides any events that have been generated
        by protocol activity.

        Iterating this generator can advance the connection state while
        received frames are converted into events. For example, yielding a
        remote :class:`~wsproto.events.CloseConnection` event moves the
        connection into
        :attr:`~wsproto.connection.ConnectionState.REMOTE_CLOSING`.

        :returns: generator of :class:`Event <wsproto.events.Event>` subclasses
        """
        while self._events:
            yield self._events.popleft()

        # Once the connection is closed the application has already been
        # told why. In particular, if the transport went away before buffered
        # data was parsed, that data must not produce a second close event.
        if self.state is ConnectionState.CLOSED:
            return

        try:
            for frame in self._proto.received_frames():
                event = self._process_frame(frame)
                if event is not None:
                    yield event
        except ParseFailed as exc:
            yield self._handle_parse_failure(exc)

    def _process_frame(self, frame: Frame) -> Event | None:
        if frame.opcode is Opcode.PING:
            assert frame.frame_finished
            assert frame.message_finished
            assert isinstance(frame.payload, (bytes, bytearray))
            return Ping(payload=frame.payload)

        if frame.opcode is Opcode.PONG:
            assert frame.frame_finished
            assert frame.message_finished
            assert isinstance(frame.payload, (bytes, bytearray))
            return Pong(payload=frame.payload)

        if frame.opcode is Opcode.CLOSE:
            assert isinstance(frame.payload, tuple)
            code, reason = frame.payload
            if self.state is ConnectionState.LOCAL_CLOSING:
                self._state = ConnectionState.CLOSED
            else:
                self._state = ConnectionState.REMOTE_CLOSING
            return CloseConnection(code=code, reason=reason)

        if frame.opcode is Opcode.TEXT:
            assert isinstance(frame.payload, str)
            return TextMessage(
                data=frame.payload,
                frame_finished=frame.frame_finished,
                message_finished=frame.message_finished,
            )

        if frame.opcode is Opcode.BINARY:
            assert isinstance(frame.payload, (bytes, bytearray))
            return BytesMessage(
                data=frame.payload,
                frame_finished=frame.frame_finished,
                message_finished=frame.message_finished,
            )

        return None  # pragma: no cover

    def _handle_parse_failure(self, exc: ParseFailed) -> CloseConnection:
        # A protocol failure means the remote peer's data can no longer be
        # trusted. The connection is no longer OPEN: application messages
        # must not be sent or delivered. Report the failure (and the reason
        # for closing) exactly once, and move to a state from which only the
        # closing handshake can proceed.
        #
        # If we had already started our own closing handshake there is no
        # response left to send, and the connection is done. Otherwise the
        # RFC requires us to fail the connection by sending a close frame,
        # so we enter REMOTE_CLOSING to allow exactly that.
        if self.state is ConnectionState.LOCAL_CLOSING:
            self._state = ConnectionState.CLOSED
        else:
            self._state = ConnectionState.REMOTE_CLOSING
        return CloseConnection(code=exc.code, reason=str(exc))
