import pytest

from pandablocks.blocking import BlockingClient
from pandablocks.commands import CommandError, Get, Put


def test_blocking_get(dummy_server_in_thread):
    server = dummy_server_in_thread()
    server.send.append("OK =something")
    with BlockingClient("localhost") as client:
        response = client.send(Get("PCAP.ACTIVE"), timeout=1)
    assert response == "something"
    assert server.received[1:] == ["PCAP.ACTIVE?"]


def test_blocking_bad_put_raises(dummy_server_in_thread):
    server = dummy_server_in_thread()
    server.send.append("ERR no such field")
    with BlockingClient("localhost") as client:
        with pytest.raises(CommandError) as cm:
            client.send(Put("PCAP.thing", 1), timeout=1)
        assert (
            str(cm.value) == "Put(field='PCAP.thing', value=1) raised error:\n"
            "AssertionError: 'PCAP.thing=1' -> 'ERR no such field'"
        )
    assert server.received[1:] == ["PCAP.thing=1"]


def test_blocking_data(
    dummy_server_in_thread,
    slow_dump,
    slow_dump_expected,
):
    server = dummy_server_in_thread()
    server.data = slow_dump
    events = []
    with BlockingClient("localhost") as client:
        for data in client.data(frame_timeout=1):
            events.append(data)
            if len(events) == 8:
                break
    assert slow_dump_expected == events


def test_blocking_data_connection_closed(dummy_server_in_thread, slow_dump):
    server = dummy_server_in_thread()
    server.data = list(slow_dump)[:1]
    server.close_data_when_done = True
    with BlockingClient("localhost") as client:
        with pytest.raises(ConnectionError, match="Data connection closed"):
            for _ in client.data(frame_timeout=1):
                pass
