import json

import pytest
from conftest import WIRE_DOCUMENT

from competesignal import cli, smoke
from competesignal.llm import Image, LLMClient
from competesignal.llm.types import Usage, VendorReply


def test_smoke_covers_three_vendors_and_replays(config, monkeypatch):
    class Adapter:
        def send(self, request, settings):
            return VendorReply("ok", json.dumps(WIRE_DOCUMENT), {}, Usage(1, 0, 1))

    requests = smoke.build_requests(config)
    assert len(requests) == 6
    assert sum(isinstance(request.content, Image) for request in requests) == 3
    for request in requests:
        assert request.doc_label not in request.instructions
    with pytest.raises(Exception, match="No cached response"):
        smoke.run(config, live=False)

    adapters = dict.fromkeys(("anthropic", "openai", "google"), Adapter())
    LLMClient(config, live=True, adapters=adapters).call_many(requests)
    assert smoke.run(config, live=False)
    assert len(json.loads((config.paths.outputs / "smoke/results.json").read_text())) == 6


def test_image_type_comes_from_content():
    assert smoke.image_media_type(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert smoke.image_media_type(b"\x89PNG\r\n\x1a\n") == "image/png"


def test_cli_lists_every_command(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])
    assert stopped.value.code == 0
    output = capsys.readouterr().out
    for command in ("run", "eval", "smoke", *cli.STAGES):
        assert command in output
