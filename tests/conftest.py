import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

from competesignal.config import ROOT, load_config
from competesignal.llm import Request
from competesignal.schema import DocumentObject


@pytest.fixture
def config(tmp_path):
    """The committed config with placeholders filled, writing to a temporary folder."""
    data = yaml.safe_load((ROOT / "config.yaml").read_text())
    for vendor, tiers in data["models"].items():
        for tier, model in tiers.items():
            model.update(
                id=f"{vendor}-{tier}",
                input_usd_per_mtok=1.0,
                output_usd_per_mtok=10.0,
                cached_input_usd_per_mtok=0.1,
                cache_write_usd_per_mtok=2.0,
                price_read_on="2026-12-19",
                reasoning_effort=None,
            )
    data["request"].update(backoff_base_seconds=0.0, timeout_seconds=10)
    data["paths"]["data"] = str(ROOT / "data/candidate_package")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path)


WIRE_ROW = {
    "source_ref": "row_1",
    "insurer_name_raw": "Example Insurance",
    "insurer_name_en": "",
    "insured_name_raw": "Example Pty Ltd",
    "country_printed": "AU",
    "currency": "AUD",
    "product_line": "Burglary",
    "premium": 18800,
    "tax_basis_printed": "not_stated",
    "limit": 5000000,
    "deductible": None,
    "date_raw": "13/06/2026",
    "date_type": "effective",
    "raw_industry_text": "construction",
    "industry_code_printed": "",
    "industry_label": "construction",
    "broker_name": "",
    "uncertain_fields": [],
}
WIRE_DOCUMENT = {
    "doc_type": "not_printed",
    "total_base_premium": None,
    "tax_amount_printed": None,
    "previous_policy_number": "",
    "visible_refs": ["row_1"],
    "rows": [WIRE_ROW],
}


@pytest.fixture
def make_request():
    def build(**changes):
        values = dict(
            vendor="openai",
            model="openai-low_cost",
            prompt_id="extract",
            prompt_version="1",
            instructions="Extract.",
            content="Document text",
            schema=DocumentObject,
            schema_version="1",
            phase="test",
            role="reader",
            doc_id="abc123",
            doc_label="au/example.txt",
        )
        return Request(**{**values, **changes})

    return build


@pytest.fixture
def vendor_server():
    """A local stand-in for a vendor API. Set .replies to (status, body) pairs."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            server.seen.append((self.path, json.loads(body)))
            status, reply = server.replies[min(len(server.seen), len(server.replies)) - 1]
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.replies = [], []
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
