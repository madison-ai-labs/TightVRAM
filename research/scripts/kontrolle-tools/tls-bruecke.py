#!/usr/bin/env python3
"""HTTP auf 127.0.0.1 nach HTTPS am llama-server, für Werkzeuge, die nur http:// können.

Seit 2026-11-14 spricht llama-server auf the-box nur noch TLS (Zertifikat der <internal-project>-CA). tool-test.py
(`a8f4ffd66d3c`) baut einen Default-Kontext, und Python ab 3.13 lehnt das Zertifikat strikt ab („Missing
Authority Key Identifier“). tool-test.py bleibt unverändert, sonst wäre es ein anderes Messwerkzeug; die Brücke
prüft das Zertifikat gegen die CA, nur ohne VERIFY_X509_STRICT.

  tls-bruecke.py [--listen 8090] [--ziel localhost:8080] [--ca /etc/llama-server/tls/ca.crt]

Lauscht nur auf 127.0.0.1. Reicht Methode, Pfad, Header und Body durch, puffert die Antwort (kein Streaming).
"""
import argparse, http.client, http.server, ssl

ap = argparse.ArgumentParser()
ap.add_argument("--listen", type=int, default=8090)
ap.add_argument("--ziel", default="localhost:8080")
ap.add_argument("--ca", default="/etc/llama-server/tls/ca.crt")
x = ap.parse_args()

ctx = ssl.create_default_context(cafile=x.ca)
ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
host, port = x.ziel.rsplit(":", 1)
HOP = {"connection", "keep-alive", "transfer-encoding", "host", "content-length"}


class Bruecke(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def weiter(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        c = http.client.HTTPSConnection(host, int(port), context=ctx, timeout=1800)
        try:
            c.request(self.command, self.path, body=body,
                      headers={k: v for k, v in self.headers.items() if k.lower() not in HOP})
            r = c.getresponse()
            data = r.read()
        except Exception as e:
            data = f"tls-bruecke: {e}".encode()
            self.send_response(502)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        finally:
            c.close()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = weiter

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", x.listen), Bruecke).serve_forever()
