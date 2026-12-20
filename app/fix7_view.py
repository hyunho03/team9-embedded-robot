"""Single-file offline comparison. No third-party JavaScript or external image links."""
import base64
import hashlib
import json
from pathlib import Path


def build(folder, info):
    data = dict(info)
    for phase in ("before", "after"):
        raw = (folder/(phase+".jpg")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info[phase+"_sha256"]:
            raise ValueError("Image hash changed")
        data[phase] = base64.b64encode(raw).decode("ascii")
    template = Path(__file__).with_name("fix7_view.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    with (folder/"compare.html").open("x", encoding="utf8") as output:
        output.write(template.replace("__FIX7_DATA__", payload))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("motion", type=Path)
    directory = parser.parse_args().motion
    build(directory, json.loads((directory/"fix7.json").read_bytes()))
