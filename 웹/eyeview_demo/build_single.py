"""Bundle the Eye View demo into one offline HTML file."""
import argparse
import base64
import json
from pathlib import Path
import re

SOURCE = Path(__file__).resolve().parent
DESTINATION = SOURCE.parent / "EyeView_웹데모.html"


def bundle():
    original = (SOURCE / "index.html").read_text(encoding="utf-8")
    data_script = (SOURCE / "data.js").read_text(encoding="utf-8").strip()
    prefix = "window.EYEVIEW_DATA = "
    if not data_script.startswith(prefix):
        raise ValueError("Unexpected demo data format")
    payload = json.loads(data_script.removeprefix(prefix).removesuffix(";"))
    for item in payload["cases"]:
        path = item["image"]
        if not re.fullmatch(r"assets/case-[a-d]\.jpg", path):
            raise ValueError("Unexpected case image path")
        pixels = (SOURCE / path).read_bytes()
        if pixels[:2] != b"\xff\xd8" or pixels[-2:] != b"\xff\xd9":
            raise ValueError("Image is not a complete JPEG")
        item["image"] = "data:image/jpeg;base64," + base64.b64encode(pixels).decode("ascii")
    content = {
        '<link rel="stylesheet" href="style.css">':
            "<style>\n" + (SOURCE / "style.css").read_text(encoding="utf-8") + "\n</style>",
        '<script defer src="data.js"></script>':
            "<script>" + prefix + json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c") + ";</script>",
        '<script defer src="app.js"></script>': "",
        "</body>": "<script>\n" + (SOURCE / "app.js").read_text(encoding="utf-8") + "\n</script>\n</body>",
    }
    for marker, replacement in content.items():
        if original.count(marker) != 1:
            raise ValueError(f"Expected one bundle marker: {marker}")
        original = original.replace(marker, replacement, 1)
    if re.search(r'<(?:script|link)\b[^>]*(?:src|href)=', original):
        raise ValueError("Unexpected external script or stylesheet")
    return original.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    packed = bundle()
    if args.verify:
        if DESTINATION.read_bytes() != packed:
            raise ValueError("Offline bundle is out of date")
        print(f"Verified local bundle ({len(packed):,} bytes)")
    else:
        temp = DESTINATION.with_name("." + DESTINATION.name + ".tmp")
        temp.write_bytes(packed)
        temp.replace(DESTINATION)
        print(DESTINATION)

