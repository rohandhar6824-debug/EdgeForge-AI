"""Ordinary user and assistant turns, without tool calls. Test against the pinned templates."""

from assets import fetch
from sources import SPECS

TEMPLATES = {
    "qwen": (
        "q_chat.jinja",
        "chat_template.jinja",
        "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5",
    ),
    "smol": (
        "s_chat.json",
        "tokenizer_config.json",
        "7b85619980209ca801effcd87e5df7084a21abc3d8b8d27003a6b4ffcce170ef",
    ),
}
TEMPLATES["s360"] = ("s360.chat", "tokenizer_config.json", TEMPLATES["smol"][2])
TEMPLATES["q25"] = (
    "q25.chat",
    "tokenizer_config.json",
    "c9ad3f4884f00d2b2726a41fcaa27e12f457b3172340d3d2165b79eae27117cf",
)


def encode(t, s):
    return t.encode(s, add_special_tokens=False).ids


if __name__ == "__main__":
    for key, (name, tail, sha) in TEMPLATES.items():
        fetch(SPECS[key]["token_url"].rsplit("/", 1)[0] + "/" + tail, name, sha)
