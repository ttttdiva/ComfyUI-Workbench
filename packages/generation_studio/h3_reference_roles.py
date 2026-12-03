"""H3参照ラベルの共通描画。"""


def render_subject_definitions(items):
    return "\n\n".join(["subject_definitions:"] + [
        f"{item['label']}: {item['description']}" for item in items
    ])
