"""Image Transform（local_media）とImage Tools（local_image_tool）の0052分岐を統合する。

両0052はcatalog上の現在の制約を読み、自分のlocal executorだけを追加するため、
どちらの順で適用されても統合後の制約は同じになる。このrevisionはschemaを
変更しないmerge pointである。
"""

from collections.abc import Sequence


revision: str = "0053_merge_image_transform_tools"
down_revision: str | Sequence[str] | None = ("0052_image_tools", "0052_image_transform_executor")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
