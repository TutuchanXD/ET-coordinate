from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from et_coord import write_visualization_page


def main() -> None:
    output = write_visualization_page(
        ROOT / "data",
        ROOT / "examples" / "et_coordinate_explorer.html",
        auto_open=True,
    )
    print(f"Wrote interactive explorer to: {output}")


if __name__ == "__main__":
    main()
