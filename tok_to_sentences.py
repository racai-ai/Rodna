"""Reconstruct a UTF-8 sentence corpus from RODNA .tok files."""

from argparse import ArgumentParser
from pathlib import Path
from typing import Iterator, List


def sentences(path: Path) -> Iterator[str]:
    """Keep token text verbatim, trimming only sentence boundaries."""
    tokens: List[str] = []

    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = line.rstrip("\r\n")

            if not row:
                continue
            # end if

            boundary = row.endswith("\tSENTEND")
            token, separator, label = row.removesuffix("\tSENTEND").rpartition("\t")

            if not separator or not label:
                raise ValueError(f"{path}:{number}: expected token and label separated by a tab")
            # end if

            tokens.append(token)

            if boundary:
                sentence = "".join(tokens).strip()
                tokens.clear()

                if sentence:
                    yield sentence
                # end if
            # end if
        # end for
    # end with

    # Keep a final sentence even if the file lacks a closing SENTEND.
    sentence = "".join(tokens).strip()

    if sentence:
        yield sentence
    # end if
# end def


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing .tok files")
    parser.add_argument("output", type=Path, help="Destination .txt file (overwritten)")
    args = parser.parse_args()
    paths = sorted(path for path in args.folder.glob("*.tok") if path.is_file())

    if not paths:
        parser.error(f"No .tok files found in {args.folder}")
    # end if

    if args.output.suffix.lower() != ".txt":
        parser.error("The output filename must end in .txt")
    # end if

    count = 0

    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for path in paths:
            for sentence in sentences(path):
                output.write(sentence + "\n")
                count += 1
            # end for
        # end for
    # end with

    print(f"Wrote {count:,} sentences from {len(paths):,} files to {args.output}")
# end def


if __name__ == "__main__":
    main()
# end if
