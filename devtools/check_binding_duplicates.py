#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------
"""Fail if a binding object compiles a function that libEinsums already exports.

A template the library instantiates is compiled again by any file that can see its body, unless the
header also declares it ``extern template``. The linker drops the extra copy, so nothing breaks and
only the compile time shows it. The fix is that declaration, next to the body.
"""

import argparse
import re
import shutil
import subprocess
import sys

# Mangled functions in namespace einsums; a Mach-O symbol carries one more leading underscore.
EINSUMS_FUNCTION = re.compile(r"_?_ZNK?7einsums")


def functions(nm: str, path: str, *, dynamic: bool) -> set[str]:
    """The einsums functions @p path defines, or exports when it is a shared library."""
    if sys.platform == "darwin":
        flags = ["-gU"]
    else:
        flags = ["-D" if dynamic else "-g", "--defined-only"]
    listing = subprocess.run([nm, *flags, path], check=True, capture_output=True, text=True).stdout
    found = set()
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] in "TW" and EINSUMS_FUNCTION.match(fields[2]):
            # A library linked with a version script lists name@@VERSION; an object lists the bare name.
            found.add(fields[2].partition("@")[0])
    return found


def demangle(names: list[str]) -> list[str]:
    """@p names as C++ spells them, or unchanged when there is no c++filt."""
    tool = shutil.which("c++filt")
    if tool is None:
        return names
    return subprocess.run([tool], input="\n".join(names), check=True, capture_output=True, text=True).stdout.splitlines()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nm", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("objects", nargs="+")
    args = parser.parse_args()

    exported = functions(args.nm, args.library, dynamic=True)
    if not exported:
        print(f"{args.library} exports no einsums function, so this check would pass without looking")
        return 1

    duplicates = 0
    for path in args.objects:
        repeated = sorted(functions(args.nm, path, dynamic=False) & exported)
        if repeated:
            duplicates += len(repeated)
            print(f"\n{path} compiles {len(repeated)} functions the library exports:")
            for name in demangle(repeated):
                print(f"  {name}")
    if duplicates:
        print(f"\nDUPLICATE_LIBRARY_CODE: {duplicates}. Declare them `extern template` next to their bodies.")
        return 1
    print(f"{len(args.objects)} objects repeat none of the library's {len(exported)} exported functions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
