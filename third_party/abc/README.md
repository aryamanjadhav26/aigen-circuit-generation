ABC (Berkeley logic synthesis), https://github.com/berkeley-abc/abc

- `abc` (binary) is built by `scripts/setup/build_abc.sh` and is git-ignored.
- `abc.rc` is copied from the ABC source tree and defines the standard aliases
  (resyn2, resyn2rs, compress2, ...). aigen/abc.py sources it before every script.
- ABC is distributed under its own (BSD-style) license; see the ABC repository.
