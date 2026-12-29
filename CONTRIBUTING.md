# Contributing

Bug reports, fixes and new features are welcome. For a large change, open an issue first so we can agree on
the approach before you write the code.

## Report a bug

Include the full command, the bounding box, the error message and your operating system. If a trail or lift
is wrong or missing, check it on [openstreetmap.org](https://www.openstreetmap.org) first. If it's wrong
there too, you can fix it there, and everyone who uses the map benefits.

## Set up

Requires [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/home-mtn/ski-terrain
cd ski-terrain
uv sync
uv run pytest
```

## Make a change

1. Create a branch.
2. Make your change, with a test for any new behavior.
3. Run `uv run pytest`. It also runs the examples in the docstrings.
4. Open a pull request that says what changed and why. The tests have to pass on every supported Python
   version before it can be merged.

By contributing, you agree to license your work under the [MIT license](LICENSE).

## Code

- Units are meters. x is east, y is north, and row 0 of every grid is the southernmost.
- Tests can't use the network. Use made-up places and `tests/synthetic_hill.py` instead of real data.
- Docstrings follow the [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings),
  without types in `Args` and `Returns`.
- If a module uses acronyms or jargon, define them in a `Definitions:` block at the end of its docstring.
- Use American spelling, and say "trail" instead of "piste" except in OpenStreetMap tags.

## Data

- Don't commit anything from `cache/` or `out/`. Images are fine if the credit is visible.
- Keep OpenStreetMap data and elevation in separate files. Their licenses are different, as
  [DataUsage.md](DataUsage.md) explains.
- Go easy on the public Overpass server while you test. Responses are saved in `cache/`, so avoid
  `--refresh`.

## Update the notebook

If your change affects the output of [demo/whiteface.ipynb](demo/whiteface.ipynb), run it again. This
downloads Whiteface Mountain the first time.

```sh
uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace demo/whiteface.ipynb
```

## Publish a release

This is for maintainers.

1. Run `uv version --bump patch`, or `minor` for new features, and merge the change to `main`.
2. Create a [GitHub release](https://github.com/home-mtn/ski-terrain/releases/new) with a new tag that matches
   the version, such as `v0.1.1`.
3. Publish it. The [release workflow](.github/workflows/release.yml) runs the tests, builds the package and
   uploads it to PyPI.

PyPI never lets you replace a version, so if something is wrong, fix it and release the next one.

## AI agents

You can use AI tools, but you're responsible for what you submit. Agents should follow
[AGENTS.md](AGENTS.md).
