# AlphaFold 3's own job JSONs

Vendored, unmodified, from [google-deepmind/alphafold3][repo] under the Apache
License 2.0. `examples/*.json` are the thirteen worked examples that ship with
the pipeline; `alphafold_input.json` is `src/alphafold3/common/test_data/`'s
kitchen-sink input, which uses nearly every field the format has at once.

They are here as inputs the format's own authors wrote, not ones we did: they carry
`dialect: "alphafold3"` at `version` 3 and 4, an `id` LIST standing for copies,
`description` keys inside a chain body, and `modificationType`/`basePosition`
where a protein says `ptmType`/`ptmPosition`.

`af3/gate.py` folds the ones it names; LocalFold's `test/af3-example-jobs.test.js`
runs its JavaScript reader over every one. Nothing here is fetched at gate time.

[repo]: https://github.com/google-deepmind/alphafold3
