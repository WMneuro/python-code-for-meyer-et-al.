# Manifest format

The manifest (`manifest.yaml`) says which data files exist and which animal
and session each belongs to. Generate it rather than writing it by hand:

```bash
uv run meyer make-manifest src/data -o manifest.yaml --groups groups.csv --force
uv run meyer validate manifest.yaml --check-files
```

`examples/manifest.example.yaml` shows every field.

## Fields

```yaml
schema_version: "1.0"        # quoted
project:
  id: meyer-et-al
  name: Meyer et al.
  description: ...           # optional
data:
  root: src/data             # relative to the manifest's folder
  defaults:                  # optional
    format: csv
    delimiter: ","
    encoding: utf-8
experiments:
  - experiment_id: ebcc
    name: Eyeblink conditioning
    protocol:
      config: protocols/ebcc.yaml   # relative to the manifest's folder
    animals:
      - animal_id: R301             # unique within the experiment
        group: female               # optional
        sessions:
          - session_id: R301_S01    # unique; names the output files
            session_number: 1       # positive integer, unique per animal
            date: 2026-01-15        # optional, YYYY-MM-DD
            files:                  # one or more; several = parts of one session
              - file_id: R301_Session1
                path: R301_Session1.csv   # relative to data.root
                role: emg
                metadata:           # optional
                  part: A           # A, B, ... for split sessions
```

`metadata` (a free-form mapping) is also allowed on experiments, animals and
sessions.

## Groups file

`groups.csv` has two columns, `animal_id` and `group`. `make-manifest
--groups groups.csv` copies each animal's group into the manifest and stops if
any animal with data is missing from the file. Spaces around values are
ignored.

## File names

`make-manifest` reads the animal, session number and optional part letter
from each file name with the pattern
`^(?P<animal>[A-Za-z]+\d+)_Session(?P<session>\d+)(?P<part>[A-Za-z]?)$`.
For other naming schemes pass `--pattern` with the same named groups.
