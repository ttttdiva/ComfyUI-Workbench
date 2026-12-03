# Variation V2 hybrid clean-room reference

This bundle contains only independently written specifications and synthetic
fixtures. It does not contain the third-party executable, its original data,
real franchise characters, or copied prompt entries.

The target architecture has two layers:

1. **Generic Prompt Program** — Dynamic Prompt compatible variants, wildcard
   collections, nesting, variables, defaults, and parameterized templates.
2. **Character Scene Profile** — a built-in profile using Pose, Character,
   Outfit, Expression, and Background, with Pose-first party-size/slot
   constraints. Camera and Lighting are optional scene modifiers.

The generic layer is the core. Adding a normal Character must require only one
new Candidate in the `character` collection. The Character Scene profile must
not require a code, migration, Program, Pose, or central mapping change.

Use these fixtures for parser, importer, database, API, and UI tests. Do not
request or copy the third-party source data into the repository.
