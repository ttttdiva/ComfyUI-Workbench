Attach this ZIP together with `CODEX_PROMPT_VARIATION_V2_REVISED.md`.

Codex must:

- read `REFERENCE_SPEC.md` and `INVENTORY.json` first;
- use only these synthetic fixtures in tests;
- implement both Generic Prompt Program and Character Scene Profile;
- verify that adding one Character Candidate does not revise a Program/Profile;
- keep runtime wildcard resolution database-backed, not filesystem-backed;
- never enable Jinja, Magic Prompt, Feeling Lucky, or external prompt services.
