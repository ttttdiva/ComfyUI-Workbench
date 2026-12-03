# Clean-room target specification

## 1. Core decision

The implementation is not a clone of a character-specific executable. The
core is a generic, database-backed Prompt Program system. A Character Scene is
one built-in profile layered on top.

```text
Generic Prompt Program
├── inline variants
├── weighted options
├── multiple choice without replacement
├── wildcard collections
├── nested wildcards
├── variables
├── immediate evaluation
├── defaults
├── parameterized templates
├── deterministic seed / trace / lock / reroll
└── arbitrary collection keys

Character Scene Profile
├── Pose (first)
├── party size
├── Character[slot]
├── Outfit[slot]
├── Expression[slot]
├── Background
├── Camera (optional)
├── Lighting (optional)
└── typed constraints / optional tag compiler
```

## 2. Character maintenance contract

Adding a normal Character is one data operation:

```text
collection_key = character
label          = human-readable name
template_source= prompt fragment or Dynamic Prompt template
provides_labels= optional compatibility labels
```

It must not require editing Pose, Outfit, Background, Program source, Program
revision, scene profile, Python, TypeScript, or a central exclusivity map.

A Character-specific Outfit is an independent Outfit entry with a generic
constraint such as:

```text
requires_any_labels = ["character:synthetic-archivist"]
```

## 3. Dynamic Prompt compatible syntax used by fixtures

Supported examples:

```text
{red|white|black}
{2::red|1::white}
{2$$cat|dog|bird}
__character/all__
${character=!__character/all__}
${character}
${color:white}
__scene(color=!__color/all__)__
```

Jinja syntax is deliberately absent and must be rejected by the server.

## 4. Database-backed wildcard collections

Files are import input only. Runtime resolution uses immutable Candidate
revisions stored in PostgreSQL. Hierarchical YAML/JSON paths become collection
keys, for example:

```text
character/anime
outfit/casual
background/interior
```

File-stem namespaces should be available to prevent silent duplicate keys.

## 5. Immediate variables

`${name=!value}` evaluates once. The bound value includes both rendered text
and the selected Candidate revision lineage. Reusing the variable must not
select again or double-count Candidate use.

`${name=value}` stores an expression and may resolve differently on each
access. `${name:default}` evaluates the default only when undefined.

## 6. Determinism and trace

The upstream parser may be reused, but Workbench owns evaluation. Every random
choice is derived from master seed plus a stable evaluation path. Store a
bounded trace containing selection key, wildcard path, Candidate revision,
checksum, score breakdown, selected text, and lock state.

## 7. Character Scene profile

The fixture profile uses these default collection keys:

```text
pose
character
outfit
expression
background
camera
lighting
```

Pose is selected first and provides `party_size`. Character, Outfit, and
Expression repeat for each active slot. Normal Character entries are generic
fragments; structured metadata is optional.

## 8. Structured constraints

Pose and Outfit may carry typed metadata for party size, frames, wearable
states, and visibility. Compatibility is a hard filter before weighted
ranking. Raw prompt text is never parsed to infer garment state or body
visibility.

## 9. Synthetic fixture expectation

The Dynamic Prompt template can generate a consistent color across Character
accessory and Outfit by immediate variable binding. The Character Scene
profile can generate one- and two-person combinations. Adding the third
synthetic Character file must not modify the profile or any other component.
