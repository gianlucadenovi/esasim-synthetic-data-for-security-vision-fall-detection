# Event catalog

Reads and checks the event catalog (YAML) and gives the other blocks the chosen events, resolved and versioned

Wire a Project assets block with catalog/catalog.yaml into Catalog, or paste the catalog in Catalog text (the Catalog editor view does that). Problems stop the run with the list of them. Events: all, or names separated by commas; a rule event brings in the detector events it uses.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-event-catalog-2` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `catalog` Catalog file | Files (yaml, yml) | Optional. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `catalog` Catalog | Files (yaml, json) | catalog.yaml as read and catalog.json resolved |
| `table` Events | Table (csv) |  |
| `report` Check report | Text (md) |  |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `events` Events | text | `"all"` | all, or event names separated by commas |
| `catalog_text` Catalog text | textarea | `""` | Leave empty to read the wired catalog file |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
